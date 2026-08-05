"""Grover simulation with configurable wavelengths and phase factors.

Internal MPS shapes after the first oracle are

    [(1, 2, 2),
     (2, 2, 2),
     (2, 2, 2),
     (2, 2, 2),
     (2, 2, 2),
     (2, 2, 2),
     (2, 2, 1)].

Only the active one or two wavelength channels and one or two linear phases
are propagated.  No padding to the legacy W/L layout and no ideal-reference
correction are used.
"""

import math
import os
import random
import time
from pathlib import Path

if os.name != "nt":
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "expandable_segments:True",
    )

import numpy as np
import torch

from POTMM_configurable import build_configurable_potmm
from Readout_results_bond2 import getresults, readoutresults


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.complex64

NUM_QUBITS = 7
MAX_BOND = 2
RANDOM_SEED = 52

BOND2_SHAPES = (
    (1, 2, 2),
    (2, 2, 2),
    (2, 2, 2),
    (2, 2, 2),
    (2, 2, 2),
    (2, 2, 2),
    (2, 2, 1),
)

# Directly enter wavelength values in nanometres.  Bond-2 Grover uses at most
# two wavelengths, while POTMM_configurable.py itself supports any count that
# matches tensor.shape[0].
ACTIVE_WAVELENGTHS_NM_BY_LEFT_BOND = {
    1: (510.0,),
    2: (510.0, 552.0),
}

# q = pixel_size * spatial_frequency.  These defaults deliberately test a
# larger separation than the previous (0.2000, 0.3125) layout.
LINEAR_PHASE_FACTORS_BY_RIGHT_BOND = {
    1: (0.35,),
    # 2: (0.2, 0.35),
    2: (0.2, 0.350),
}

DETECTOR_MARGIN_PIXELS = 400
WAVELENGTH_BIN_WIDTH_NM = 18.0
READOUT_REDUCER = "max"
CALIBRATION_FILE = Path("ALL1_result_bond2_configurable.pt")
REGENERATE_CALIBRATION = False

FINAL_STATE_FILE = "grover_mps_POTMM_bond2_configurable_final.npy"
TARGET_PROBABILITY_FILE = (
    "grover_mps_POTMM_bond2_configurable_probabilities.npy"
)

INPUT_SCALE_EPS = 1e-12


def index_to_bitlist(index, num_qubits):
    return [
        (index >> bit) & 1
        for bit in range(num_qubits - 1, -1, -1)
    ]


def make_equal_superposition_mps(num_qubits):
    plus = torch.tensor(
        [1.0, 1.0],
        dtype=DTYPE,
        device=DEVICE,
    ) / math.sqrt(2)
    return [plus.reshape(1, 2, 1).clone() for _ in range(num_qubits)]


def merge_block(mps, start, length):
    theta = mps[start]
    for offset in range(1, length):
        theta = torch.tensordot(
            theta,
            mps[start + offset],
            dims=([-1], [0]),
        )

    return theta.reshape(
        theta.shape[0],
        2**length,
        theta.shape[-1],
    )


def split_block_to_mps(theta, length, max_bond=MAX_BOND):
    """Left-to-right SVD with an actual two-dimensional bond cap."""

    current = theta.reshape(
        [theta.shape[0]] + [2] * length + [theta.shape[2]]
    )
    block = []

    for _ in range(length - 1):
        shape = current.shape
        left_dim = shape[0]
        right_dim = math.prod(shape[2:])
        matrix = current.reshape(left_dim * 2, right_dim)

        U, S, Vh = torch.linalg.svd(
            matrix,
            full_matrices=False,
        )
        chi = min(U.shape[1], max_bond)
        U = U[:, :chi]
        S = S[:chi]
        Vh = Vh[:chi, :]

        block.append(
            U.reshape(left_dim, 2, chi).to(DEVICE)
        )
        current = (
            S.to(Vh.dtype).unsqueeze(1) * Vh
        ).reshape([chi] + list(shape[2:]))

    block.append(
        current.reshape(
            current.shape[0],
            2,
            current.shape[-1],
        ).to(DEVICE)
    )
    return block


def apply_block_gate(mps, gate):
    theta = merge_block(mps, 0, len(mps))
    output = torch.tensordot(
        gate,
        theta,
        dims=([1], [1]),
    )
    output = output.permute(1, 0, 2).contiguous()
    return split_block_to_mps(
        output,
        len(mps),
        max_bond=MAX_BOND,
    )


def mps_to_full_vector(mps):
    state = mps[0]
    for tensor in mps[1:]:
        state = torch.tensordot(
            state,
            tensor,
            dims=([-1], [0]),
        )
    return state.reshape(2 ** len(mps))


def normalize_and_compress(mps):
    state = mps_to_full_vector(mps)
    norm = torch.linalg.vector_norm(state)
    if norm <= INPUT_SCALE_EPS:
        raise RuntimeError("The MPS norm became zero.")

    state = state / norm
    mps = split_block_to_mps(
        state.reshape(1, 2 ** len(mps), 1),
        len(mps),
        max_bond=MAX_BOND,
    )
    return mps, state


def build_oracle(num_qubits, target):
    diagonal = torch.ones(
        2**num_qubits,
        dtype=DTYPE,
        device=DEVICE,
    )
    diagonal[target] = -1
    return torch.diag(diagonal)


def build_phase_zero(num_qubits):
    diagonal = torch.ones(
        2**num_qubits,
        dtype=DTYPE,
        device=DEVICE,
    )
    diagonal[0] = -1
    return torch.diag(diagonal)


def build_encoded_hadamard():
    hadamard = torch.tensor(
        [[1.0, 1.0], [1.0, -1.0]],
        dtype=torch.float32,
        device=DEVICE,
    ) / math.sqrt(2)

    positive = torch.clamp(hadamard.T, min=0)
    negative = torch.clamp(-hadamard.T, min=0)
    top = torch.cat([positive, negative], dim=0)
    bottom = torch.cat([negative, positive], dim=0)
    return torch.cat([top, bottom], dim=1)


def optical_layout(left_bond, right_bond):
    try:
        wavelengths_nm = ACTIVE_WAVELENGTHS_NM_BY_LEFT_BOND[left_bond]
        phase_factors = LINEAR_PHASE_FACTORS_BY_RIGHT_BOND[right_bond]
    except KeyError as error:
        raise ValueError(
            f"No optical layout is configured for bonds "
            f"({left_bond}, {right_bond})."
        ) from error

    if len(wavelengths_nm) != left_bond:
        raise ValueError(
            "The number of active wavelengths must equal the left bond."
        )
    if len(phase_factors) != right_bond:
        raise ValueError(
            "The number of phase factors must equal the right bond."
        )
    return wavelengths_nm, phase_factors


def run_optical_tensor_matrix(
    potmm,
    tensor,
    matrix,
):
    """Run one active-layout POTMM and return its raw dynamic readout."""

    left_bond, input_rows, _ = tensor.shape
    wavelengths_nm, phase_factors = optical_layout(
        left_bond,
        input_rows,
    )

    field, metadata = potmm(
        tensor,
        matrix,
        active_wavelengths_nm=wavelengths_nm,
        linear_phase_factors=phase_factors,
        return_metadata=True,
    )
    readout = readoutresults(
        field,
        metadata,
        reducer=READOUT_REDUCER,
    )
    return readout


def calibration_signature():
    return {
        "version": 2,
        "bond2_shapes": tuple(BOND2_SHAPES),
        "active_wavelengths_nm": dict(
            ACTIVE_WAVELENGTHS_NM_BY_LEFT_BOND
        ),
        "linear_phase_factors": dict(
            LINEAR_PHASE_FACTORS_BY_RIGHT_BOND
        ),
        "reducer": READOUT_REDUCER,
        "detector_margin_pixels": DETECTOR_MARGIN_PIXELS,
        "wavelength_bin_width_nm": WAVELENGTH_BIN_WIDTH_NM,
    }


def calibration_is_compatible(payload):
    if not isinstance(payload, dict):
        return False
    if payload.get("signature") != calibration_signature():
        return False

    tensors = payload.get("tensors")
    if not isinstance(tensors, (list, tuple)):
        return False
    if len(tensors) != NUM_QUBITS:
        return False

    for tensor, shape in zip(tensors, BOND2_SHAPES):
        left_bond, _, right_bond = shape
        if tuple(tensor.shape) != (
            left_bond,
            4,
            right_bond,
        ):
            return False
    return True


def generate_all_one_calibration(potmm):
    """Generate only the three unique bond-2 optical layouts."""

    print("Generating dynamic bond-2 all-one calibration...")
    identity = torch.eye(
        4,
        dtype=torch.float32,
        device=DEVICE,
    )
    cache = {}
    tensors = []

    with torch.no_grad():
        for left_bond, _, right_bond in BOND2_SHAPES:
            key = (left_bond, right_bond)
            if key not in cache:
                all_one = torch.ones(
                    (left_bond, right_bond, 4),
                    dtype=torch.float32,
                    device=DEVICE,
                )
                cache[key] = run_optical_tensor_matrix(
                    potmm,
                    all_one,
                    identity,
                ).cpu()
                print(
                    "  calibrated layout",
                    key,
                    "->",
                    tuple(cache[key].shape),
                )
            tensors.append(cache[key].clone())

    payload = {
        "signature": calibration_signature(),
        "tensors": tensors,
    }
    torch.save(payload, CALIBRATION_FILE)
    print("Saved calibration:", CALIBRATION_FILE)
    return tensors


def load_or_generate_calibration(potmm):
    if CALIBRATION_FILE.exists() and not REGENERATE_CALIBRATION:
        payload = torch.load(
            CALIBRATION_FILE,
            map_location="cpu",
        )
        if calibration_is_compatible(payload):
            print("Loaded calibration:", CALIBRATION_FILE)
            return payload["tensors"]
        print("Stored calibration is incompatible; regenerating it.")

    return generate_all_one_calibration(potmm)


def optical_hadamard_layer(
    mps,
    encoded_hadamard,
    potmm,
    calibration,
):
    raw_results = []

    with torch.no_grad():
        for site, tensor in enumerate(mps):
            left_bond, _, right_bond = tensor.shape
            physical_last = tensor.real.transpose(1, 2)
            positive = torch.clamp(physical_last, min=0)
            negative = torch.clamp(-physical_last, min=0)
            signed_tensor = torch.cat(
                [positive, negative],
                dim=2,
            )

            scale = signed_tensor.abs().amax()
            if scale <= INPUT_SCALE_EPS:
                raw_results.append(
                    torch.zeros(
                        (left_bond, 4, right_bond),
                        dtype=torch.float32,
                    )
                )
                continue

            signed_tensor = signed_tensor / scale
            readout = run_optical_tensor_matrix(
                potmm,
                signed_tensor,
                encoded_hadamard,
            )
            readout = readout * scale.to(
                device=readout.device,
                dtype=readout.dtype,
            )
            raw_results.append(readout)

            del (
                physical_last,
                positive,
                negative,
                signed_tensor,
                scale,
                readout,
            )

    decoded = getresults(
        raw_results,
        calibration,
        ref=None,
    )
    return [tensor.to(DEVICE) for tensor in decoded]


def assert_bond2_shapes(mps, stage):
    actual = tuple(tuple(tensor.shape) for tensor in mps)
    if actual != BOND2_SHAPES:
        raise RuntimeError(
            f"Unexpected MPS shapes after {stage}: {actual}; "
            f"expected {BOND2_SHAPES}."
        )


def main():
    print("Device:", DEVICE)
    print("Maximum MPS bond:", MAX_BOND)

    configured_wavelengths_nm = tuple(
        sorted(
            {
                wavelength
                for values in ACTIVE_WAVELENGTHS_NM_BY_LEFT_BOND.values()
                for wavelength in values
            }
        )
    )
    potmm = build_configurable_potmm(
        configured_wavelengths_nm,
        detector_margin_pixels=DETECTOR_MARGIN_PIXELS,
        wavelength_bin_width_nm=WAVELENGTH_BIN_WIDTH_NM,
        device=DEVICE,
    )

    print("Configured wavelengths (nm):", configured_wavelengths_nm)
    for left_bond, right_bond in sorted(
        {(shape[0], shape[2]) for shape in BOND2_SHAPES}
    ):
        wavelengths_nm, phase_factors = optical_layout(
            left_bond,
            right_bond,
        )
        safe_limit = potmm.maximum_safe_phase_factor(
            wavelengths_nm
        )
        peak_columns = potmm.predicted_peak_columns(
            wavelengths_nm,
            phase_factors,
        )
        print(
            f"Layout ({left_bond}, {right_bond}): "
            f"wavelengths={wavelengths_nm}, phases={phase_factors}, "
            f"safe |q|<={safe_limit:.4f}"
        )
        print("  predicted columns:", peak_columns.round(1).tolist())

    calibration = load_or_generate_calibration(potmm)

    random.seed(RANDOM_SEED)
    state_dimension = 2**NUM_QUBITS
    target = random.randrange(state_dimension)
    print("Target:", target, index_to_bitlist(target, NUM_QUBITS))

    mps = make_equal_superposition_mps(NUM_QUBITS)
    oracle = build_oracle(NUM_QUBITS, target)
    phase_zero = build_phase_zero(NUM_QUBITS)
    encoded_hadamard = build_encoded_hadamard()

    theta = math.asin(1 / math.sqrt(state_dimension))
    iterations = int(
        round(math.pi / (4 * theta) - 0.5)
    )
    print("Grover iterations:", iterations)

    target_probabilities = []
    start_time = time.time()

    for iteration in range(iterations):
        mps = [tensor.to(DTYPE) for tensor in mps]
        mps = apply_block_gate(mps, oracle)
        assert_bond2_shapes(mps, "oracle")

        mps = optical_hadamard_layer(
            mps,
            encoded_hadamard,
            potmm,
            calibration,
        )
        assert_bond2_shapes(mps, "first optical H layer")

        mps = [tensor.to(DTYPE) for tensor in mps]
        mps = apply_block_gate(mps, phase_zero)
        assert_bond2_shapes(mps, "phase-zero gate")

        mps = optical_hadamard_layer(
            mps,
            encoded_hadamard,
            potmm,
            calibration,
        )
        assert_bond2_shapes(mps, "second optical H layer")

        mps, state = normalize_and_compress(mps)
        assert_bond2_shapes(mps, "normalization")

        target_probability = state[target].abs().square().real.item()
        target_probabilities.append(target_probability)
        print(
            f"Iteration {iteration + 1}: "
            f"target probability = {target_probability:.6f}"
        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed = time.time() - start_time
    print(f"Total time: {elapsed:.2f} s")

    final_state = mps_to_full_vector(mps)
    final_state = final_state / torch.linalg.vector_norm(final_state)
    final_state_numpy = final_state.detach().cpu().numpy()
    probabilities = np.abs(final_state_numpy) ** 2

    top_indices = np.argsort(probabilities)[::-1][:10]
    print("Top results (index, bit string, probability):")
    for index in top_indices:
        print(
            int(index),
            index_to_bitlist(int(index), NUM_QUBITS),
            float(probabilities[index]),
        )

    np.save(FINAL_STATE_FILE, final_state_numpy)
    np.save(
        TARGET_PROBABILITY_FILE,
        np.asarray(target_probabilities),
    )
    print("Saved:", FINAL_STATE_FILE)
    print("Saved:", TARGET_PROBABILITY_FILE)


if __name__ == "__main__":
    main()
