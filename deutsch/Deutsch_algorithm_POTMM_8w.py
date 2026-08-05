"""
Deutsch algorithm simulation using POTMM_8 and Readout_results.

Four oracle circuits are evaluated in one optical propagation.  The positive
parts of their 4 x 4 circuit matrices are encoded on wavelengths 1-4, and the
negative magnitudes are encoded on wavelengths 5-8.  After optical readout,
the two wavelength groups are subtracted to recover signed real matrices.

Basis ordering is |00>, |01>, |10>, |11>, with the left qubit as the
high-order bit.  The standard Deutsch input is |01>.
"""

import gc
import os
from pathlib import Path

# ``expandable_segments`` is currently unsupported by the Windows CUDA
# allocator.  Enabling it only on non-Windows platforms avoids a harmless but
# distracting warning without changing the numerical calculation.
if os.name != "nt":
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "expandable_segments:True",
    )
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

from POTMM_8 import Bigfunc
from Readout_results import readoutresults


DTYPE = torch.float32

WAVELENGTHS = (
    0.510e-6,
    0.520e-6,
    0.530e-6,
    0.540e-6,
    0.550e-6,
    0.560e-6,
    0.570e-6,
    0.580e-6,
)

NUM_WAVELENGTHS = 8
NUM_ORACLES = 4
MATRIX_SIZE = 4

Z = 300e-3
PIXEL_SIZE = 3.6e-6
GRID_SIZE = 3000
APERTURE_RATE = 4

# Readout_results.py has W[4] = 8 and L[4] = 4.
READOUT_SITE = 4

ORACLE_NAMES = (
    "constant 0",
    "constant 1",
    "balanced 0",
    "balanced 1",
)

CALIBRATION_FILE = Path(
    "Deutsch_POTMM_8w_calibration_readout.pt"
)
RAW_FIELD_FILE = Path(
    "Deutsch_algorithm_POTMM_8w_raw_field.npy"
)
READOUT_FILE = Path(
    "Deutsch_algorithm_POTMM_8w_readout.pt"
)
MATRICES_FILE = Path(
    "Deutsch_algorithm_POTMM_8w_matrices.npy"
)
PROBABILITIES_FILE = Path(
    "Deutsch_algorithm_POTMM_8w_probabilities.npy"
)


def kron(*operators):
    """Kronecker product of a sequence of torch matrices."""

    result = operators[0]
    for operator in operators[1:]:
        result = torch.kron(result, operator)
    return result


def build_deutsch_circuit_matrices():
    """Return the four complete Deutsch circuit matrices, shape [4, 4, 4]."""

    identity = torch.eye(2, dtype=DTYPE)
    pauli_x = torch.tensor(
        [[0.0, 1.0], [1.0, 0.0]],
        dtype=DTYPE,
    )
    hadamard = torch.tensor(
        [[1.0, 1.0], [1.0, -1.0]],
        dtype=DTYPE,
    ) / np.sqrt(2)

    constant_0 = kron(identity, identity)
    constant_1 = kron(identity, pauli_x)

    balanced_0 = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=DTYPE,
    )
    balanced_1 = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=DTYPE,
    )

    oracles = torch.stack(
        (
            constant_0,
            constant_1,
            balanced_0,
            balanced_1,
        )
    )

    initial_hadamards = kron(hadamard, hadamard)
    final_hadamard = kron(hadamard, identity)

    return torch.stack(
        [
            final_hadamard
            @ oracle
            @ initial_hadamards
            for oracle in oracles
        ]
    )


def encode_positive_negative(circuit_matrices):
    """Map four signed matrices to eight non-negative wavelength channels."""

    positive = torch.clamp(circuit_matrices, min=0)
    negative = torch.clamp(-circuit_matrices, min=0)
    encoded = torch.cat((positive, negative), dim=0)

    expected_shape = (
        NUM_WAVELENGTHS,
        MATRIX_SIZE,
        MATRIX_SIZE,
    )
    if tuple(encoded.shape) != expected_shape:
        raise RuntimeError(
            f"Encoded tensor has shape {tuple(encoded.shape)}, "
            f"expected {expected_shape}."
        )

    return encoded


def build_optical_processor(device):
    """Build the wavelength-streaming POTMM_8 processor."""

    potmm, _ = Bigfunc(
        wavelengths=WAVELENGTHS,
        z=Z,
        pixel_size=PIXEL_SIZE,
        grid_size=GRID_SIZE,
        aperture_rate=APERTURE_RATE,
        device_override=device,
    )

    # Keep the old two-item return convention.  The optimized POTMM computes
    # padding internally and ignores the compatibility placeholder.
    return potmm, None


def optical_readout(
    potmm,
    pad_weight,
    input_tensor,
    input_matrix,
    raw_field_file=None,
):
    """Run POTMM_8 once and extract an [8, 4, 4] amplitude tensor."""

    with torch.inference_mode():
        raw_field = potmm(
            input_tensor,
            input_matrix,
            pad_weight,
        )

        if raw_field_file is not None:
            np.save(raw_field_file, raw_field)

        result = readoutresults(
            raw_field,
            round=0,
            round2=0,
            site=READOUT_SITE,
        )

    del raw_field
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    expected_shape = (
        NUM_WAVELENGTHS,
        MATRIX_SIZE,
        MATRIX_SIZE,
    )
    if tuple(result.shape) != expected_shape:
        raise RuntimeError(
            f"Readout has shape {tuple(result.shape)}, "
            f"expected {expected_shape}."
        )

    return result


def load_or_create_calibration(potmm, pad_weight):
    """Load cached all-one calibration, or obtain it with one propagation."""

    if CALIBRATION_FILE.exists():
        calibration = torch.load(
            CALIBRATION_FILE,
            map_location="cpu",
        )
        print(f"Loaded calibration: {CALIBRATION_FILE}")
    else:
        calibration_tensor = torch.ones(
            (
                NUM_WAVELENGTHS,
                MATRIX_SIZE,
                MATRIX_SIZE,
            ),
            dtype=DTYPE,
        )
        calibration_matrix = torch.eye(
            MATRIX_SIZE,
            dtype=DTYPE,
        )

        calibration = optical_readout(
            potmm,
            pad_weight,
            calibration_tensor,
            calibration_matrix,
        )
        torch.save(calibration, CALIBRATION_FILE)
        print(f"Saved calibration: {CALIBRATION_FILE}")

    expected_shape = (
        NUM_WAVELENGTHS,
        MATRIX_SIZE,
        MATRIX_SIZE,
    )
    if tuple(calibration.shape) != expected_shape:
        raise RuntimeError(
            f"Calibration has shape {tuple(calibration.shape)}, "
            f"expected {expected_shape}."
        )

    return calibration.to(DTYPE)


def decode_signed_matrices(optical_result, calibration, reference):
    """Calibrate, subtract negative channels, and restore matrix axes."""

    threshold = calibration.max() * 1e-8
    valid = calibration > threshold
    calibrated = torch.zeros_like(optical_result)
    calibrated[valid] = (
        optical_result[valid]
        / calibration[valid]
    )

    # readoutresults returns [wavelength, matrix-output, matrix-row].
    # The transpose restores [oracle, output-state, input-state].
    signed = (
        calibrated[:NUM_ORACLES]
        - calibrated[NUM_ORACLES:]
    ).transpose(1, 2)

    # POTMM fields are independently max-normalized.  Restore the reference
    # matrix scale oracle by oracle without changing relative entries.
    optical_scale = signed.abs().amax(
        dim=(1, 2),
        keepdim=True,
    ).clamp_min(torch.finfo(signed.dtype).eps)
    reference_scale = reference.abs().amax(
        dim=(1, 2),
        keepdim=True,
    )

    return signed / optical_scale * reference_scale


def state_fidelity(predicted, reference):
    """Column-wise pure-state fidelity for real state vectors."""

    overlap = torch.sum(
        predicted * reference,
        dim=1,
    ).square()
    predicted_norm = torch.sum(
        predicted.square(),
        dim=1,
    )
    reference_norm = torch.sum(
        reference.square(),
        dim=1,
    )

    denominator = (
        predicted_norm * reference_norm
    ).clamp_min(torch.finfo(predicted.dtype).eps)

    return overlap / denominator


def deutsch_probabilities(circuit_matrices, input_index=1):
    """Return basis probabilities for the standard input |01>."""

    states = circuit_matrices[:, :, input_index]
    norms = torch.linalg.vector_norm(
        states,
        dim=1,
        keepdim=True,
    ).clamp_min(torch.finfo(states.dtype).eps)
    states = states / norms
    return states.square()


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    reference = build_deutsch_circuit_matrices()
    encoded_tensor = encode_positive_negative(reference)
    identity_matrix = torch.eye(
        MATRIX_SIZE,
        dtype=DTYPE,
    )

    potmm, pad_weight = build_optical_processor(device)
    calibration = load_or_create_calibration(
        potmm,
        pad_weight,
    )

    optical_result = optical_readout(
        potmm,
        pad_weight,
        encoded_tensor,
        identity_matrix,
        raw_field_file=RAW_FIELD_FILE,
    )
    torch.save(optical_result, READOUT_FILE)

    recovered = decode_signed_matrices(
        optical_result,
        calibration,
        reference,
    )

    fidelities = state_fidelity(
        recovered,
        reference,
    )
    probabilities = deutsch_probabilities(
        recovered,
        input_index=1,
    )

    np.save(
        MATRICES_FILE,
        recovered.cpu().numpy(),
    )
    np.save(
        PROBABILITIES_FILE,
        probabilities.cpu().numpy(),
    )

    for oracle_index, oracle_name in enumerate(ORACLE_NAMES):
        print(f"\n{oracle_name}:")
        print(
            np.round(
                recovered[oracle_index].cpu().numpy(),
                3,
            )
        )
        print(
            "  mean state fidelity = "
            f"{fidelities[oracle_index].mean().item():.6f}"
        )

        probability = probabilities[oracle_index]
        p_constant = probability[:2].sum().item()
        p_balanced = probability[2:].sum().item()
        classification = (
            "constant"
            if p_constant >= p_balanced
            else "balanced"
        )
        print(
            "  P(q1=0 | input |01>) = "
            f"{p_constant:.6f}"
        )
        print(
            "  P(q1=1 | input |01>) = "
            f"{p_balanced:.6f}"
        )
        print(f"  classification = {classification}")

    print(f"\nSaved raw field: {RAW_FIELD_FILE}")
    print(f"Saved optical readout: {READOUT_FILE}")
    print(f"Saved recovered matrices: {MATRICES_FILE}")
    print(f"Saved probabilities: {PROBABILITIES_FILE}")


if __name__ == "__main__":
    main()
