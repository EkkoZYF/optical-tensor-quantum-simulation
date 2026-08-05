"""Closed-loop real brickwork-circuit benchmark for POTMM MPS simulation.

The benchmark separates three sources of error by evolving the same random
real circuit along three paths:

1. an exact state vector (no MPS truncation),
2. a digital MPS truncated to ``chi_max``, and
3. a closed-loop POTMM MPS truncated to the same ``chi_max``.

Each brickwork layer contains independent single-qubit ``Ry`` rotations,
followed by nearest-neighbour CNOTs.  CNOT pairs alternate between
``(0,1),(2,3),...`` and ``(1,2),(3,4),...``.  The rotations are applied by
ordinary tensor contraction in the digital path and by POTMM in the optical
path.  CNOT updates and SVD truncations are digital in both MPS paths.

The primary depth-resolved metrics are

``truncation_fidelity``
    fidelity(digital truncated MPS, exact state),

``closed_loop_optical_fidelity``
    fidelity(POTMM MPS, digital truncated MPS), and

``total_fidelity``
    fidelity(POTMM MPS, exact state).

Before every two-site SVD, the MPS is placed in mixed canonical form around
the updated bond.  The reported discarded singular-value weight therefore
has its usual Schmidt-weight interpretation.  The code also measures the
immediate POTMM error of each local Ry contraction using the same optical
input tensor; this reference is used only for diagnostics and is never fed
back into the simulation.

No raw optical fields are saved.  A small NPZ checkpoint is written after
each sample, bond cap, and depth, so interrupted runs resume automatically.

Examples
--------
Quick interface check without diffraction::

    python test_brickwork_mps_scaling.py --digital-only --samples 1 --max-depth 2

Short POTMM test::

    python test_brickwork_mps_scaling.py --samples 1 --max-depth 2 --bonds 2

Recommended benchmark::

    python test_brickwork_mps_scaling.py --samples 10 --max-depth 6 --bonds 2 4 8
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from POTMM_configurable import build_configurable_potmm
from Readout_results_bond2 import getresults, readoutresults


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REAL_DTYPE = torch.float32

DEFAULT_NUM_QUBITS = 8
DEFAULT_MAX_DEPTH = 6
DEFAULT_SAMPLES = 10
DEFAULT_MAX_BONDS = (2, 4, 8)
DEFAULT_RANDOM_SEED = 20260803
DEFAULT_OUTPUT_ROOT = Path("brickwork_mps_scaling")
CALIBRATION_FILENAME = "brickwork_all_one_calibration.pt"

# Nested channel layouts.  A tensor with left bond L uses L wavelengths; a
# tensor with right bond R uses R phase factors.  The same layouts were used
# by the dense-MPS bond-scaling test.
WAVELENGTH_LAYOUTS_NM = {
    1: (510.0,),
    2: (510.0, 552.0),
    4: (510.0, 522.0, 540.0, 552.0),
    8: (510.0, 516.0, 522.0, 528.0, 534.0, 540.0, 546.0, 552.0),
}
PHASE_LAYOUTS = {
    1: (0.20,),
    2: (0.20, 0.36),
    4: (0.12, 0.20, 0.28, 0.36),
    8: (0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.36, 0.40),
}

DETECTOR_MARGIN_PIXELS = 400
WAVELENGTH_BIN_WIDTH_NM = 6.0
READOUT_REDUCER = "max"

EPS = 1e-12
SIGN_REFERENCE_THRESHOLD = 1e-6
LAYOUT_OVERLAP_TOLERANCE_PIXELS = 0.5


def _torch_load(path):
    """Load a trusted local checkpoint across PyTorch default changes."""

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def ry_gate(angle, *, device=DEVICE, dtype=REAL_DTYPE):
    """Return the real single-qubit rotation exp(-i angle Y / 2)."""

    half = 0.5 * float(angle)
    cosine = math.cos(half)
    sine = math.sin(half)
    return torch.tensor(
        [[cosine, -sine], [sine, cosine]],
        device=device,
        dtype=dtype,
    )


def cnot_gate(*, device=DEVICE, dtype=REAL_DTYPE):
    """Return a CNOT whose left qubit is the control."""

    return torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        device=device,
        dtype=dtype,
    )


def brickwork_pairs(num_qubits, depth):
    """Nearest-neighbour pairs for one 1-indexed brickwork depth."""

    start = 0 if depth % 2 == 1 else 1
    return tuple((site, site + 1) for site in range(start, num_qubits - 1, 2))


def make_zero_mps(num_qubits):
    zero = torch.tensor([1.0, 0.0], device=DEVICE, dtype=REAL_DTYPE)
    return [zero.reshape(1, 2, 1).clone() for _ in range(num_qubits)]


def mps_to_state(mps):
    state = mps[0]
    for tensor in mps[1:]:
        state = torch.tensordot(state, tensor, dims=([-1], [0]))
    return state.reshape(-1)


def normalize_mps(mps):
    """Normalize an MPS by one harmless global scale on its first tensor."""

    state = mps_to_state(mps)
    norm = torch.linalg.vector_norm(state)
    if not torch.isfinite(norm) or norm <= EPS:
        raise RuntimeError("An MPS became zero or non-finite.")
    mps[0] = mps[0] / norm
    return mps, state / norm, float(norm.detach().cpu())


def apply_one_site_to_state(state, gate, site, num_qubits):
    tensor = state.reshape([2] * num_qubits)
    moved = tensor.movedim(site, 0).reshape(2, -1)
    output = (gate @ moved).reshape([2] + [2] * (num_qubits - 1))
    return output.movedim(0, site).reshape(-1)


def apply_two_site_to_state(state, gate, first_site, num_qubits):
    second_site = first_site + 1
    tensor = state.reshape([2] * num_qubits)
    moved = tensor.movedim(
        (first_site, second_site),
        (0, 1),
    ).reshape(4, -1)
    output = (gate @ moved).reshape([2, 2] + [2] * (num_qubits - 2))
    return output.movedim(
        (0, 1),
        (first_site, second_site),
    ).reshape(-1)


def digital_one_site_contraction(tensor, gate):
    output = torch.tensordot(gate, tensor, dims=([1], [1]))
    return output.permute(1, 0, 2).contiguous()


def canonicalize_around_pair(mps, first_site):
    """Put the orthogonality centre on an adjacent two-site block."""

    if not 0 <= first_site < len(mps) - 1:
        raise IndexError("first_site does not identify an adjacent pair.")

    # Left-normalize every tensor strictly left of the pair.
    for site in range(first_site):
        tensor = mps[site]
        left, physical, right = tensor.shape
        matrix = tensor.reshape(left * physical, right)
        q_matrix, r_matrix = torch.linalg.qr(matrix, mode="reduced")
        new_right = q_matrix.shape[1]
        mps[site] = q_matrix.reshape(left, physical, new_right)
        mps[site + 1] = torch.tensordot(
            r_matrix,
            mps[site + 1],
            dims=([1], [0]),
        )

    # Right-normalize every tensor strictly right of the pair.
    for site in range(len(mps) - 1, first_site + 1, -1):
        tensor = mps[site]
        left, physical, right = tensor.shape
        matrix = tensor.reshape(left, physical * right)
        q_matrix, r_matrix = torch.linalg.qr(
            matrix.T,
            mode="reduced",
        )
        new_left = q_matrix.shape[1]
        mps[site] = q_matrix.T.reshape(new_left, physical, right)
        transfer = r_matrix.T
        mps[site - 1] = torch.tensordot(
            mps[site - 1],
            transfer,
            dims=([-1], [0]),
        )
    return mps


def apply_two_site_gate_truncated(mps, gate, first_site, max_bond):
    """Apply an adjacent gate and return its discarded Schmidt weight."""

    canonicalize_around_pair(mps, first_site)
    first = mps[first_site]
    second = mps[first_site + 1]
    theta = torch.tensordot(first, second, dims=([-1], [0]))
    left_bond, _, _, right_bond = theta.shape
    theta = theta.reshape(left_bond, 4, right_bond)
    theta = torch.tensordot(gate, theta, dims=([1], [1]))
    theta = theta.permute(1, 0, 2).contiguous()

    matrix = theta.reshape(left_bond * 2, 2 * right_bond)
    u_matrix, singular_values, vh_matrix = torch.linalg.svd(
        matrix,
        full_matrices=False,
    )
    kept = min(int(max_bond), singular_values.numel())
    total_weight = singular_values.square().sum()
    if total_weight <= EPS or not torch.isfinite(total_weight):
        raise RuntimeError("A two-site SVD became zero or non-finite.")
    discarded_weight = singular_values[kept:].square().sum() / total_weight

    u_matrix = u_matrix[:, :kept]
    singular_values = singular_values[:kept]
    vh_matrix = vh_matrix[:kept, :]
    mps[first_site] = u_matrix.reshape(left_bond, 2, kept)
    mps[first_site + 1] = (
        singular_values.unsqueeze(1) * vh_matrix
    ).reshape(kept, 2, right_bond)
    return float(discarded_weight.detach().cpu())


def state_fidelity(first, second):
    first = torch.as_tensor(first, dtype=torch.float64).reshape(-1)
    second = torch.as_tensor(second, dtype=torch.float64).reshape(-1)
    first_norm = torch.linalg.vector_norm(first)
    second_norm = torch.linalg.vector_norm(second)
    if first_norm <= EPS or second_norm <= EPS:
        raise RuntimeError("Cannot compare a zero state.")
    overlap = torch.dot(first, second)
    value = overlap.square() / (first_norm.square() * second_norm.square())
    return float(torch.clamp(value, 0.0, 1.0))


def aligned_relative_l2(first, reference):
    """Relative L2 after one diagnostic-only global real scalar fit."""

    first = torch.as_tensor(first, dtype=torch.float64).reshape(-1)
    reference = torch.as_tensor(reference, dtype=torch.float64).reshape(-1)
    denominator = torch.dot(first, first)
    reference_norm = torch.linalg.vector_norm(reference)
    if denominator <= EPS or reference_norm <= EPS:
        raise RuntimeError("Cannot align a zero vector.")
    scale = torch.dot(first, reference) / denominator
    error = torch.linalg.vector_norm(scale * first - reference)
    return float(error / reference_norm)


def compare_local_tensors(optical, reference):
    optical = torch.as_tensor(optical, dtype=torch.float64).reshape(-1)
    reference = torch.as_tensor(reference, dtype=torch.float64).reshape(-1)
    optical_norm = torch.linalg.vector_norm(optical)
    reference_norm = torch.linalg.vector_norm(reference)
    if optical_norm <= EPS or reference_norm <= EPS:
        raise RuntimeError("Cannot compare a zero local tensor.")

    overlap = torch.dot(optical, reference)
    fidelity = overlap.square() / (
        optical_norm.square() * reference_norm.square()
    )
    fidelity = float(torch.clamp(fidelity, 0.0, 1.0))
    scale = overlap / optical_norm.square()
    aligned = scale * optical
    relative_l2 = torch.linalg.vector_norm(aligned - reference) / reference_norm

    threshold = max(
        SIGN_REFERENCE_THRESHOLD * float(reference.abs().amax()),
        EPS,
    )
    valid = reference.abs() > threshold
    if valid.any():
        sign_agreement = (
            torch.sign(aligned[valid]) == torch.sign(reference[valid])
        ).to(torch.float64).mean()
    else:
        sign_agreement = torch.tensor(float("nan"), dtype=torch.float64)
    return {
        "fidelity": fidelity,
        "relative_l2_error": float(relative_l2),
        "sign_agreement": float(sign_agreement),
    }


def encode_signed_real_gate(gate):
    gate = torch.as_tensor(gate, device=DEVICE, dtype=REAL_DTYPE)
    if tuple(gate.shape) != (2, 2):
        raise ValueError("A local gate must have shape (2, 2).")
    positive = torch.clamp(gate.T, min=0)
    negative = torch.clamp(-gate.T, min=0)
    top = torch.cat([positive, negative], dim=0)
    bottom = torch.cat([negative, positive], dim=0)
    return torch.cat([top, bottom], dim=1)


def configured_wavelengths_nm(max_bonds):
    dimensions = {1}
    for value in max_bonds:
        dimensions.update(d for d in WAVELENGTH_LAYOUTS_NM if d <= value)
    return tuple(
        sorted(
            {
                wavelength
                for dimension in dimensions
                for wavelength in WAVELENGTH_LAYOUTS_NM[dimension]
            }
        )
    )


class GeometryOnlyPOTMM:
    """POTMM geometry without allocating diffraction grids.

    This is used only by ``--digital-only`` so the fast implementation test
    does not reserve the full optical grid.
    """

    def __init__(self, configured_wavelengths):
        self.configured_wavelengths_nm = tuple(configured_wavelengths)
        self.z = 350e-3
        self.pixel_size = 3.6e-6
        self.grid_size = 2500
        self.aperture_rate = 6
        self.grid_size_full = self.grid_size * self.aperture_rate
        self.detector_margin_pixels = DETECTOR_MARGIN_PIXELS

    def maximum_safe_phase_factor(self, active_wavelengths_nm):
        wavelengths = np.asarray(active_wavelengths_nm, dtype=np.float64) * 1e-9
        available_pixels = self.grid_size_full / 2 - self.detector_margin_pixels
        detector_limit = (
            available_pixels
            * self.pixel_size**2
            / (wavelengths.max() * self.z)
        )
        return float(min(0.5 - 1e-6, detector_limit))


def build_processor(max_bonds, *, digital_only=False):
    wavelengths = configured_wavelengths_nm(max_bonds)
    if digital_only:
        return GeometryOnlyPOTMM(wavelengths)
    return build_configurable_potmm(
        wavelengths,
        detector_margin_pixels=DETECTOR_MARGIN_PIXELS,
        wavelength_bin_width_nm=WAVELENGTH_BIN_WIDTH_NM,
        device=DEVICE,
        clear_cache_between_wavelengths=True,
    )


def optical_layout(left_bond, right_bond):
    try:
        wavelengths = WAVELENGTH_LAYOUTS_NM[int(left_bond)]
        phases = PHASE_LAYOUTS[int(right_bond)]
    except KeyError as error:
        raise ValueError(
            f"No optical layout is configured for bonds "
            f"({left_bond}, {right_bond})."
        ) from error
    if len(wavelengths) != left_bond or len(phases) != right_bond:
        raise RuntimeError("An optical channel layout has the wrong length.")
    return wavelengths, phases


def run_raw_potmm(potmm, encoded_tensor, encoded_gate):
    left_bond, right_bond, _ = encoded_tensor.shape
    wavelengths, phases = optical_layout(left_bond, right_bond)
    field, metadata = potmm(
        encoded_tensor,
        encoded_gate,
        active_wavelengths_nm=wavelengths,
        linear_phase_factors=phases,
        return_metadata=True,
    )
    raw = readoutresults(field, metadata, reducer=READOUT_REDUCER)
    del field
    return raw


def potmm_configuration_payload(potmm):
    return {
        "version": 1,
        "wavelength_layouts_nm": {
            str(key): list(value) for key, value in WAVELENGTH_LAYOUTS_NM.items()
        },
        "phase_layouts": {
            str(key): list(value) for key, value in PHASE_LAYOUTS.items()
        },
        "detector_margin_pixels": DETECTOR_MARGIN_PIXELS,
        "wavelength_bin_width_nm": WAVELENGTH_BIN_WIDTH_NM,
        "readout_reducer": READOUT_REDUCER,
        "configured_wavelengths_nm": list(potmm.configured_wavelengths_nm),
        "z_m": potmm.z,
        "pixel_size_m": potmm.pixel_size,
        "grid_size": potmm.grid_size,
        "aperture_rate": potmm.aperture_rate,
        "grid_size_full": potmm.grid_size_full,
    }


def _json_signature(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


class CalibrationStore:
    """Lazy, target-independent all-one calibrations for bond pairs."""

    def __init__(self, potmm, path, regenerate=False):
        self.potmm = potmm
        self.path = Path(path)
        self.signature = _json_signature(potmm_configuration_payload(potmm))
        self.tensors = {}

        if self.path.is_file() and not regenerate:
            payload = _torch_load(self.path)
            if (
                isinstance(payload, dict)
                and payload.get("configuration_signature") == self.signature
                and isinstance(payload.get("calibration"), dict)
            ):
                for key, value in payload["calibration"].items():
                    tensor = torch.as_tensor(value, dtype=REAL_DTYPE).cpu()
                    if tensor.ndim == 3 and torch.all(torch.isfinite(tensor)):
                        self.tensors[str(key)] = tensor
                print(
                    f"Loaded {len(self.tensors)} calibration layout(s):",
                    self.path,
                )
            else:
                print("Stored calibration is incompatible; starting a new one.")

    @staticmethod
    def _key(left_bond, right_bond):
        return f"{int(left_bond)}x{int(right_bond)}"

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_suffix(".inprogress.pt")
        torch.save(
            {
                "configuration_signature": self.signature,
                "calibration": self.tensors,
            },
            partial,
        )
        os.replace(partial, self.path)

    def get(self, left_bond, right_bond):
        key = self._key(left_bond, right_bond)
        expected_shape = (int(left_bond), 4, int(right_bond))
        tensor = self.tensors.get(key)
        if (
            tensor is not None
            and tuple(tensor.shape) == expected_shape
            and torch.all(torch.isfinite(tensor))
            and tensor.abs().amax() > EPS
        ):
            return tensor

        print(f"Generating all-one calibration for bonds {key}...")
        all_one = torch.ones(
            (left_bond, right_bond, 4),
            device=DEVICE,
            dtype=REAL_DTYPE,
        )
        identity = torch.eye(4, device=DEVICE, dtype=REAL_DTYPE)
        with torch.no_grad():
            tensor = run_raw_potmm(self.potmm, all_one, identity).cpu()
        if tuple(tensor.shape) != expected_shape:
            raise RuntimeError(
                f"Calibration {key} has shape {tuple(tensor.shape)}, "
                f"expected {expected_shape}."
            )
        if not torch.all(torch.isfinite(tensor)) or tensor.abs().amax() <= EPS:
            raise RuntimeError(f"Calibration {key} is zero or non-finite.")
        self.tensors[key] = tensor
        self._save()
        return tensor


def optical_one_site_contraction(potmm, tensor, gate, calibrations):
    """Apply one real gate through POTMM without ideal-result correction."""

    left_bond, physical, right_bond = tensor.shape
    if physical != 2:
        raise ValueError("The MPS physical dimension must be two.")
    tensor = tensor.to(device=DEVICE, dtype=REAL_DTYPE)
    physical_last = tensor.transpose(1, 2)
    positive = torch.clamp(physical_last, min=0)
    negative = torch.clamp(-physical_last, min=0)
    encoded_tensor = torch.cat([positive, negative], dim=2)
    input_scale = encoded_tensor.abs().amax()
    if input_scale <= EPS or not torch.isfinite(input_scale):
        raise RuntimeError("The encoded MPS tensor is zero or non-finite.")

    raw = run_raw_potmm(
        potmm,
        encoded_tensor / input_scale,
        encode_signed_real_gate(gate),
    )
    raw = raw * float(input_scale.detach().cpu())
    calibration = calibrations.get(left_bond, right_bond)
    decoded = getresults(
        [raw],
        [calibration],
        ref=None,
        normalize=False,
    )[0]
    if tuple(decoded.shape) != (left_bond, 2, right_bond):
        raise RuntimeError(
            f"Decoded tensor has unexpected shape {tuple(decoded.shape)}."
        )
    if not torch.all(torch.isfinite(decoded)):
        raise RuntimeError("Decoded POTMM tensor contains non-finite values.")
    return decoded.to(device=DEVICE, dtype=REAL_DTYPE)


def _channel_intervals(potmm, left_bond, right_bond):
    wavelengths, phases = optical_layout(left_bond, right_bond)
    center = potmm.grid_size_full / 2.0
    intervals = []
    for phase_index, phase in enumerate(phases):
        for wavelength_index, wavelength_nm in enumerate(wavelengths):
            wavelength_m = wavelength_nm * 1e-9
            column = (
                center
                + phase * wavelength_m * potmm.z / potmm.pixel_size**2
            )
            width = (
                abs(phase)
                * WAVELENGTH_BIN_WIDTH_NM
                * 1e-9
                * potmm.z
                / potmm.pixel_size**2
            )
            intervals.append(
                {
                    "phase_index": phase_index,
                    "wavelength_index": wavelength_index,
                    "center": column,
                    "left": column - width / 2.0,
                    "right": column + width / 2.0,
                }
            )
    return intervals


def validate_layouts(potmm, max_bonds):
    dimensions = sorted(
        {1}.union(
            *[
                {dimension for dimension in WAVELENGTH_LAYOUTS_NM if dimension <= bond}
                for bond in max_bonds
            ]
        )
    )
    diagnostics = []
    for left_bond in dimensions:
        for right_bond in dimensions:
            wavelengths, phases = optical_layout(left_bond, right_bond)
            safe_limit = potmm.maximum_safe_phase_factor(wavelengths)
            if any(abs(phase) > safe_limit for phase in phases):
                raise RuntimeError(
                    f"Layout ({left_bond},{right_bond}) exceeds safe q="
                    f"{safe_limit:.6f}."
                )
            intervals = sorted(
                _channel_intervals(potmm, left_bond, right_bond),
                key=lambda item: item["left"],
            )
            minimum_gap = math.inf
            for first, second in zip(intervals[:-1], intervals[1:]):
                gap = second["left"] - first["right"]
                minimum_gap = min(minimum_gap, gap)
                if gap < -LAYOUT_OVERLAP_TOLERANCE_PIXELS:
                    raise RuntimeError(
                        f"Overlapping readout intervals for layout "
                        f"({left_bond},{right_bond}); overlap={-gap:.3f}px."
                    )
            lower = DETECTOR_MARGIN_PIXELS
            upper = potmm.grid_size_full - DETECTOR_MARGIN_PIXELS
            if any(item["left"] < lower or item["right"] > upper for item in intervals):
                raise RuntimeError(
                    f"Layout ({left_bond},{right_bond}) exceeds detector margins."
                )
            diagnostics.append(
                {
                    "left_bond": left_bond,
                    "right_bond": right_bond,
                    "channel_count": left_bond * right_bond,
                    "safe_phase_limit": safe_limit,
                    "minimum_interval_gap_pixels": (
                        None if not math.isfinite(minimum_gap) else minimum_gap
                    ),
                    "leftmost_column": min(item["left"] for item in intervals),
                    "rightmost_column": max(item["right"] for item in intervals),
                }
            )
    return diagnostics


def circuit_angles(sample_seed, max_depth, num_qubits):
    generator = np.random.default_rng(int(sample_seed))
    return generator.uniform(
        low=-math.pi,
        high=math.pi,
        size=(max_depth, num_qubits),
    ).astype(np.float64)


def _angles_path(output_root, sample_index):
    return output_root / "circuits" / f"sample_{sample_index:04d}.npz"


def load_or_create_angles(
    output_root,
    sample_index,
    sample_seed,
    max_depth,
    num_qubits,
    overwrite=False,
):
    path = _angles_path(output_root, sample_index)
    expected = circuit_angles(sample_seed, max_depth, num_qubits)
    if path.is_file() and not overwrite:
        try:
            with np.load(path, allow_pickle=False) as data:
                stored = np.asarray(data["angles"], dtype=np.float64)
                valid = (
                    int(data["sample_seed"]) == sample_seed
                    and int(data["num_qubits"]) == num_qubits
                    and stored.ndim == 2
                    and stored.shape[1] == num_qubits
                    and np.array_equal(
                        stored[: min(len(stored), max_depth)],
                        expected[: min(len(stored), max_depth)],
                    )
                )
                if valid and stored.shape[0] >= max_depth:
                    return stored[:max_depth]
                if not valid:
                    raise RuntimeError(
                        f"Stored circuit angles are incompatible: {path}. "
                        "Use --overwrite to replace them."
                    )
        except (OSError, KeyError, ValueError) as error:
            raise RuntimeError(
                f"Cannot read stored circuit angles: {path}."
            ) from error

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".inprogress.npz")
    with partial.open("wb") as handle:
        np.savez_compressed(
            handle,
            angles=expected,
            sample_seed=np.asarray(sample_seed, dtype=np.int64),
            num_qubits=np.asarray(num_qubits, dtype=np.int16),
        )
    os.replace(partial, path)
    return expected


def _checkpoint_path(output_root, max_bond, sample_index, depth):
    return (
        output_root
        / f"chi_{max_bond:02d}"
        / f"sample_{sample_index:04d}"
        / f"depth_{depth:03d}.npz"
    )


def checkpoint_is_compatible(
    path,
    signature,
    num_qubits,
    max_bond,
    sample_index,
    sample_seed,
    depth,
):
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            if not (
                int(data["complete"]) == 1
                and str(data["configuration_signature"]) == signature
                and int(data["num_qubits"]) == num_qubits
                and int(data["max_bond"]) == max_bond
                and int(data["sample_index"]) == sample_index
                and int(data["sample_seed"]) == sample_seed
                and int(data["depth"]) == depth
                and data["exact_state"].shape == (2**num_qubits,)
                and data["digital_state"].shape == (2**num_qubits,)
                and data["optical_state"].shape == (2**num_qubits,)
            ):
                return False
            for site in range(num_qubits):
                digital = data[f"digital_mps_{site:02d}"]
                optical = data[f"optical_mps_{site:02d}"]
                if (
                    digital.ndim != 3
                    or optical.ndim != 3
                    or digital.shape[1] != 2
                    or optical.shape[1] != 2
                    or max(digital.shape[0], digital.shape[2]) > max_bond
                    or max(optical.shape[0], optical.shape[2]) > max_bond
                ):
                    return False
            return True
    except (OSError, KeyError, ValueError):
        return False


def save_checkpoint(path, payload, digital_mps, optical_mps):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = dict(payload)
    for site, tensor in enumerate(digital_mps):
        arrays[f"digital_mps_{site:02d}"] = (
            tensor.detach().cpu().numpy().astype(np.float32)
        )
    for site, tensor in enumerate(optical_mps):
        arrays[f"optical_mps_{site:02d}"] = (
            tensor.detach().cpu().numpy().astype(np.float32)
        )
    partial = path.with_suffix(".inprogress.npz")
    with partial.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(partial, path)


def load_checkpoint(path, num_qubits):
    with np.load(path, allow_pickle=False) as data:
        exact_state = torch.from_numpy(data["exact_state"].copy()).to(
            device=DEVICE,
            dtype=REAL_DTYPE,
        )
        digital_mps = [
            torch.from_numpy(data[f"digital_mps_{site:02d}"].copy()).to(
                device=DEVICE,
                dtype=REAL_DTYPE,
            )
            for site in range(num_qubits)
        ]
        optical_mps = [
            torch.from_numpy(data[f"optical_mps_{site:02d}"].copy()).to(
                device=DEVICE,
                dtype=REAL_DTYPE,
            )
            for site in range(num_qubits)
        ]
        digital_retained = float(data["digital_retained_product"])
        optical_retained = float(data["optical_retained_product"])
    return (
        exact_state,
        digital_mps,
        optical_mps,
        digital_retained,
        optical_retained,
    )


def maximum_observed_bond(mps):
    return max(max(tensor.shape[0], tensor.shape[2]) for tensor in mps)


def _combined_discarded_weight(weights):
    retained = 1.0
    for value in weights:
        retained *= max(0.0, 1.0 - float(value))
    return 1.0 - retained


def run_one_depth(
    *,
    depth,
    angles,
    exact_state,
    digital_mps,
    optical_mps,
    max_bond,
    potmm,
    calibrations,
    digital_only,
    digital_retained_product,
    optical_retained_product,
):
    num_qubits = len(digital_mps)
    local_metrics = []

    # The same Ry layer is applied to all three paths.
    for site in range(num_qubits):
        gate = ry_gate(angles[depth - 1, site])
        exact_state = apply_one_site_to_state(
            exact_state,
            gate,
            site,
            num_qubits,
        )
        digital_mps[site] = digital_one_site_contraction(
            digital_mps[site],
            gate,
        )

        local_reference = digital_one_site_contraction(
            optical_mps[site],
            gate,
        )
        if digital_only:
            optical_output = local_reference.clone()
        else:
            optical_output = optical_one_site_contraction(
                potmm,
                optical_mps[site],
                gate,
                calibrations,
            )
        local_metrics.append(compare_local_tensors(optical_output, local_reference))
        optical_mps[site] = optical_output

    cnot = cnot_gate()
    digital_discarded = []
    optical_discarded = []
    for first_site, _ in brickwork_pairs(num_qubits, depth):
        exact_state = apply_two_site_to_state(
            exact_state,
            cnot,
            first_site,
            num_qubits,
        )
        digital_weight = apply_two_site_gate_truncated(
            digital_mps,
            cnot,
            first_site,
            max_bond,
        )
        optical_weight = apply_two_site_gate_truncated(
            optical_mps,
            cnot,
            first_site,
            max_bond,
        )
        digital_discarded.append(digital_weight)
        optical_discarded.append(optical_weight)
        digital_retained_product *= max(0.0, 1.0 - digital_weight)
        optical_retained_product *= max(0.0, 1.0 - optical_weight)

    exact_norm = torch.linalg.vector_norm(exact_state)
    if exact_norm <= EPS or not torch.isfinite(exact_norm):
        raise RuntimeError("The exact state became zero or non-finite.")
    exact_state = exact_state / exact_norm
    digital_mps, digital_state, digital_norm = normalize_mps(digital_mps)
    optical_mps, optical_state, optical_norm = normalize_mps(optical_mps)

    local_fidelities = np.asarray(
        [item["fidelity"] for item in local_metrics],
        dtype=np.float64,
    )
    local_relative_l2 = np.asarray(
        [item["relative_l2_error"] for item in local_metrics],
        dtype=np.float64,
    )
    local_signs = np.asarray(
        [item["sign_agreement"] for item in local_metrics],
        dtype=np.float64,
    )
    digital_discarded_array = np.asarray(digital_discarded, dtype=np.float64)
    optical_discarded_array = np.asarray(optical_discarded, dtype=np.float64)

    metrics = {
        "truncation_fidelity": state_fidelity(digital_state, exact_state),
        "closed_loop_optical_fidelity": state_fidelity(
            optical_state,
            digital_state,
        ),
        "total_fidelity": state_fidelity(optical_state, exact_state),
        "digital_relative_l2_to_exact": aligned_relative_l2(
            digital_state,
            exact_state,
        ),
        "optical_relative_l2_to_digital": aligned_relative_l2(
            optical_state,
            digital_state,
        ),
        "optical_relative_l2_to_exact": aligned_relative_l2(
            optical_state,
            exact_state,
        ),
        "local_contraction_fidelity_mean": float(local_fidelities.mean()),
        "local_contraction_fidelity_std": float(local_fidelities.std(ddof=0)),
        "local_contraction_fidelity_min": float(local_fidelities.min()),
        "local_relative_l2_mean": float(local_relative_l2.mean()),
        "local_relative_l2_std": float(local_relative_l2.std(ddof=0)),
        "local_relative_l2_max": float(local_relative_l2.max()),
        "local_sign_agreement_mean": float(np.nanmean(local_signs)),
        "digital_layer_discarded_weight": _combined_discarded_weight(
            digital_discarded
        ),
        "optical_layer_discarded_weight": _combined_discarded_weight(
            optical_discarded
        ),
        "digital_layer_discarded_mean": float(
            digital_discarded_array.mean() if digital_discarded else 0.0
        ),
        "optical_layer_discarded_mean": float(
            optical_discarded_array.mean() if optical_discarded else 0.0
        ),
        "digital_layer_discarded_max": float(
            digital_discarded_array.max() if digital_discarded else 0.0
        ),
        "optical_layer_discarded_max": float(
            optical_discarded_array.max() if optical_discarded else 0.0
        ),
        "digital_cumulative_discarded_weight": 1.0 - digital_retained_product,
        "optical_cumulative_discarded_weight": 1.0 - optical_retained_product,
        "digital_max_bond_observed": maximum_observed_bond(digital_mps),
        "optical_max_bond_observed": maximum_observed_bond(optical_mps),
        "digital_norm_before_normalization": digital_norm,
        "optical_norm_before_normalization": optical_norm,
    }
    return {
        "exact_state": exact_state,
        "digital_state": digital_state,
        "optical_state": optical_state,
        "digital_mps": digital_mps,
        "optical_mps": optical_mps,
        "digital_retained_product": digital_retained_product,
        "optical_retained_product": optical_retained_product,
        "digital_gate_discarded_weights": digital_discarded_array,
        "optical_gate_discarded_weights": optical_discarded_array,
        "local_contraction_fidelities": local_fidelities,
        "local_relative_l2_errors": local_relative_l2,
        "local_sign_agreements": local_signs,
        "metrics": metrics,
    }


METRIC_NAMES = (
    "truncation_fidelity",
    "closed_loop_optical_fidelity",
    "total_fidelity",
    "digital_relative_l2_to_exact",
    "optical_relative_l2_to_digital",
    "optical_relative_l2_to_exact",
    "local_contraction_fidelity_mean",
    "local_contraction_fidelity_std",
    "local_contraction_fidelity_min",
    "local_relative_l2_mean",
    "local_relative_l2_std",
    "local_relative_l2_max",
    "local_sign_agreement_mean",
    "digital_layer_discarded_weight",
    "optical_layer_discarded_weight",
    "digital_layer_discarded_mean",
    "optical_layer_discarded_mean",
    "digital_layer_discarded_max",
    "optical_layer_discarded_max",
    "digital_cumulative_discarded_weight",
    "optical_cumulative_discarded_weight",
    "digital_max_bond_observed",
    "optical_max_bond_observed",
    "digital_norm_before_normalization",
    "optical_norm_before_normalization",
)


def checkpoint_payload(
    *,
    signature,
    num_qubits,
    max_bond,
    sample_index,
    sample_seed,
    depth,
    result,
):
    payload = {
        "complete": np.asarray(1, dtype=np.int8),
        "configuration_signature": np.asarray(signature),
        "num_qubits": np.asarray(num_qubits, dtype=np.int16),
        "max_bond": np.asarray(max_bond, dtype=np.int16),
        "sample_index": np.asarray(sample_index, dtype=np.int32),
        "sample_seed": np.asarray(sample_seed, dtype=np.int64),
        "depth": np.asarray(depth, dtype=np.int16),
        "exact_state": result["exact_state"].detach().cpu().numpy().astype(np.float32),
        "digital_state": result["digital_state"].detach().cpu().numpy().astype(np.float32),
        "optical_state": result["optical_state"].detach().cpu().numpy().astype(np.float32),
        "digital_retained_product": np.asarray(
            result["digital_retained_product"], dtype=np.float64
        ),
        "optical_retained_product": np.asarray(
            result["optical_retained_product"], dtype=np.float64
        ),
        "digital_gate_discarded_weights": result[
            "digital_gate_discarded_weights"
        ],
        "optical_gate_discarded_weights": result[
            "optical_gate_discarded_weights"
        ],
        "local_contraction_fidelities": result[
            "local_contraction_fidelities"
        ],
        "local_relative_l2_errors": result["local_relative_l2_errors"],
        "local_sign_agreements": result["local_sign_agreements"],
    }
    payload.update(
        {
            key: np.asarray(value, dtype=np.float64)
            for key, value in result["metrics"].items()
        }
    )
    return payload


def _write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".inprogress")
    with partial.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    os.replace(partial, path)


def summarize(
    output_root,
    signature,
    num_qubits,
    max_depth,
    samples,
    max_bonds,
    base_seed,
):
    rows = []
    for max_bond in max_bonds:
        for sample_index in range(samples):
            sample_seed = base_seed + sample_index
            for depth in range(1, max_depth + 1):
                path = _checkpoint_path(
                    output_root,
                    max_bond,
                    sample_index,
                    depth,
                )
                if not checkpoint_is_compatible(
                    path,
                    signature,
                    num_qubits,
                    max_bond,
                    sample_index,
                    sample_seed,
                    depth,
                ):
                    continue
                with np.load(path, allow_pickle=False) as data:
                    row = {
                        "max_bond": max_bond,
                        "sample_index": sample_index,
                        "sample_seed": sample_seed,
                        "depth": depth,
                    }
                    for name in METRIC_NAMES:
                        row[name] = float(data[name])
                rows.append(row)

    summary_rows = []
    for max_bond in max_bonds:
        for depth in range(1, max_depth + 1):
            selected = [
                row
                for row in rows
                if row["max_bond"] == max_bond and row["depth"] == depth
            ]
            if not selected:
                continue
            summary = {
                "max_bond": max_bond,
                "depth": depth,
                "completed_samples": len(selected),
                "expected_samples": samples,
            }
            for name in METRIC_NAMES:
                values = np.asarray([row[name] for row in selected], dtype=np.float64)
                summary[f"{name}_mean"] = float(values.mean())
                summary[f"{name}_std"] = float(values.std(ddof=0))
                summary[f"{name}_min"] = float(values.min())
                summary[f"{name}_max"] = float(values.max())
            summary_rows.append(summary)

    _write_csv(output_root / "depth_metrics.csv", rows)
    _write_csv(output_root / "depth_summary.csv", summary_rows)
    final_rows = [row for row in summary_rows if row["depth"] == max_depth]
    _write_csv(output_root / "final_depth_summary.csv", final_rows)
    return summary_rows


def plot_summary(output_root, summary_rows):
    if not summary_rows:
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is unavailable; CSV summaries were still saved.")
        return

    bonds = sorted({int(row["max_bond"]) for row in summary_rows})
    fidelity_metrics = (
        ("truncation_fidelity", "Digital truncation vs exact"),
        ("closed_loop_optical_fidelity", "POTMM vs digital truncated"),
        ("total_fidelity", "POTMM vs exact"),
    )
    figure, axes = plt.subplots(3, 1, figsize=(8.0, 10.0), sharex=True)
    for axis, (metric, title) in zip(axes, fidelity_metrics):
        for max_bond in bonds:
            selected = sorted(
                [row for row in summary_rows if row["max_bond"] == max_bond],
                key=lambda row: row["depth"],
            )
            depths = [row["depth"] for row in selected]
            means = [row[f"{metric}_mean"] for row in selected]
            deviations = [row[f"{metric}_std"] for row in selected]
            axis.errorbar(
                depths,
                means,
                yerr=deviations,
                marker="o",
                capsize=3,
                label=rf"$\chi_{{\max}}={max_bond}$",
            )
        axis.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
        axis.set_ylabel("fidelity")
        axis.set_title(title)
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel("brickwork depth")
    axes[0].legend(ncol=max(1, len(bonds)))
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(
            output_root / f"brickwork_fidelity_vs_depth.{suffix}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(figure)

    figure, axes = plt.subplots(2, 1, figsize=(8.0, 7.0), sharex=True)
    for axis, prefix, title in (
        (axes[0], "digital", "Digital MPS cumulative discarded weight"),
        (axes[1], "optical", "POTMM MPS cumulative discarded weight"),
    ):
        metric = f"{prefix}_cumulative_discarded_weight"
        for max_bond in bonds:
            selected = sorted(
                [row for row in summary_rows if row["max_bond"] == max_bond],
                key=lambda row: row["depth"],
            )
            axis.errorbar(
                [row["depth"] for row in selected],
                [row[f"{metric}_mean"] for row in selected],
                yerr=[row[f"{metric}_std"] for row in selected],
                marker="o",
                capsize=3,
                label=rf"$\chi_{{\max}}={max_bond}$",
            )
        axis.set_ylabel("discarded weight")
        axis.set_title(title)
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel("brickwork depth")
    axes[0].legend(ncol=max(1, len(bonds)))
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(
            output_root / f"brickwork_discarded_weight_vs_depth.{suffix}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(figure)


def write_run_config(
    output_root,
    potmm,
    *,
    signature,
    num_qubits,
    max_depth,
    samples,
    max_bonds,
    base_seed,
    digital_only,
    layout_diagnostics,
):
    payload = {
        "benchmark_version": 1,
        "configuration_signature": signature,
        "num_qubits": num_qubits,
        "max_depth": max_depth,
        "samples": samples,
        "max_bonds": list(max_bonds),
        "base_random_seed": base_seed,
        "circuit": "independent Ry rotations followed by alternating CNOT brickwork",
        "rotation_distribution": "uniform[-pi, pi)",
        "digital_only": digital_only,
        "raw_optical_fields_saved": False,
        "calibration": "target-independent all-one gain calibration",
        "ideal_reference_used_for_feedback": False,
        "discarded_weight_note": (
            "MPS is mixed-canonical around each updated bond before SVD"
        ),
        "potmm": potmm_configuration_payload(potmm),
        "layout_diagnostics": layout_diagnostics,
    }
    path = output_root / "run_config.json"
    partial = path.with_suffix(".json.inprogress")
    with partial.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(partial, path)


def benchmark_signature(potmm, num_qubits, digital_only):
    return _json_signature(
        {
            "benchmark_version": 1,
            "num_qubits": num_qubits,
            "circuit": "Ry-uniform-pi-plus-alternating-left-control-CNOT",
            "potmm": potmm_configuration_payload(potmm),
            "digital_only": bool(digital_only),
        }
    )


def run_sample_for_bond(
    *,
    output_root,
    signature,
    num_qubits,
    max_depth,
    max_bond,
    sample_index,
    sample_seed,
    angles,
    potmm,
    calibrations,
    digital_only,
    overwrite,
):
    last_depth = 0
    if not overwrite:
        for depth in range(1, max_depth + 1):
            path = _checkpoint_path(output_root, max_bond, sample_index, depth)
            if checkpoint_is_compatible(
                path,
                signature,
                num_qubits,
                max_bond,
                sample_index,
                sample_seed,
                depth,
            ):
                last_depth = depth
            else:
                break

    if last_depth:
        path = _checkpoint_path(
            output_root,
            max_bond,
            sample_index,
            last_depth,
        )
        (
            exact_state,
            digital_mps,
            optical_mps,
            digital_retained_product,
            optical_retained_product,
        ) = load_checkpoint(path, num_qubits)
        print(
            f"  chi={max_bond}, sample={sample_index:04d}: "
            f"resuming after depth {last_depth}"
        )
    else:
        exact_state = torch.zeros(
            2**num_qubits,
            device=DEVICE,
            dtype=REAL_DTYPE,
        )
        exact_state[0] = 1.0
        digital_mps = make_zero_mps(num_qubits)
        optical_mps = make_zero_mps(num_qubits)
        digital_retained_product = 1.0
        optical_retained_product = 1.0

    for depth in range(last_depth + 1, max_depth + 1):
        started = time.time()
        with torch.no_grad():
            result = run_one_depth(
                depth=depth,
                angles=angles,
                exact_state=exact_state,
                digital_mps=digital_mps,
                optical_mps=optical_mps,
                max_bond=max_bond,
                potmm=potmm,
                calibrations=calibrations,
                digital_only=digital_only,
                digital_retained_product=digital_retained_product,
                optical_retained_product=optical_retained_product,
            )

        exact_state = result["exact_state"]
        digital_mps = result["digital_mps"]
        optical_mps = result["optical_mps"]
        digital_retained_product = result["digital_retained_product"]
        optical_retained_product = result["optical_retained_product"]
        payload = checkpoint_payload(
            signature=signature,
            num_qubits=num_qubits,
            max_bond=max_bond,
            sample_index=sample_index,
            sample_seed=sample_seed,
            depth=depth,
            result=result,
        )
        save_checkpoint(
            _checkpoint_path(output_root, max_bond, sample_index, depth),
            payload,
            digital_mps,
            optical_mps,
        )
        metrics = result["metrics"]
        print(
            f"  chi={max_bond}, sample={sample_index:04d}, depth={depth}: "
            f"Ftrunc={metrics['truncation_fidelity']:.6f}, "
            f"Fopt={metrics['closed_loop_optical_fidelity']:.6f}, "
            f"Ftotal={metrics['total_fidelity']:.6f}, "
            f"Wdiscard={metrics['digital_cumulative_discarded_weight']:.3e}, "
            f"time={time.time() - started:.1f}s"
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_benchmark(
    *,
    num_qubits=DEFAULT_NUM_QUBITS,
    max_depth=DEFAULT_MAX_DEPTH,
    samples=DEFAULT_SAMPLES,
    max_bonds=DEFAULT_MAX_BONDS,
    base_seed=DEFAULT_RANDOM_SEED,
    output_root=DEFAULT_OUTPUT_ROOT,
    overwrite=False,
    regenerate_calibration=False,
    digital_only=False,
    summarize_only=False,
):
    max_bonds = tuple(sorted(set(int(value) for value in max_bonds)))
    if num_qubits < 4:
        raise ValueError("num_qubits must be at least four.")
    if max_depth < 1 or samples < 1:
        raise ValueError("max_depth and samples must both be positive.")
    unsupported = [value for value in max_bonds if value not in (1, 2, 4, 8)]
    if unsupported:
        raise ValueError(
            f"Unsupported bond caps {unsupported}; use a subset of 1,2,4,8."
        )
    if not max_bonds:
        raise ValueError("At least one bond cap is required.")
    maximum_schmidt_rank = 2 ** (num_qubits // 2)
    if all(value >= maximum_schmidt_rank for value in max_bonds):
        print(
            "Warning: every requested bond cap reaches the maximum Schmidt "
            "rank; truncation may not occur."
        )

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    # Summary reconstruction needs only deterministic geometry metadata; it
    # must not allocate the full diffraction grid again.
    potmm = build_processor(
        max_bonds,
        digital_only=(digital_only or summarize_only),
    )
    signature = benchmark_signature(potmm, num_qubits, digital_only)
    layout_diagnostics = validate_layouts(potmm, max_bonds)
    write_run_config(
        output_root,
        potmm,
        signature=signature,
        num_qubits=num_qubits,
        max_depth=max_depth,
        samples=samples,
        max_bonds=max_bonds,
        base_seed=base_seed,
        digital_only=digital_only,
        layout_diagnostics=layout_diagnostics,
    )

    print("Device:", DEVICE)
    print("Qubits:", num_qubits)
    print("Maximum depth:", max_depth)
    print("Bond caps:", max_bonds)
    print("Samples:", samples)
    print("Digital-only:", digital_only)
    print("Raw optical fields saved: False")
    print("Output:", output_root)

    if summarize_only:
        summary_rows = summarize(
            output_root,
            signature,
            num_qubits,
            max_depth,
            samples,
            max_bonds,
            base_seed,
        )
        plot_summary(output_root, summary_rows)
        print("Rebuilt summaries from compatible checkpoints.")
        return summary_rows

    calibrations = None
    if not digital_only:
        calibrations = CalibrationStore(
            potmm,
            output_root / CALIBRATION_FILENAME,
            regenerate=regenerate_calibration,
        )

    total_started = time.time()
    for sample_index in range(samples):
        sample_seed = base_seed + sample_index
        angles = load_or_create_angles(
            output_root,
            sample_index,
            sample_seed,
            max_depth,
            num_qubits,
            overwrite=overwrite,
        )
        print(f"Sample {sample_index + 1}/{samples}, seed={sample_seed}")
        for max_bond in max_bonds:
            run_sample_for_bond(
                output_root=output_root,
                signature=signature,
                num_qubits=num_qubits,
                max_depth=max_depth,
                max_bond=max_bond,
                sample_index=sample_index,
                sample_seed=sample_seed,
                angles=angles,
                potmm=potmm,
                calibrations=calibrations,
                digital_only=digital_only,
                overwrite=overwrite,
            )
            summary_rows = summarize(
                output_root,
                signature,
                num_qubits,
                max_depth,
                samples,
                max_bonds,
                base_seed,
            )
            plot_summary(output_root, summary_rows)

    summary_rows = summarize(
        output_root,
        signature,
        num_qubits,
        max_depth,
        samples,
        max_bonds,
        base_seed,
    )
    plot_summary(output_root, summary_rows)
    print(f"\nCompleted in {time.time() - total_started:.1f}s")
    print("Saved:", output_root / "depth_metrics.csv")
    print("Saved:", output_root / "depth_summary.csv")
    print("Saved:", output_root / "final_depth_summary.csv")
    print("Saved:", output_root / "brickwork_fidelity_vs_depth.png")
    print("Saved:", output_root / "brickwork_discarded_weight_vs_depth.png")

    print("\nFinal-depth summary")
    print("chi  samples  Ftrunc mean  Fopt mean  Ftotal mean  digital discarded")
    for row in summary_rows:
        if row["depth"] != max_depth:
            continue
        print(
            f"{int(row['max_bond']):>3d}  "
            f"{int(row['completed_samples']):>7d}  "
            f"{row['truncation_fidelity_mean']:.6f}  "
            f"{row['closed_loop_optical_fidelity_mean']:.6f}  "
            f"{row['total_fidelity_mean']:.6f}  "
            f"{row['digital_cumulative_discarded_weight_mean']:.3e}"
        )
    return summary_rows


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Run a real Ry+CNOT brickwork benchmark with exact, digitally "
            "truncated, and closed-loop POTMM MPS paths."
        )
    )
    parser.add_argument("--num-qubits", type=int, default=DEFAULT_NUM_QUBITS)
    parser.add_argument("--max-depth", type=int, default=DEFAULT_MAX_DEPTH)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument(
        "--bonds",
        type=int,
        nargs="+",
        default=list(DEFAULT_MAX_BONDS),
        help="MPS bond caps; supported values are 1, 2, 4, and 8.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace compatible circuits and checkpoints.",
    )
    parser.add_argument(
        "--regenerate-calibration",
        action="store_true",
        help="Ignore the stored all-one calibration and regenerate layouts lazily.",
    )
    parser.add_argument(
        "--digital-only",
        action="store_true",
        help="Replace POTMM local contractions by exact ones for a fast code check.",
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Rebuild CSV summaries and figures without running new depths.",
    )
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    run_benchmark(
        num_qubits=arguments.num_qubits,
        max_depth=arguments.max_depth,
        samples=arguments.samples,
        max_bonds=arguments.bonds,
        base_seed=arguments.seed,
        output_root=arguments.output_dir,
        overwrite=arguments.overwrite,
        regenerate_calibration=arguments.regenerate_calibration,
        digital_only=arguments.digital_only,
        summarize_only=arguments.summarize_only,
    )


if __name__ == "__main__":
    main()
