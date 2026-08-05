"""Dense real-MPS contraction benchmark for bond dimensions 1, 2, 4, and 8.

This script isolates the error of one POTMM single-site gate contraction.  It
does not evolve a circuit and does not perform SVD truncation.  For each bond
dimension ``chi`` it generates dense normalized real tensors

    A.shape = (chi, 2, chi),

applies the same Hadamard gate digitally and through POTMM, and compares the
two outputs.  All wavelength and linear-phase channels are active; no padding
with unused bond channels is used.

The optical field is read and immediately released.  No raw optical-field
pixels are saved.  Each completed sample is stored in a small compressed NPZ
file so an interrupted run can resume safely.

Reported metrics
----------------

``contraction_fidelity``
    Squared normalized overlap.  It is invariant to one global tensor scale
    and sign, which are MPS gauge freedoms for a single site tensor.

``relative_l2_error`` and ``mae``
    Computed after fitting one real global least-squares scalar between the
    POTMM and digital tensors.  This scalar is used only for error analysis;
    it is never fed back into POTMM or used to modify another sample.

``sign_agreement``
    Fraction of non-negligible digital elements with the correct sign after
    the same global scalar alignment.

The benchmark uses a target-independent all-one calibration for each optical
layout.  No ideal tensor is used in calibration or optical readout.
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

import Grover_POTMM_bond2_configurable as grover
from POTMM_configurable import build_configurable_potmm
from Readout_results_bond2 import getresults, readoutresults


BOND_DIMENSIONS = (1, 2, 4, 8)

# Nested wavelength layouts: every smaller layout is a subset of the
# eight-channel layout.  Values are in nanometres.
WAVELENGTH_LAYOUTS_NM = {
    1: (510.0,),
    2: (510.0, 552.0),
    4: (510.0, 522.0, 540.0, 552.0),
    8: (510.0, 516.0, 522.0, 528.0, 534.0, 540.0, 546.0, 552.0),
}

# Nested phase layouts.  q = pixel_size * spatial_frequency.  The phase
# blocks are separated far enough that phase/wavelength readout intervals do
# not overlap for the reference 15000-pixel field.
PHASE_LAYOUTS = {
    1: (0.20,),
    2: (0.20, 0.36),
    4: (0.12, 0.20, 0.28, 0.36),
    8: (0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.36, 0.40),
}

DETECTOR_MARGIN_PIXELS = 400
WAVELENGTH_BIN_WIDTH_NM = 6.0
READOUT_REDUCER = "max"

DEFAULT_SAMPLES_PER_BOND = 20
DEFAULT_RANDOM_SEED = 20260803
DEFAULT_OUTPUT_ROOT = Path("dense_mps_bond_scaling")
CALIBRATION_FILENAME = "dense_mps_all_one_calibration.pt"

EPS = 1e-12
SIGN_REFERENCE_THRESHOLD = 1e-6
LAYOUT_OVERLAP_TOLERANCE_PIXELS = 0.5


def build_hadamard():
    return torch.tensor(
        [[1.0, 1.0], [1.0, -1.0]],
        dtype=torch.float32,
    ) / math.sqrt(2.0)


def encode_signed_real_gate(gate):
    """Return the four-channel positive/negative encoding of a real gate."""

    gate = torch.as_tensor(
        gate,
        dtype=torch.float32,
        device=grover.DEVICE,
    )
    if tuple(gate.shape) != (2, 2):
        raise ValueError("gate must have shape (2, 2).")
    positive = torch.clamp(gate.T, min=0)
    negative = torch.clamp(-gate.T, min=0)
    top = torch.cat([positive, negative], dim=0)
    bottom = torch.cat([negative, positive], dim=0)
    return torch.cat([top, bottom], dim=1)


def make_dense_random_tensor(chi, random_seed):
    """Create one reproducible dense real tensor with unit Frobenius norm."""

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(random_seed))
    tensor = torch.randn(
        (chi, 2, chi),
        generator=generator,
        dtype=torch.float32,
    )
    norm = torch.linalg.vector_norm(tensor)
    if norm <= EPS:
        raise RuntimeError("Random tensor unexpectedly has zero norm.")
    return tensor / norm


def digital_single_site_contraction(tensor, gate):
    """Apply a real 2x2 gate to the physical MPS index."""

    output = torch.tensordot(
        gate,
        tensor,
        dims=([1], [1]),
    )
    return output.permute(1, 0, 2).contiguous()


def configured_wavelengths_nm():
    return tuple(
        sorted(
            {
                wavelength
                for layout in WAVELENGTH_LAYOUTS_NM.values()
                for wavelength in layout
            }
        )
    )


def build_processor():
    return build_configurable_potmm(
        configured_wavelengths_nm(),
        detector_margin_pixels=DETECTOR_MARGIN_PIXELS,
        wavelength_bin_width_nm=WAVELENGTH_BIN_WIDTH_NM,
        device=grover.DEVICE,
        clear_cache_between_wavelengths=True,
    )


def configuration_payload(potmm):
    return {
        "version": 1,
        "bond_dimensions": list(BOND_DIMENSIONS),
        "wavelength_layouts_nm": {
            str(key): list(value)
            for key, value in WAVELENGTH_LAYOUTS_NM.items()
        },
        "phase_layouts": {
            str(key): list(value)
            for key, value in PHASE_LAYOUTS.items()
        },
        "detector_margin_pixels": DETECTOR_MARGIN_PIXELS,
        "wavelength_bin_width_nm": WAVELENGTH_BIN_WIDTH_NM,
        "readout_reducer": READOUT_REDUCER,
        "z_m": potmm.z,
        "pixel_size_m": potmm.pixel_size,
        "grid_size": potmm.grid_size,
        "aperture_rate": potmm.aperture_rate,
        "grid_size_full": potmm.grid_size_full,
        "gate": "Hadamard",
    }


def configuration_signature(potmm):
    return json.dumps(
        configuration_payload(potmm),
        sort_keys=True,
        separators=(",", ":"),
    )


def _channel_intervals(potmm, chi):
    """Return horizontal readout intervals for all phase/wavelength pairs."""

    wavelengths_nm = WAVELENGTH_LAYOUTS_NM[chi]
    phase_factors = PHASE_LAYOUTS[chi]
    center = potmm.grid_size_full / 2.0
    intervals = []

    for phase_index, phase_factor in enumerate(phase_factors):
        for wavelength_index, wavelength_nm in enumerate(wavelengths_nm):
            wavelength_m = wavelength_nm * 1e-9
            column = (
                center
                + phase_factor
                * wavelength_m
                * potmm.z
                / potmm.pixel_size**2
            )
            width = (
                abs(phase_factor)
                * WAVELENGTH_BIN_WIDTH_NM
                * 1e-9
                * potmm.z
                / potmm.pixel_size**2
            )
            intervals.append(
                {
                    "phase_index": phase_index,
                    "wavelength_index": wavelength_index,
                    "phase_factor": phase_factor,
                    "wavelength_nm": wavelength_nm,
                    "center_column": column,
                    "left_column": column - width / 2.0,
                    "right_column": column + width / 2.0,
                    "width_pixels": width,
                }
            )
    return intervals


def validate_layout(potmm, chi):
    """Reject unsafe peak positions or overlapping cross-phase intervals."""

    wavelengths_nm = WAVELENGTH_LAYOUTS_NM[chi]
    phase_factors = PHASE_LAYOUTS[chi]
    if len(wavelengths_nm) != chi or len(phase_factors) != chi:
        raise RuntimeError(
            f"chi={chi} must have exactly {chi} wavelengths and phases."
        )

    safe_limit = potmm.maximum_safe_phase_factor(wavelengths_nm)
    if any(abs(value) > safe_limit for value in phase_factors):
        raise RuntimeError(
            f"chi={chi} phase layout {phase_factors} exceeds safe limit "
            f"{safe_limit:.6f}."
        )

    intervals = _channel_intervals(potmm, chi)
    lower_limit = DETECTOR_MARGIN_PIXELS
    upper_limit = potmm.grid_size_full - DETECTOR_MARGIN_PIXELS
    for interval in intervals:
        if (
            interval["left_column"] < lower_limit
            or interval["right_column"] > upper_limit
        ):
            raise RuntimeError(
                f"chi={chi} readout interval lies outside the detector "
                f"margin: {interval}."
            )

    ordered = sorted(intervals, key=lambda item: item["left_column"])
    minimum_gap = math.inf
    for first, second in zip(ordered[:-1], ordered[1:]):
        gap = second["left_column"] - first["right_column"]
        minimum_gap = min(minimum_gap, gap)
        if gap < -LAYOUT_OVERLAP_TOLERANCE_PIXELS:
            raise RuntimeError(
                f"chi={chi} has overlapping phase/wavelength ROIs: "
                f"{first} and {second}; overlap={-gap:.3f} pixels."
            )

    if not math.isfinite(minimum_gap):
        minimum_gap = None
    return {
        "chi": chi,
        "safe_phase_limit": safe_limit,
        "minimum_interval_gap_pixels": minimum_gap,
        "leftmost_column": min(item["left_column"] for item in intervals),
        "rightmost_column": max(item["right_column"] for item in intervals),
        "channel_count": len(intervals),
    }


def run_raw_potmm(potmm, encoded_tensor, encoded_gate, chi):
    """Run POTMM and return its unreduced signed-channel readout."""

    field, metadata = potmm(
        encoded_tensor,
        encoded_gate,
        active_wavelengths_nm=WAVELENGTH_LAYOUTS_NM[chi],
        linear_phase_factors=PHASE_LAYOUTS[chi],
        return_metadata=True,
    )
    raw = readoutresults(
        field,
        metadata,
        reducer=READOUT_REDUCER,
    )
    del field
    return raw


def generate_calibration(potmm, calibration_path, signature):
    """Generate one target-independent all-one calibration per chi."""

    print("Generating dense-MPS all-one calibrations...")
    identity = torch.eye(
        4,
        dtype=torch.float32,
        device=grover.DEVICE,
    )
    tensors = {}
    with torch.no_grad():
        for chi in BOND_DIMENSIONS:
            all_one = torch.ones(
                (chi, chi, 4),
                dtype=torch.float32,
                device=grover.DEVICE,
            )
            raw = run_raw_potmm(
                potmm,
                all_one,
                identity,
                chi,
            ).cpu()
            if tuple(raw.shape) != (chi, 4, chi):
                raise RuntimeError(
                    f"Unexpected calibration shape for chi={chi}: "
                    f"{tuple(raw.shape)}."
                )
            if not torch.all(torch.isfinite(raw)):
                raise RuntimeError(
                    f"Calibration contains non-finite values for chi={chi}."
                )
            if raw.abs().amax() <= EPS:
                raise RuntimeError(
                    f"Calibration is identically zero for chi={chi}."
                )
            tensors[chi] = raw
            print(
                f"  chi={chi}: shape={tuple(raw.shape)}, "
                f"range={float(raw.min()):.3e}--{float(raw.max()):.3e}"
            )

    payload = {
        "configuration_signature": signature,
        "calibration": tensors,
    }
    partial_path = calibration_path.with_suffix(".inprogress.pt")
    torch.save(payload, partial_path)
    os.replace(partial_path, calibration_path)
    print("Saved calibration:", calibration_path)
    return tensors


def load_or_generate_calibration(
    potmm,
    calibration_path,
    signature,
    regenerate=False,
):
    if calibration_path.is_file() and not regenerate:
        payload = torch.load(calibration_path, map_location="cpu")
        calibration = payload.get("calibration") if isinstance(payload, dict) else None
        compatible = (
            isinstance(payload, dict)
            and payload.get("configuration_signature") == signature
            and isinstance(calibration, dict)
            and all(
                chi in calibration
                and tuple(calibration[chi].shape) == (chi, 4, chi)
                and torch.all(torch.isfinite(calibration[chi]))
                and calibration[chi].abs().amax() > EPS
                for chi in BOND_DIMENSIONS
            )
        )
        if compatible:
            print("Loaded calibration:", calibration_path)
            return calibration
        print("Stored calibration is incompatible; regenerating it.")

    return generate_calibration(
        potmm,
        calibration_path,
        signature,
    )


def optical_single_site_contraction(
    potmm,
    tensor,
    encoded_gate,
    calibration,
    chi,
):
    """Sign-encode one dense MPS tensor and apply the POTMM gate."""

    if tuple(tensor.shape) != (chi, 2, chi):
        raise ValueError(
            f"Expected tensor shape {(chi, 2, chi)}, got "
            f"{tuple(tensor.shape)}."
        )
    tensor = tensor.to(device=grover.DEVICE, dtype=torch.float32)
    physical_last = tensor.transpose(1, 2)
    positive = torch.clamp(physical_last, min=0)
    negative = torch.clamp(-physical_last, min=0)
    signed_tensor = torch.cat([positive, negative], dim=2)
    scale = signed_tensor.abs().amax()
    if scale <= EPS:
        raise RuntimeError("The encoded random tensor is zero.")

    signed_normalized = signed_tensor / scale
    raw = run_raw_potmm(
        potmm,
        signed_normalized,
        encoded_gate,
        chi,
    )
    raw = raw * float(scale.detach().cpu())
    decoded = getresults(
        [raw],
        [calibration[chi]],
        ref=None,
        normalize=False,
    )[0]
    if tuple(decoded.shape) != (chi, 2, chi):
        raise RuntimeError(
            f"Unexpected decoded shape for chi={chi}: "
            f"{tuple(decoded.shape)}."
        )
    return decoded.cpu()


def compare_tensors(optical, reference):
    """Return scale-invariant and one-scalar-aligned contraction metrics."""

    optical = torch.as_tensor(optical, dtype=torch.float64).reshape(-1)
    reference = torch.as_tensor(reference, dtype=torch.float64).reshape(-1)
    optical_norm = torch.linalg.vector_norm(optical)
    reference_norm = torch.linalg.vector_norm(reference)
    if optical_norm <= EPS or reference_norm <= EPS:
        raise RuntimeError("Cannot compare a zero output tensor.")

    overlap = torch.dot(optical, reference)
    fidelity = overlap.square() / (
        optical_norm.square() * reference_norm.square()
    )
    fidelity = float(torch.clamp(fidelity, 0.0, 1.0))

    denominator = torch.dot(optical, optical)
    alignment_scale = torch.dot(optical, reference) / denominator
    aligned = alignment_scale * optical
    difference = aligned - reference
    relative_l2 = torch.linalg.vector_norm(difference) / reference_norm
    mae = difference.abs().mean()
    maximum_absolute_error = difference.abs().amax()

    threshold = SIGN_REFERENCE_THRESHOLD * reference.abs().amax()
    valid_sign = reference.abs() > max(float(threshold), EPS)
    if valid_sign.any():
        sign_agreement = (
            torch.sign(aligned[valid_sign])
            == torch.sign(reference[valid_sign])
        ).to(torch.float64).mean()
    else:
        sign_agreement = torch.tensor(float("nan"), dtype=torch.float64)

    return {
        "contraction_fidelity": fidelity,
        "alignment_scale": float(alignment_scale),
        "relative_l2_error": float(relative_l2),
        "mae": float(mae),
        "maximum_absolute_error": float(maximum_absolute_error),
        "sign_agreement": float(sign_agreement),
        "optical_norm_before_alignment": float(optical_norm),
        "reference_norm": float(reference_norm),
        "optical_aligned": aligned.reshape_as(
            torch.as_tensor(reference).reshape(-1)
        ),
    }


def _sample_path(output_root, chi, sample_index):
    return output_root / f"chi_{chi:02d}" / f"sample_{sample_index:04d}.npz"


def sample_is_compatible(
    path,
    chi,
    sample_index,
    random_seed,
    signature,
):
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            return (
                int(data["complete"]) == 1
                and int(data["bond_dimension"]) == chi
                and int(data["sample_index"]) == sample_index
                and int(data["random_seed"]) == random_seed
                and str(data["configuration_signature"]) == signature
                and data["input_tensor"].shape == (chi, 2, chi)
                and data["optical_output"].shape == (chi, 2, chi)
                and data["digital_output"].shape == (chi, 2, chi)
            )
    except (OSError, KeyError, ValueError):
        return False


def save_sample(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = path.with_suffix(".inprogress.npz")
    with partial_path.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    os.replace(partial_path, path)


def run_one_sample(
    *,
    potmm,
    calibration,
    gate,
    encoded_gate,
    chi,
    sample_index,
    random_seed,
    signature,
):
    tensor = make_dense_random_tensor(chi, random_seed)
    digital_output = digital_single_site_contraction(tensor, gate)

    with torch.no_grad():
        optical_output = optical_single_site_contraction(
            potmm,
            tensor,
            encoded_gate,
            calibration,
            chi,
        )

    metrics = compare_tensors(optical_output, digital_output)
    aligned_output = (
        metrics.pop("optical_aligned")
        .reshape(chi, 2, chi)
        .to(torch.float32)
    )
    return {
        "complete": np.asarray(1, dtype=np.int8),
        "configuration_signature": np.asarray(signature),
        "bond_dimension": np.asarray(chi, dtype=np.int16),
        "sample_index": np.asarray(sample_index, dtype=np.int32),
        "random_seed": np.asarray(random_seed, dtype=np.int64),
        "input_tensor": tensor.numpy().astype(np.float32),
        "digital_output": digital_output.numpy().astype(np.float32),
        "optical_output": optical_output.numpy().astype(np.float32),
        "optical_output_aligned": aligned_output.numpy().astype(np.float32),
        **{
            key: np.asarray(value, dtype=np.float64)
            for key, value in metrics.items()
        },
    }


def _write_csv(path, rows):
    if not rows:
        return
    partial_path = path.with_suffix(path.suffix + ".inprogress")
    with partial_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    os.replace(partial_path, path)


def summarize(output_root, samples_per_bond, base_seed, signature):
    sample_rows = []
    summary_rows = []
    metric_names = (
        "contraction_fidelity",
        "relative_l2_error",
        "mae",
        "maximum_absolute_error",
        "sign_agreement",
        "alignment_scale",
        "optical_norm_before_alignment",
        "reference_norm",
    )

    for chi in BOND_DIMENSIONS:
        chi_rows = []
        for sample_index in range(samples_per_bond):
            random_seed = base_seed + sample_index
            path = _sample_path(output_root, chi, sample_index)
            if not sample_is_compatible(
                path,
                chi,
                sample_index,
                random_seed,
                signature,
            ):
                continue
            with np.load(path, allow_pickle=False) as data:
                row = {
                    "bond_dimension": chi,
                    "sample_index": sample_index,
                    "random_seed": random_seed,
                }
                for name in metric_names:
                    row[name] = float(data[name])
            sample_rows.append(row)
            chi_rows.append(row)

        if not chi_rows:
            continue
        summary = {
            "bond_dimension": chi,
            "completed_samples": len(chi_rows),
            "expected_samples": samples_per_bond,
        }
        for name in metric_names:
            values = np.asarray(
                [row[name] for row in chi_rows], dtype=np.float64
            )
            summary[f"{name}_mean"] = float(values.mean())
            summary[f"{name}_std"] = float(values.std(ddof=0))
            summary[f"{name}_min"] = float(values.min())
            summary[f"{name}_max"] = float(values.max())
        summary_rows.append(summary)

    _write_csv(output_root / "sample_metrics.csv", sample_rows)
    _write_csv(output_root / "bond_dimension_summary.csv", summary_rows)
    return summary_rows


def write_run_config(
    output_root,
    potmm,
    samples_per_bond,
    base_seed,
    layout_diagnostics,
):
    config = configuration_payload(potmm)
    config.update(
        {
            "samples_per_bond": samples_per_bond,
            "base_random_seed": base_seed,
            "raw_optical_fields_saved": False,
            "layout_diagnostics": layout_diagnostics,
            "metric_note": (
                "relative_l2_error and mae use one post-hoc global "
                "least-squares scalar; this scalar is not fed into POTMM"
            ),
        }
    )
    path = output_root / "run_config.json"
    partial_path = path.with_suffix(".json.inprogress")
    with partial_path.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    os.replace(partial_path, path)


def run_bond_scaling(
    *,
    samples_per_bond=DEFAULT_SAMPLES_PER_BOND,
    base_seed=DEFAULT_RANDOM_SEED,
    output_root=DEFAULT_OUTPUT_ROOT,
    overwrite=False,
    regenerate_calibration=False,
):
    if samples_per_bond < 1:
        raise ValueError("samples_per_bond must be at least one.")

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    potmm = build_processor()
    signature = configuration_signature(potmm)

    layout_diagnostics = []
    print("Device:", grover.DEVICE)
    print("POTMM grid:", potmm.grid_size, "x", potmm.aperture_rate)
    print("Full field:", potmm.grid_size_full, "x", potmm.grid_size_full)
    for chi in BOND_DIMENSIONS:
        diagnostics = validate_layout(potmm, chi)
        layout_diagnostics.append(diagnostics)
        minimum_gap = diagnostics["minimum_interval_gap_pixels"]
        minimum_gap_text = (
            "n/a" if minimum_gap is None else f"{minimum_gap:.2f}px"
        )
        print(
            f"chi={chi}: wavelengths={WAVELENGTH_LAYOUTS_NM[chi]}, "
            f"phases={PHASE_LAYOUTS[chi]}, "
            f"safe q<={diagnostics['safe_phase_limit']:.4f}, "
            f"range={diagnostics['leftmost_column']:.1f}--"
            f"{diagnostics['rightmost_column']:.1f}px, "
            f"min ROI gap={minimum_gap_text}"
        )

    write_run_config(
        output_root,
        potmm,
        samples_per_bond,
        base_seed,
        layout_diagnostics,
    )
    calibration_path = output_root / CALIBRATION_FILENAME
    calibration = load_or_generate_calibration(
        potmm,
        calibration_path,
        signature,
        regenerate=regenerate_calibration,
    )
    gate = build_hadamard()
    encoded_gate = encode_signed_real_gate(gate)

    total_samples = len(BOND_DIMENSIONS) * samples_per_bond
    position = 0
    started = time.time()
    for chi in BOND_DIMENSIONS:
        for sample_index in range(samples_per_bond):
            position += 1
            random_seed = base_seed + sample_index
            path = _sample_path(output_root, chi, sample_index)
            if (
                not overwrite
                and sample_is_compatible(
                    path,
                    chi,
                    sample_index,
                    random_seed,
                    signature,
                )
            ):
                print(
                    f"[{position}/{total_samples}] chi={chi}, "
                    f"sample={sample_index:04d}: complete, skipping"
                )
                continue

            print(
                f"[{position}/{total_samples}] chi={chi}, "
                f"sample={sample_index:04d}: running"
            )
            payload = run_one_sample(
                potmm=potmm,
                calibration=calibration,
                gate=gate,
                encoded_gate=encoded_gate,
                chi=chi,
                sample_index=sample_index,
                random_seed=random_seed,
                signature=signature,
            )
            save_sample(path, payload)
            print(
                "    fidelity="
                f"{float(payload['contraction_fidelity']):.6f}, "
                "rel.L2="
                f"{float(payload['relative_l2_error']):.6f}, "
                "sign="
                f"{float(payload['sign_agreement']):.4f}"
            )
            summarize(
                output_root,
                samples_per_bond,
                base_seed,
                signature,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary_rows = summarize(
        output_root,
        samples_per_bond,
        base_seed,
        signature,
    )
    elapsed = time.time() - started
    print(f"\nCompleted in {elapsed:.2f} s")
    print("Raw optical fields saved: False")
    print("Saved:", output_root / "sample_metrics.csv")
    print("Saved:", output_root / "bond_dimension_summary.csv")
    print("\nBond-dimension summary")
    print("chi  samples  fidelity mean +/- std  relative L2 mean +/- std")
    for row in summary_rows:
        print(
            f"{row['bond_dimension']:>3d}  "
            f"{row['completed_samples']:>7d}  "
            f"{row['contraction_fidelity_mean']:.6f} +/- "
            f"{row['contraction_fidelity_std']:.6f}  "
            f"{row['relative_l2_error_mean']:.6f} +/- "
            f"{row['relative_l2_error_std']:.6f}"
        )
    return summary_rows


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark dense real-MPS POTMM contractions at chi=1,2,4,8."
        )
    )
    parser.add_argument(
        "--samples-per-bond",
        type=int,
        default=DEFAULT_SAMPLES_PER_BOND,
        help="Number of dense random tensors per bond dimension (default: 20).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help="Base random seed.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output directory.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute compatible completed sample files.",
    )
    parser.add_argument(
        "--regenerate-calibration",
        action="store_true",
        help="Force regeneration of the dedicated all-one calibrations.",
    )
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    run_bond_scaling(
        samples_per_bond=arguments.samples_per_bond,
        base_seed=arguments.seed,
        output_root=arguments.output_dir,
        overwrite=arguments.overwrite,
        regenerate_calibration=arguments.regenerate_calibration,
    )


if __name__ == "__main__":
    main()
