"""Scan all 128 Grover targets and save the complete bond-2 trajectory.

This script uses the configuration and core MPS functions from
``Grover_POTMM_bond2_configurable.py``.  For every target and iteration it
saves

* MPS tensors after the oracle, both optical Hadamard layers, the phase-zero
  gate, and normalization;
* every site's POTMM input tensor, sign-encoded tensor, raw readout, and
  decoded tensor;
* the normalized full state, all 128 probabilities, target probability,
  leading result, and digital bond-2 reference fidelity;
* cropped raw field pixels rather than the full 12000 x 12000 field.  The
  default stores the exact per-channel ROIs used by ``readoutresults``;
  ``--field-mode bounding`` instead stores one enclosing rectangular crop,
  including the spaces between channels.

Storage format
--------------
One compressed HDF5 file is written per target.  Field ROI samples are stored
as float16 by default; MPS tensors and states retain complex64.  A target is
first written to ``target_NNN.inprogress.h5`` and atomically renamed only after
completion, so an interrupted scan can resume at the next completed target.

Important storage warning
-------------------------
With 128 targets, 8 Grover iterations, 2 optical H layers, and 7 sites, the
full scan performs 14,336 POTMM calls.  Even ROI-only float16 fields can occupy
tens of gigabytes.  Run a small target range first and inspect the printed
whole-scan size estimate.
"""

import argparse
import csv
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

try:
    import h5py
except ImportError as error:
    raise ImportError(
        "This capture script requires h5py. Install it with: pip install h5py"
    ) from error

import Grover_POTMM_bond2_configurable as grover
from POTMM_configurable import build_configurable_potmm
from Readout_results_bond2 import getresults, readoutresults


# The imported Grover module requests expandable allocator segments.  That
# option is unsupported on Windows and is not required for this script.
if (
    os.name == "nt"
    and os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    == "expandable_segments:True"
):
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)


OUTPUT_ROOT = Path("grover_all_targets_q0351")
SAVE_FIELD_ROIS = True
FIELD_STORAGE_DTYPE = np.float32
FIELD_ROI_STRIDE = 1
FIELD_STORAGE_MODE = "bounding"
HDF5_COMPRESSION = "gzip"
HDF5_COMPRESSION_LEVEL = 4

# Keep this equal to the algorithmic optimum used by the uploaded script.
STATE_DIMENSION = 2**grover.NUM_QUBITS
THETA = math.asin(1 / math.sqrt(STATE_DIMENSION))
IDEAL_GROVER_ITERATIONS = int(round(math.pi / (4 * THETA) - 0.5))

GROVER_ITERATIONS = 12


def _to_numpy(tensor):
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return np.asarray(tensor)


def _write_dataset(
    group,
    name,
    value,
    *,
    compression=None,
    compression_opts=None,
):
    if name in group:
        del group[name]
    array = _to_numpy(value)
    kwargs = {}
    if compression is not None and array.ndim > 0 and array.size > 32:
        kwargs["compression"] = compression
        kwargs["compression_opts"] = compression_opts
        kwargs["shuffle"] = True
    return group.create_dataset(name, data=array, **kwargs)


def _save_mps(parent, name, mps):
    if name in parent:
        del parent[name]
    group = parent.create_group(name)
    group.attrs["site_count"] = len(mps)
    for site, tensor in enumerate(mps):
        _write_dataset(group, f"site_{site}", tensor)
    return group


def _normalized_full_state(mps):
    state = grover.mps_to_full_vector(mps)
    norm = torch.linalg.vector_norm(state)
    if norm <= grover.INPUT_SCALE_EPS:
        raise RuntimeError("The MPS state became zero.")
    return state / norm


def _state_fidelity(first, second):
    first = first.reshape(-1)
    second = second.reshape(-1).to(first.device)

    # torch.vdot requires identical dtypes.  The optical path is normally
    # real float32, whereas the digital reference uses complex64.  Promote
    # both without changing their values or applying any result correction.
    common_dtype = torch.promote_types(first.dtype, second.dtype)
    first = first.to(common_dtype)
    second = second.to(common_dtype)

    first = first / torch.linalg.vector_norm(first)
    second = second / torch.linalg.vector_norm(second)
    value = torch.vdot(first, second).abs().square().real
    return float(torch.clamp(value, min=0.0, max=1.0).detach().cpu())


def _digital_hadamard_layer(mps):
    hadamard = torch.tensor(
        [[1.0, 1.0], [1.0, -1.0]],
        dtype=grover.DTYPE,
        device=grover.DEVICE,
    ) / math.sqrt(2)
    return [
        torch.tensordot(
            hadamard,
            tensor,
            dims=([1], [1]),
        ).permute(1, 0, 2).contiguous()
        for tensor in mps
    ]


def _vertical_output_bounds(metadata, field_height, detector_slots=5):
    """Reproduce the crop in Readout_results_bond2.py."""

    grid_size = int(metadata["grid_size"])
    separation = int(grid_size / detector_slots)
    center = field_height / 2
    start = int(
        center
        - detector_slots * separation / 2
        - separation / 6
    )
    end = int(
        center
        + (detector_slots - 1) * separation / 2
        - separation / 2 * 1.2
    )
    start = max(0, start)
    end = min(field_height, end)
    if end <= start:
        raise RuntimeError("The vertical field ROI is empty.")
    return start, end


def _default_wavelength_width(metadata):
    explicit = metadata.get("wavelength_bin_width")
    if explicit is not None:
        explicit = float(explicit)
        if explicit <= 0:
            raise ValueError("wavelength_bin_width must be positive.")
        return explicit

    configured = np.sort(
        np.unique(
            np.asarray(
                metadata["configured_wavelengths"],
                dtype=np.float64,
            )
        )
    )
    if configured.size < 2:
        # A single active wavelength can still use the configured bin width
        # from the Grover simulation parameters.
        return grover.WAVELENGTH_BIN_WIDTH_NM * 1e-9
    return float(np.min(np.diff(configured)))


def _wavelength_pixel_bounds(centers, default_width_pixels):
    """Match the non-overlapping wavelength intervals of the reader."""

    centers = np.asarray(centers, dtype=np.float64)
    order = np.argsort(centers)
    sorted_centers = centers[order]
    sorted_bounds = []

    for position, center in enumerate(sorted_centers):
        left = center - default_width_pixels / 2
        right = center + default_width_pixels / 2
        if position > 0:
            left = max(
                left,
                (sorted_centers[position - 1] + center) / 2,
            )
        if position < len(sorted_centers) - 1:
            right = min(
                right,
                (center + sorted_centers[position + 1]) / 2,
            )
        sorted_bounds.append((left, right))

    bounds = [None] * len(sorted_bounds)
    for sorted_position, original_position in enumerate(order):
        bounds[original_position] = sorted_bounds[sorted_position]
    return bounds


def _field_roi_geometry(field, metadata):
    """Return exact readout ROI indices for every phase/wavelength/output."""

    wavelengths = np.asarray(metadata["wavelengths"], dtype=np.float64)
    phase_factors = np.asarray(
        metadata["linear_phase_factors"],
        dtype=np.float64,
    )
    output_channels = int(metadata["output_channels"])
    z = float(metadata["z"])
    pixel_size = float(metadata["pixel_size"])

    row_start, row_end = _vertical_output_bounds(
        metadata,
        field.shape[0],
    )
    vertical_edges = np.linspace(
        row_start,
        row_end,
        output_channels + 1,
    ).round().astype(int)
    center_column = field.shape[1] / 2
    wavelength_width = _default_wavelength_width(metadata)
    geometry = []

    for phase_index, phase_factor in enumerate(phase_factors):
        centers = (
            center_column
            + wavelengths * z * phase_factor / pixel_size**2
        )
        default_width_pixels = abs(
            wavelength_width * z * phase_factor / pixel_size**2
        )
        bounds = _wavelength_pixel_bounds(
            centers,
            default_width_pixels,
        )

        for wavelength_index, (left, right) in enumerate(bounds):
            col_start = max(0, int(round(left)))
            col_end = min(field.shape[1], int(round(right)))
            if col_end <= col_start:
                raise RuntimeError("A field wavelength ROI is empty.")

            for output_index in range(output_channels):
                geometry.append(
                    {
                        "phase": phase_index,
                        "wavelength": wavelength_index,
                        "output": output_index,
                        "row_start": int(vertical_edges[output_index]),
                        "row_end": int(vertical_edges[output_index + 1]),
                        "col_start": col_start,
                        "col_end": col_end,
                    }
                )
    return geometry


def _save_field_rois(parent, field, metadata):
    """Save only the unaggregated amplitude pixels used by the reader."""

    if not SAVE_FIELD_ROIS:
        parent.attrs["field_rois_saved"] = False
        return

    group = parent.create_group("field_rois")
    group.attrs["field_rois_saved"] = True
    group.attrs["source_field_shape"] = field.shape
    group.attrs["storage_dtype"] = np.dtype(FIELD_STORAGE_DTYPE).name
    group.attrs["stride"] = FIELD_ROI_STRIDE
    group.attrs["storage_mode"] = FIELD_STORAGE_MODE
    group.attrs["representation"] = (
        "normalized real amplitude returned by POTMM; no ROI reduction"
    )

    geometry = _field_roi_geometry(field, metadata)
    index_table = []
    if FIELD_STORAGE_MODE == "channels":
        for item in geometry:
            name = (
                f"phase_{item['phase']}_"
                f"wavelength_{item['wavelength']}_"
                f"output_{item['output']}"
            )
            patch = field[
                item["row_start"]:item["row_end"]:FIELD_ROI_STRIDE,
                item["col_start"]:item["col_end"]:FIELD_ROI_STRIDE,
            ].astype(FIELD_STORAGE_DTYPE, copy=False)
            dataset = _write_dataset(
                group,
                name,
                patch,
                compression=HDF5_COMPRESSION,
                compression_opts=HDF5_COMPRESSION_LEVEL,
            )
            for key, value in item.items():
                dataset.attrs[key] = value
    elif FIELD_STORAGE_MODE == "bounding":
        crop_row_start = min(item["row_start"] for item in geometry)
        crop_row_end = max(item["row_end"] for item in geometry)
        crop_col_start = min(item["col_start"] for item in geometry)
        crop_col_end = max(item["col_end"] for item in geometry)
        crop = field[
            crop_row_start:crop_row_end:FIELD_ROI_STRIDE,
            crop_col_start:crop_col_end:FIELD_ROI_STRIDE,
        ].astype(FIELD_STORAGE_DTYPE, copy=False)
        dataset = _write_dataset(
            group,
            "bounding_crop",
            crop,
            compression=HDF5_COMPRESSION,
            compression_opts=HDF5_COMPRESSION_LEVEL,
        )
        dataset.attrs["row_start"] = crop_row_start
        dataset.attrs["row_end"] = crop_row_end
        dataset.attrs["col_start"] = crop_col_start
        dataset.attrs["col_end"] = crop_col_end
        dataset.attrs["coordinates"] = (
            "all crop bounds refer to the original POTMM field"
        )
    else:
        raise ValueError(
            "FIELD_STORAGE_MODE must be 'channels' or 'bounding'."
        )

    for item in geometry:
        index_table.append(
            [
                item["phase"],
                item["wavelength"],
                item["output"],
                item["row_start"],
                item["row_end"],
                item["col_start"],
                item["col_end"],
            ]
        )

    index_dataset = _write_dataset(
        group,
        "roi_index",
        np.asarray(index_table, dtype=np.int32),
    )
    index_dataset.attrs["columns"] = (
        "phase,wavelength,output,row_start,row_end,col_start,col_end"
    )


def _save_optical_metadata(group, metadata):
    group.attrs["wavelengths_m"] = np.asarray(
        metadata["wavelengths"],
        dtype=np.float64,
    )
    group.attrs["linear_phase_factors"] = np.asarray(
        metadata["linear_phase_factors"],
        dtype=np.float64,
    )
    group.attrs["z_m"] = float(metadata["z"])
    group.attrs["pixel_size_m"] = float(metadata["pixel_size"])
    group.attrs["grid_size"] = int(metadata["grid_size"])
    group.attrs["grid_size_full"] = int(
        metadata.get("grid_size_full", 12000)
    )
    group.attrs["output_channels"] = int(metadata["output_channels"])
    group.attrs["readout_reducer"] = grover.READOUT_REDUCER


def _run_optical_with_capture(
    potmm,
    tensor,
    matrix,
    capture_group,
):
    left_bond, input_rows, _ = tensor.shape
    wavelengths_nm, phase_factors = grover.optical_layout(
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
    _save_optical_metadata(capture_group, metadata)
    _save_field_rois(capture_group, field, metadata)
    raw_readout = readoutresults(
        field,
        metadata,
        reducer=grover.READOUT_REDUCER,
    )
    del field
    return raw_readout


def _optical_hadamard_layer_capture(
    mps,
    encoded_hadamard,
    potmm,
    calibration,
    layer_group,
):
    """Apply one optical H layer and persist all site-level data."""

    raw_results = []
    site_groups = []

    with torch.no_grad():
        for site, tensor in enumerate(mps):
            site_group = layer_group.create_group(f"site_{site}")
            site_groups.append(site_group)
            site_group.attrs["site"] = site
            site_group.attrs["left_bond"] = tensor.shape[0]
            site_group.attrs["right_bond"] = tensor.shape[2]
            _write_dataset(site_group, "input_tensor", tensor)

            physical_last = tensor.real.transpose(1, 2)
            positive = torch.clamp(physical_last, min=0)
            negative = torch.clamp(-physical_last, min=0)
            signed_tensor = torch.cat([positive, negative], dim=2)
            scale = signed_tensor.abs().amax()
            site_group.attrs["input_scale"] = float(scale.detach().cpu())

            if scale <= grover.INPUT_SCALE_EPS:
                site_group.attrs["zero_input"] = True
                _write_dataset(
                    site_group,
                    "encoded_tensor_normalized",
                    torch.zeros_like(signed_tensor),
                )
                raw = torch.zeros(
                    (tensor.shape[0], 4, tensor.shape[2]),
                    dtype=torch.float32,
                )
                _write_dataset(site_group, "raw_readout_unscaled", raw)
                _write_dataset(site_group, "raw_readout_scaled", raw)
                raw_results.append(raw)
                continue

            site_group.attrs["zero_input"] = False
            signed_normalized = signed_tensor / scale
            _write_dataset(
                site_group,
                "encoded_tensor_normalized",
                signed_normalized,
            )
            raw_unscaled = _run_optical_with_capture(
                potmm,
                signed_normalized,
                encoded_hadamard,
                site_group,
            )
            raw_scaled = raw_unscaled * scale.detach().cpu().to(
                raw_unscaled.dtype
            )
            _write_dataset(
                site_group,
                "raw_readout_unscaled",
                raw_unscaled,
            )
            _write_dataset(
                site_group,
                "raw_readout_scaled",
                raw_scaled,
            )
            raw_results.append(raw_scaled)

            del (
                physical_last,
                positive,
                negative,
                signed_tensor,
                signed_normalized,
                scale,
                raw_unscaled,
                raw_scaled,
            )

    decoded = getresults(
        raw_results,
        calibration,
        ref=None,
    )
    for site_group, tensor in zip(site_groups, decoded):
        _write_dataset(site_group, "decoded_tensor", tensor)
    output = [tensor.to(grover.DEVICE) for tensor in decoded]
    _save_mps(layer_group, "output_mps", output)
    return output


def _create_target_file(path, target):
    handle = h5py.File(path, "w")
    handle.attrs["complete"] = False
    handle.attrs["target"] = target
    handle.attrs["target_bits"] = "".join(
        str(bit)
        for bit in grover.index_to_bitlist(target, grover.NUM_QUBITS)
    )
    handle.attrs["num_qubits"] = grover.NUM_QUBITS
    handle.attrs["max_bond"] = grover.MAX_BOND
    handle.attrs["grover_iterations"] = GROVER_ITERATIONS
    handle.attrs["active_wavelengths_nm"] = json.dumps(
        grover.ACTIVE_WAVELENGTHS_NM_BY_LEFT_BOND
    )
    handle.attrs["linear_phase_factors"] = json.dumps(
        grover.LINEAR_PHASE_FACTORS_BY_RIGHT_BOND
    )
    handle.attrs["wavelength_bin_width_nm"] = (
        grover.WAVELENGTH_BIN_WIDTH_NM
    )
    handle.attrs["readout_reducer"] = grover.READOUT_REDUCER
    handle.attrs["field_rois_saved"] = SAVE_FIELD_ROIS
    handle.attrs["field_storage_dtype"] = np.dtype(
        FIELD_STORAGE_DTYPE
    ).name
    handle.attrs["field_roi_stride"] = FIELD_ROI_STRIDE
    handle.attrs["field_storage_mode"] = FIELD_STORAGE_MODE
    return handle


def _run_one_target(
    target,
    output_path,
    potmm,
    calibration,
    encoded_hadamard,
):
    started = time.time()
    oracle = grover.build_oracle(grover.NUM_QUBITS, target)
    phase_zero = grover.build_phase_zero(grover.NUM_QUBITS)
    optical_mps = grover.make_equal_superposition_mps(grover.NUM_QUBITS)
    digital_mps = grover.make_equal_superposition_mps(grover.NUM_QUBITS)
    target_probabilities = []
    ideal_target_probabilities = []
    state_fidelities = []

    with _create_target_file(output_path, target) as handle:
        _save_mps(handle, "initial_mps", optical_mps)

        for iteration_index in range(GROVER_ITERATIONS):
            iteration = iteration_index + 1
            print(
                f"    target {target:03d}, iteration "
                f"{iteration}/{GROVER_ITERATIONS}"
            )
            iteration_group = handle.create_group(
                f"iteration_{iteration:02d}"
            )
            iteration_group.attrs["iteration"] = iteration

            # Optical closed-loop path.
            optical_mps = [
                tensor.to(grover.DTYPE)
                for tensor in optical_mps
            ]
            optical_mps = grover.apply_block_gate(optical_mps, oracle)
            grover.assert_bond2_shapes(optical_mps, "oracle")
            _save_mps(iteration_group, "after_oracle_mps", optical_mps)

            h1_group = iteration_group.create_group("hadamard_1")
            optical_mps = _optical_hadamard_layer_capture(
                optical_mps,
                encoded_hadamard,
                potmm,
                calibration,
                h1_group,
            )
            grover.assert_bond2_shapes(optical_mps, "first optical H")

            optical_mps = [
                tensor.to(grover.DTYPE)
                for tensor in optical_mps
            ]
            optical_mps = grover.apply_block_gate(
                optical_mps,
                phase_zero,
            )
            grover.assert_bond2_shapes(optical_mps, "phase-zero")
            _save_mps(
                iteration_group,
                "after_phase_zero_mps",
                optical_mps,
            )

            h2_group = iteration_group.create_group("hadamard_2")
            optical_mps = _optical_hadamard_layer_capture(
                optical_mps,
                encoded_hadamard,
                potmm,
                calibration,
                h2_group,
            )
            grover.assert_bond2_shapes(optical_mps, "second optical H")

            optical_mps, optical_state = grover.normalize_and_compress(
                optical_mps
            )
            grover.assert_bond2_shapes(optical_mps, "normalization")
            _save_mps(
                iteration_group,
                "after_normalization_mps",
                optical_mps,
            )
            # ``normalize_and_compress`` returns the normalized state before
            # its final bond-2 SVD.  This is the state used by the original
            # Grover script to report each iteration.  The reconstructed MPS
            # below is the actual state entering the next iteration, so save
            # both instead of silently conflating them.
            optical_state = optical_state / torch.linalg.vector_norm(
                optical_state
            )
            optical_next_state = _normalized_full_state(optical_mps)
            optical_probabilities = optical_state.abs().square().real

            # Digital bond-2 reference follows the same oracle/SVD sequence.
            digital_mps = [
                tensor.to(grover.DTYPE)
                for tensor in digital_mps
            ]
            digital_mps = grover.apply_block_gate(digital_mps, oracle)
            digital_mps = _digital_hadamard_layer(digital_mps)
            digital_mps = grover.apply_block_gate(
                [tensor.to(grover.DTYPE) for tensor in digital_mps],
                phase_zero,
            )
            digital_mps = _digital_hadamard_layer(digital_mps)
            digital_mps, digital_state = grover.normalize_and_compress(
                digital_mps
            )
            digital_state = digital_state / torch.linalg.vector_norm(
                digital_state
            )
            digital_next_state = _normalized_full_state(digital_mps)

            target_probability = float(
                optical_probabilities[target].detach().cpu()
            )
            ideal_target_probability = float(
                digital_state[target].abs().square().real.detach().cpu()
            )
            fidelity = _state_fidelity(
                optical_state,
                digital_state,
            )
            compression_fidelity = _state_fidelity(
                optical_state,
                optical_next_state,
            )
            top_index = int(
                torch.argmax(optical_probabilities).detach().cpu()
            )
            top_probability = float(
                optical_probabilities[top_index].detach().cpu()
            )

            _write_dataset(iteration_group, "state", optical_state)
            _write_dataset(
                iteration_group,
                "next_iteration_state",
                optical_next_state,
            )
            _write_dataset(
                iteration_group,
                "probabilities",
                optical_probabilities,
            )
            _write_dataset(
                iteration_group,
                "digital_reference_state",
                digital_state,
            )
            _write_dataset(
                iteration_group,
                "digital_next_iteration_state",
                digital_next_state,
            )
            iteration_group.attrs["target_probability"] = target_probability
            iteration_group.attrs[
                "digital_target_probability"
            ] = ideal_target_probability
            iteration_group.attrs["state_fidelity"] = fidelity
            iteration_group.attrs[
                "compression_fidelity"
            ] = compression_fidelity
            iteration_group.attrs["top_index"] = top_index
            iteration_group.attrs["top_probability"] = top_probability
            iteration_group.attrs["target_is_top"] = top_index == target

            target_probabilities.append(target_probability)
            ideal_target_probabilities.append(ideal_target_probability)
            state_fidelities.append(fidelity)
            handle.attrs["completed_iterations"] = iteration
            handle.flush()

            print(
                f"      P_target={target_probability:.6f}, "
                f"F_state={fidelity:.6f}, "
                f"top={top_index} ({top_probability:.6f})"
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        target_probabilities = np.asarray(
            target_probabilities,
            dtype=np.float32,
        )
        ideal_target_probabilities = np.asarray(
            ideal_target_probabilities,
            dtype=np.float32,
        )
        state_fidelities = np.asarray(state_fidelities, dtype=np.float32)
        _write_dataset(
            handle,
            "target_probability_curve",
            target_probabilities,
        )
        _write_dataset(
            handle,
            "digital_target_probability_curve",
            ideal_target_probabilities,
        )
        _write_dataset(handle, "state_fidelity_curve", state_fidelities)

        best_index = int(np.argmax(target_probabilities))
        handle.attrs["maximum_target_probability"] = float(
            target_probabilities[best_index]
        )
        handle.attrs["best_iteration"] = best_index + 1
        handle.attrs["final_target_probability"] = float(
            target_probabilities[-1]
        )
        handle.attrs["mean_state_fidelity"] = float(
            state_fidelities.mean()
        )
        handle.attrs["minimum_state_fidelity"] = float(
            state_fidelities.min()
        )
        handle.attrs["elapsed_seconds"] = time.time() - started
        handle.attrs["complete"] = True
        handle.flush()


def _completed_target_summary(path):
    try:
        with h5py.File(path, "r") as handle:
            if not bool(handle.attrs.get("complete", False)):
                return None
            return {
                "target": int(handle.attrs["target"]),
                "target_bits": str(handle.attrs["target_bits"]),
                "maximum_target_probability": float(
                    handle.attrs["maximum_target_probability"]
                ),
                "best_iteration": int(handle.attrs["best_iteration"]),
                "final_target_probability": float(
                    handle.attrs["final_target_probability"]
                ),
                "mean_state_fidelity": float(
                    handle.attrs["mean_state_fidelity"]
                ),
                "minimum_state_fidelity": float(
                    handle.attrs["minimum_state_fidelity"]
                ),
                "elapsed_seconds": float(handle.attrs["elapsed_seconds"]),
                "file": path.name,
            }
    except (OSError, KeyError):
        return None


def _update_master_outputs(output_root):
    rows = []
    curves = np.full(
        (STATE_DIMENSION, GROVER_ITERATIONS),
        np.nan,
        dtype=np.float32,
    )
    fidelity_curves = np.full_like(curves, np.nan)

    for path in sorted(output_root.glob("target_*.h5")):
        summary = _completed_target_summary(path)
        if summary is None:
            continue
        rows.append(summary)
        with h5py.File(path, "r") as handle:
            target = summary["target"]
            curves[target] = handle["target_probability_curve"][:]
            fidelity_curves[target] = handle["state_fidelity_curve"][:]

    rows.sort(key=lambda item: item["target"])
    summary_path = output_root / "all_targets_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = (
            "target",
            "target_bits",
            "maximum_target_probability",
            "best_iteration",
            "final_target_probability",
            "mean_state_fidelity",
            "minimum_state_fidelity",
            "elapsed_seconds",
            "file",
        )
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    np.save(output_root / "all_target_probability_curves.npy", curves)
    np.save(output_root / "all_target_fidelity_curves.npy", fidelity_curves)
    return rows


def _write_run_config(output_root):
    config = {
        "num_qubits": grover.NUM_QUBITS,
        "targets": [0, STATE_DIMENSION - 1],
        "grover_iterations": GROVER_ITERATIONS,
        "max_bond": grover.MAX_BOND,
        "active_wavelengths_nm": grover.ACTIVE_WAVELENGTHS_NM_BY_LEFT_BOND,
        "linear_phase_factors": grover.LINEAR_PHASE_FACTORS_BY_RIGHT_BOND,
        "detector_margin_pixels": grover.DETECTOR_MARGIN_PIXELS,
        "wavelength_bin_width_nm": grover.WAVELENGTH_BIN_WIDTH_NM,
        "readout_reducer": grover.READOUT_REDUCER,
        "save_field_rois": SAVE_FIELD_ROIS,
        "field_storage_dtype": np.dtype(FIELD_STORAGE_DTYPE).name,
        "field_roi_stride": FIELD_ROI_STRIDE,
        "field_storage_mode": FIELD_STORAGE_MODE,
        "hdf5_compression": HDF5_COMPRESSION,
        "hdf5_compression_level": HDF5_COMPRESSION_LEVEL,
    }
    path = output_root / "run_config.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)


def _write_shared_inputs(output_root, calibration, encoded_hadamard):
    """Persist inputs shared by all targets once, outside target files."""

    final_path = output_root / "shared_optical_inputs.h5"
    partial_path = output_root / "shared_optical_inputs.inprogress.h5"
    with h5py.File(partial_path, "w") as handle:
        handle.attrs["description"] = (
            "all-one calibration and encoded Hadamard shared by targets"
        )
        _write_dataset(handle, "encoded_hadamard", encoded_hadamard)
        calibration_group = handle.create_group("all_one_calibration")
        for site, tensor in enumerate(calibration):
            _write_dataset(calibration_group, f"site_{site}", tensor)
        handle.attrs["complete"] = True
        handle.flush()
    os.replace(partial_path, final_path)


def scan_targets(
    targets=range(STATE_DIMENSION),
    *,
    output_root=OUTPUT_ROOT,
    overwrite_completed=False,
):
    """Sequentially scan targets and resume at completed target files."""

    targets = tuple(int(target) for target in targets)
    if not targets:
        raise ValueError("targets must not be empty.")
    if any(target < 0 or target >= STATE_DIMENSION for target in targets):
        raise ValueError("Every target must lie between 0 and 127.")

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    _write_run_config(output_root)

    configured_wavelengths_nm = tuple(
        sorted(
            {
                wavelength
                for values in (
                    grover.ACTIVE_WAVELENGTHS_NM_BY_LEFT_BOND.values()
                )
                for wavelength in values
            }
        )
    )
    potmm = build_configurable_potmm(
        configured_wavelengths_nm,
        detector_margin_pixels=grover.DETECTOR_MARGIN_PIXELS,
        wavelength_bin_width_nm=grover.WAVELENGTH_BIN_WIDTH_NM,
        device=grover.DEVICE,
    )
    calibration = grover.load_or_generate_calibration(potmm)
    encoded_hadamard = grover.build_encoded_hadamard()
    _write_shared_inputs(output_root, calibration, encoded_hadamard)

    print("Device:", grover.DEVICE)
    print("Output directory:", output_root.resolve())
    print("Targets:", targets[0], "through", targets[-1])
    print("Grover iterations:", GROVER_ITERATIONS)
    print(
        "POTMM calls for requested targets:",
        len(targets) * GROVER_ITERATIONS * 2 * grover.NUM_QUBITS,
    )
    print("Save field ROIs:", SAVE_FIELD_ROIS)
    if SAVE_FIELD_ROIS:
        print("Field storage mode:", FIELD_STORAGE_MODE)
        print(
            "Field storage dtype/stride:",
            np.dtype(FIELD_STORAGE_DTYPE).name,
            FIELD_ROI_STRIDE,
        )

    first_new_target = True
    for position, target in enumerate(targets, start=1):
        final_path = output_root / f"target_{target:03d}.h5"
        partial_path = output_root / f"target_{target:03d}.inprogress.h5"

        existing = _completed_target_summary(final_path)
        if existing is not None and not overwrite_completed:
            print(
                f"[{position}/{len(targets)}] target {target:03d}: "
                "already complete, skipping"
            )
            continue

        if partial_path.exists():
            partial_path.unlink()

        print(f"[{position}/{len(targets)}] target {target:03d}: running")
        _run_one_target(
            target,
            partial_path,
            potmm,
            calibration,
            encoded_hadamard,
        )
        os.replace(partial_path, final_path)
        rows = _update_master_outputs(output_root)

        file_size_gib = final_path.stat().st_size / 1024**3
        print(
            f"  saved {final_path.name}: {file_size_gib:.3f} GiB; "
            f"completed targets={len(rows)}"
        )
        if first_new_target:
            estimated_gib = file_size_gib * STATE_DIMENSION
            free_gib = shutil.disk_usage(output_root).free / 1024**3
            print(
                "  estimated 128-target storage at this size: "
                f"{estimated_gib:.1f} GiB"
            )
            print(f"  currently free disk space: {free_gib:.1f} GiB")
            if estimated_gib > free_gib:
                print(
                    "  WARNING: estimated output exceeds free space. "
                    "Increase FIELD_ROI_STRIDE, disable SAVE_FIELD_ROIS, "
                    "or scan fewer targets."
                )
            first_new_target = False

    rows = _update_master_outputs(output_root)
    print("Completed target files:", len(rows))
    print("Summary:", output_root / "all_targets_summary.csv")
    return rows


def _parse_arguments():
    parser = argparse.ArgumentParser(
        description="Scan Grover targets and capture tensors/readout ROIs."
    )
    parser.add_argument(
        "--start-target",
        type=int,
        default=0,
        help="First target, inclusive (default: 0).",
    )
    parser.add_argument(
        "--end-target",
        type=int,
        default=127,
        help="Last target, inclusive (default: 127).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_ROOT,
        help="Output directory.",
    )
    parser.add_argument(
        "--overwrite-completed",
        action="store_true",
        help="Recompute targets that already have complete HDF5 files.",
    )
    parser.add_argument(
        "--no-fields",
        action="store_true",
        help="Save tensors/readouts but omit field ROI pixels.",
    )
    parser.add_argument(
        "--field-stride",
        type=int,
        default=FIELD_ROI_STRIDE,
        help="Spatial stride within stored field ROIs (default: 1).",
    )
    parser.add_argument(
        "--field-mode",
        choices=("channels", "bounding"),
        default=FIELD_STORAGE_MODE,
        help=(
            "'channels' saves only exact readout ROIs; 'bounding' saves "
            "one rectangle including gaps between channels."
        ),
    )
    parser.add_argument(
        "--field-dtype",
        choices=("float16", "float32"),
        default=np.dtype(FIELD_STORAGE_DTYPE).name,
        help=(
            "Stored field precision "
            f"(default: {np.dtype(FIELD_STORAGE_DTYPE).name})."
        ),
    )
    return parser.parse_args()


def main():
    global SAVE_FIELD_ROIS, FIELD_ROI_STRIDE
    global FIELD_STORAGE_MODE, FIELD_STORAGE_DTYPE

    arguments = _parse_arguments()
    if not 0 <= arguments.start_target <= arguments.end_target < STATE_DIMENSION:
        raise ValueError(
            "Require 0 <= start-target <= end-target <= 127."
        )
    if arguments.field_stride < 1:
        raise ValueError("field-stride must be at least one.")

    SAVE_FIELD_ROIS = not arguments.no_fields
    FIELD_ROI_STRIDE = arguments.field_stride
    FIELD_STORAGE_MODE = arguments.field_mode
    FIELD_STORAGE_DTYPE = np.dtype(arguments.field_dtype)
    scan_targets(
        range(arguments.start_target, arguments.end_target + 1),
        output_root=arguments.output_dir,
        overwrite_completed=arguments.overwrite_completed,
    )


if __name__ == "__main__":
    main()
