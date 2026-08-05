"""All-target Grover size-scaling benchmark for 3--6 qubits.

This script reuses the POTMM, readout, calibration, and bond-2 MPS functions
from ``Grover_POTMM_bond2_configurable.py``.  For every qubit count ``n`` in
3--6 it scans all ``2**n`` marked states.  No optical-field pixels are saved.

Each target is written immediately to a small compressed NPZ file so an
interrupted run can resume.  The saved data include the complete optical and
standard bond-2 states at every iteration, target probabilities, full-state
fidelities, top-1 decisions, target-to-competitor margins, and compression
fidelities.  Three CSV tables are regenerated after each completed target:

``target_iteration_metrics.csv``
    One row per qubit count, target, and iteration.

``iteration_summary.csv``
    Mean, population standard deviation, range, and top-1 rate at each size
    and iteration.

``size_summary.csv``
    Results at the standard Grover iteration and at the best common POTMM
    iteration for every qubit count.

The optical trajectory never receives the digital state, target signs, or an
ideal-reference correction.  The digital trajectory is used only for
post-hoc fidelity and probability comparisons.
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


DEFAULT_MIN_QUBITS = 3
DEFAULT_MAX_QUBITS = 6
DEFAULT_EXTRA_ITERATIONS = 4
DEFAULT_OUTPUT_ROOT = Path("grover_size_scaling_n3_n6")

REAL_TENSOR_RELATIVE_TOLERANCE = 1e-7
DIGITAL_ANALYTIC_TOLERANCE = 5e-5


def ideal_grover_iterations(num_qubits: int) -> int:
    """Return the rounded standard Grover iteration count."""

    dimension = 2**num_qubits
    theta = math.asin(1.0 / math.sqrt(dimension))
    return int(round(math.pi / (4.0 * theta) - 0.5))


def analytic_target_probability(num_qubits: int, iteration: int) -> float:
    """Exact marked-state probability for ideal Grover search."""

    theta = math.asin(1.0 / math.sqrt(2**num_qubits))
    return math.sin((2 * iteration + 1) * theta) ** 2


def bond2_shapes(num_qubits: int):
    """Return the expected open-boundary bond-2 MPS shapes."""

    if num_qubits < 2:
        raise ValueError("num_qubits must be at least two.")
    return (
        ((1, 2, 2),)
        + ((2, 2, 2),) * (num_qubits - 2)
        + ((2, 2, 1),)
    )


def assert_dynamic_bond2_shapes(mps, num_qubits: int, stage: str):
    expected = bond2_shapes(num_qubits)
    actual = tuple(tuple(tensor.shape) for tensor in mps)
    if actual != expected:
        raise RuntimeError(
            f"Unexpected MPS shapes after {stage}: {actual}; "
            f"expected {expected}."
        )


def normalized_full_state(mps):
    state = grover.mps_to_full_vector(mps)
    norm = torch.linalg.vector_norm(state)
    if norm <= grover.INPUT_SCALE_EPS:
        raise RuntimeError("The MPS state became zero.")
    return state / norm


def state_fidelity(first, second) -> float:
    """Gauge- and global-phase-invariant normalized pure-state fidelity."""

    first = first.reshape(-1)
    second = second.reshape(-1).to(first.device)
    common_dtype = torch.promote_types(first.dtype, second.dtype)
    first = first.to(common_dtype)
    second = second.to(common_dtype)
    first = first / torch.linalg.vector_norm(first)
    second = second / torch.linalg.vector_norm(second)
    value = torch.vdot(first, second).abs().square().real
    return float(torch.clamp(value, 0.0, 1.0).detach().cpu())


def assert_effectively_real(mps, stage: str):
    """Prevent silent loss of a complex MPS gauge before POTMM encoding."""

    maximum_imaginary = 0.0
    maximum_absolute = 0.0
    for tensor in mps:
        if torch.is_complex(tensor):
            maximum_imaginary = max(
                maximum_imaginary,
                float(tensor.imag.abs().amax().detach().cpu()),
            )
        maximum_absolute = max(
            maximum_absolute,
            float(tensor.abs().amax().detach().cpu()),
        )

    relative = maximum_imaginary / max(maximum_absolute, 1e-12)
    if relative > REAL_TENSOR_RELATIVE_TOLERANCE:
        raise RuntimeError(
            f"MPS before {stage} is not effectively real: "
            f"max |Im|={maximum_imaginary:.3e}, relative={relative:.3e}."
        )


def digital_hadamard_layer(mps):
    """Exact digital H layer used only to construct the reference path."""

    hadamard = torch.tensor(
        [[1.0, 1.0], [1.0, -1.0]],
        dtype=grover.DTYPE,
        device=grover.DEVICE,
    ) / math.sqrt(2.0)
    return [
        torch.tensordot(
            hadamard,
            tensor,
            dims=([1], [1]),
        ).permute(1, 0, 2).contiguous()
        for tensor in mps
    ]


def dynamic_calibration(base_calibration, num_qubits: int):
    """Map the three unique seven-qubit calibration layouts to any length."""

    layout_calibration = {}
    for shape, tensor in zip(grover.BOND2_SHAPES, base_calibration):
        key = (shape[0], shape[2])
        layout_calibration.setdefault(key, tensor)

    tensors = []
    for left_bond, _, right_bond in bond2_shapes(num_qubits):
        key = (left_bond, right_bond)
        if key not in layout_calibration:
            raise RuntimeError(f"Missing all-one calibration layout {key}.")
        tensor = layout_calibration[key].clone()
        expected_shape = (left_bond, 4, right_bond)
        if tuple(tensor.shape) != expected_shape:
            raise RuntimeError(
                f"Calibration layout {key} has shape {tuple(tensor.shape)}; "
                f"expected {expected_shape}."
            )
        tensors.append(tensor)
    return tensors


def build_potmm_and_calibration():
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
    base_calibration = grover.load_or_generate_calibration(potmm)
    return potmm, base_calibration


def configuration_signature(potmm) -> str:
    """Return a stable signature used to reject stale target files."""

    payload = {
        "max_bond": grover.MAX_BOND,
        "active_wavelengths_nm": (
            grover.ACTIVE_WAVELENGTHS_NM_BY_LEFT_BOND
        ),
        "linear_phase_factors": (
            grover.LINEAR_PHASE_FACTORS_BY_RIGHT_BOND
        ),
        "detector_margin_pixels": grover.DETECTOR_MARGIN_PIXELS,
        "wavelength_bin_width_nm": grover.WAVELENGTH_BIN_WIDTH_NM,
        "readout_reducer": grover.READOUT_REDUCER,
        "z_m": potmm.z,
        "pixel_size_m": potmm.pixel_size,
        "grid_size": potmm.grid_size,
        "aperture_rate": potmm.aperture_rate,
        "grid_size_full": potmm.grid_size_full,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _target_file_is_compatible(
    path: Path,
    num_qubits: int,
    target: int,
    iterations: int,
    expected_configuration_signature: str,
) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            return (
                int(data["complete"]) == 1
                and int(data["num_qubits"]) == num_qubits
                and int(data["target"]) == target
                and int(data["iterations"]) == iterations
                and str(data["configuration_signature"])
                == expected_configuration_signature
                and data["optical_states"].shape
                == (iterations, 2**num_qubits)
                and data["digital_states"].shape
                == (iterations, 2**num_qubits)
            )
    except (OSError, KeyError, ValueError):
        return False


def _save_target_result(path: Path, payload: dict):
    """Atomically save one completed target for safe resumption."""

    partial_path = path.with_suffix(".inprogress.npz")
    with partial_path.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    os.replace(partial_path, path)


def run_one_target(
    *,
    num_qubits: int,
    target: int,
    iterations: int,
    potmm,
    calibration,
    encoded_hadamard,
    run_signature: str,
):
    """Run independent optical and digital closed-loop trajectories."""

    dimension = 2**num_qubits
    oracle = grover.build_oracle(num_qubits, target)
    phase_zero = grover.build_phase_zero(num_qubits)
    optical_mps = grover.make_equal_superposition_mps(num_qubits)
    digital_mps = grover.make_equal_superposition_mps(num_qubits)

    optical_states = []
    digital_states = []
    optical_target_probabilities = []
    digital_target_probabilities = []
    fidelities = []
    compression_fidelities = []
    top_indices = []
    top_probabilities = []
    competitor_indices = []
    competitor_probabilities = []
    probability_margins = []

    with torch.no_grad():
        for iteration_index in range(iterations):
            iteration = iteration_index + 1

            # Optical closed-loop path.
            optical_mps = [
                tensor.to(grover.DTYPE) for tensor in optical_mps
            ]
            optical_mps = grover.apply_block_gate(optical_mps, oracle)
            assert_dynamic_bond2_shapes(
                optical_mps, num_qubits, "optical oracle"
            )
            assert_effectively_real(optical_mps, "first optical H layer")
            optical_mps = grover.optical_hadamard_layer(
                optical_mps,
                encoded_hadamard,
                potmm,
                calibration,
            )
            assert_dynamic_bond2_shapes(
                optical_mps, num_qubits, "first optical H layer"
            )

            optical_mps = [
                tensor.to(grover.DTYPE) for tensor in optical_mps
            ]
            optical_mps = grover.apply_block_gate(
                optical_mps, phase_zero
            )
            assert_dynamic_bond2_shapes(
                optical_mps, num_qubits, "optical phase-zero gate"
            )
            assert_effectively_real(optical_mps, "second optical H layer")
            optical_mps = grover.optical_hadamard_layer(
                optical_mps,
                encoded_hadamard,
                potmm,
                calibration,
            )
            assert_dynamic_bond2_shapes(
                optical_mps, num_qubits, "second optical H layer"
            )

            optical_mps, optical_state = grover.normalize_and_compress(
                optical_mps
            )
            assert_dynamic_bond2_shapes(
                optical_mps, num_qubits, "optical normalization"
            )
            optical_state = optical_state / torch.linalg.vector_norm(
                optical_state
            )
            optical_next_state = normalized_full_state(optical_mps)

            # Standard bond-2 reference.  It is never fed into the optical
            # trajectory or its readout/calibration functions.
            digital_mps = [
                tensor.to(grover.DTYPE) for tensor in digital_mps
            ]
            digital_mps = grover.apply_block_gate(digital_mps, oracle)
            digital_mps = digital_hadamard_layer(digital_mps)
            digital_mps = grover.apply_block_gate(
                [tensor.to(grover.DTYPE) for tensor in digital_mps],
                phase_zero,
            )
            digital_mps = digital_hadamard_layer(digital_mps)
            digital_mps, digital_state = grover.normalize_and_compress(
                digital_mps
            )
            assert_dynamic_bond2_shapes(
                digital_mps, num_qubits, "digital normalization"
            )
            digital_state = digital_state / torch.linalg.vector_norm(
                digital_state
            )

            optical_probabilities = optical_state.abs().square().real
            digital_probabilities = digital_state.abs().square().real
            if not torch.isclose(
                optical_probabilities.sum(),
                torch.tensor(
                    1.0,
                    device=optical_probabilities.device,
                    dtype=optical_probabilities.dtype,
                ),
                rtol=1e-5,
                atol=1e-6,
            ):
                raise RuntimeError("Optical probabilities are not normalized.")

            optical_target_probability = float(
                optical_probabilities[target].detach().cpu()
            )
            digital_target_probability = float(
                digital_probabilities[target].detach().cpu()
            )
            analytic_probability = analytic_target_probability(
                num_qubits, iteration
            )
            if abs(digital_target_probability - analytic_probability) > (
                DIGITAL_ANALYTIC_TOLERANCE
            ):
                raise RuntimeError(
                    "Digital bond-2 result disagrees with analytic Grover "
                    f"probability at n={num_qubits}, target={target}, "
                    f"iteration={iteration}: digital="
                    f"{digital_target_probability:.8f}, analytic="
                    f"{analytic_probability:.8f}."
                )

            top_index = int(torch.argmax(optical_probabilities).detach().cpu())
            top_probability = float(
                optical_probabilities[top_index].detach().cpu()
            )
            competitors = optical_probabilities.clone()
            competitors[target] = -torch.inf
            competitor_index = int(torch.argmax(competitors).detach().cpu())
            competitor_probability = float(
                competitors[competitor_index].detach().cpu()
            )

            optical_states.append(
                optical_state.detach().cpu().to(torch.complex64).numpy()
            )
            digital_states.append(
                digital_state.detach().cpu().to(torch.complex64).numpy()
            )
            optical_target_probabilities.append(optical_target_probability)
            digital_target_probabilities.append(digital_target_probability)
            fidelities.append(state_fidelity(optical_state, digital_state))
            compression_fidelities.append(
                state_fidelity(optical_state, optical_next_state)
            )
            top_indices.append(top_index)
            top_probabilities.append(top_probability)
            competitor_indices.append(competitor_index)
            competitor_probabilities.append(competitor_probability)
            probability_margins.append(
                optical_target_probability - competitor_probability
            )

            print(
                f"      iteration {iteration:02d}: "
                f"P_target={optical_target_probability:.6f}, "
                f"F_state={fidelities[-1]:.6f}, top={top_index}"
            )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return {
        "complete": np.asarray(1, dtype=np.int8),
        "num_qubits": np.asarray(num_qubits, dtype=np.int16),
        "state_dimension": np.asarray(dimension, dtype=np.int32),
        "target": np.asarray(target, dtype=np.int32),
        "target_bits": np.asarray(f"{target:0{num_qubits}b}"),
        "iterations": np.asarray(iterations, dtype=np.int16),
        "ideal_iterations": np.asarray(
            ideal_grover_iterations(num_qubits), dtype=np.int16
        ),
        "configuration_signature": np.asarray(run_signature),
        "optical_states": np.asarray(optical_states, dtype=np.complex64),
        "digital_states": np.asarray(digital_states, dtype=np.complex64),
        "optical_target_probability": np.asarray(
            optical_target_probabilities, dtype=np.float32
        ),
        "digital_target_probability": np.asarray(
            digital_target_probabilities, dtype=np.float32
        ),
        "state_fidelity": np.asarray(fidelities, dtype=np.float32),
        "compression_fidelity": np.asarray(
            compression_fidelities, dtype=np.float32
        ),
        "top_index": np.asarray(top_indices, dtype=np.int32),
        "top_probability": np.asarray(top_probabilities, dtype=np.float32),
        "competitor_index": np.asarray(competitor_indices, dtype=np.int32),
        "competitor_probability": np.asarray(
            competitor_probabilities, dtype=np.float32
        ),
        "probability_margin": np.asarray(
            probability_margins, dtype=np.float32
        ),
    }


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    partial_path = path.with_suffix(path.suffix + ".inprogress")
    with partial_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    os.replace(partial_path, path)


def summarize_results(output_root: Path, qubit_counts):
    """Regenerate detailed and aggregate CSV tables from completed NPZ files."""

    metric_rows = []
    iteration_rows = []
    size_rows = []

    for num_qubits in qubit_counts:
        dimension = 2**num_qubits
        qubit_dir = output_root / f"n{num_qubits:02d}"
        target_payloads = []

        for target in range(dimension):
            path = qubit_dir / f"target_{target:03d}.npz"
            if not path.is_file():
                continue
            with np.load(path, allow_pickle=False) as data:
                if int(data["complete"]) != 1:
                    continue
                payload = {
                    name: np.array(data[name], copy=True)
                    for name in (
                        "optical_target_probability",
                        "digital_target_probability",
                        "state_fidelity",
                        "compression_fidelity",
                        "top_index",
                        "top_probability",
                        "competitor_index",
                        "competitor_probability",
                        "probability_margin",
                    )
                }
                payload["target"] = int(data["target"])
                payload["iterations"] = int(data["iterations"])
                target_payloads.append(payload)

        if not target_payloads:
            continue

        target_payloads.sort(key=lambda item: item["target"])
        iterations = target_payloads[0]["iterations"]
        if any(item["iterations"] != iterations for item in target_payloads):
            raise RuntimeError(f"Inconsistent iteration counts for n={num_qubits}.")

        optical_matrix = np.stack(
            [item["optical_target_probability"] for item in target_payloads]
        )
        digital_matrix = np.stack(
            [item["digital_target_probability"] for item in target_payloads]
        )
        fidelity_matrix = np.stack(
            [item["state_fidelity"] for item in target_payloads]
        )
        compression_matrix = np.stack(
            [item["compression_fidelity"] for item in target_payloads]
        )
        top_index_matrix = np.stack(
            [item["top_index"] for item in target_payloads]
        )
        margin_matrix = np.stack(
            [item["probability_margin"] for item in target_payloads]
        )
        targets = np.asarray(
            [item["target"] for item in target_payloads], dtype=np.int32
        )
        target_is_top = top_index_matrix == targets[:, None]

        for row_index, item in enumerate(target_payloads):
            target = item["target"]
            for iteration_index in range(iterations):
                metric_rows.append(
                    {
                        "num_qubits": num_qubits,
                        "state_dimension": dimension,
                        "target": target,
                        "target_bits": f"{target:0{num_qubits}b}",
                        "iteration": iteration_index + 1,
                        "optical_target_probability": float(
                            optical_matrix[row_index, iteration_index]
                        ),
                        "digital_target_probability": float(
                            digital_matrix[row_index, iteration_index]
                        ),
                        "analytic_target_probability": (
                            analytic_target_probability(
                                num_qubits, iteration_index + 1
                            )
                        ),
                        "state_fidelity": float(
                            fidelity_matrix[row_index, iteration_index]
                        ),
                        "compression_fidelity": float(
                            compression_matrix[row_index, iteration_index]
                        ),
                        "top_index": int(
                            top_index_matrix[row_index, iteration_index]
                        ),
                        "target_is_top": bool(
                            target_is_top[row_index, iteration_index]
                        ),
                        "top_probability": float(
                            item["top_probability"][iteration_index]
                        ),
                        "competitor_index": int(
                            item["competitor_index"][iteration_index]
                        ),
                        "competitor_probability": float(
                            item["competitor_probability"][iteration_index]
                        ),
                        "probability_margin": float(
                            margin_matrix[row_index, iteration_index]
                        ),
                    }
                )

        for iteration_index in range(iterations):
            probabilities = optical_matrix[:, iteration_index]
            fidelities = fidelity_matrix[:, iteration_index]
            margins = margin_matrix[:, iteration_index]
            iteration_rows.append(
                {
                    "num_qubits": num_qubits,
                    "state_dimension": dimension,
                    "completed_targets": len(target_payloads),
                    "expected_targets": dimension,
                    "iteration": iteration_index + 1,
                    "optical_probability_mean": float(probabilities.mean()),
                    "optical_probability_std": float(
                        probabilities.std(ddof=0)
                    ),
                    "optical_probability_min": float(probabilities.min()),
                    "optical_probability_max": float(probabilities.max()),
                    "digital_probability_mean": float(
                        digital_matrix[:, iteration_index].mean()
                    ),
                    "analytic_probability": analytic_target_probability(
                        num_qubits, iteration_index + 1
                    ),
                    "state_fidelity_mean": float(fidelities.mean()),
                    "state_fidelity_std": float(fidelities.std(ddof=0)),
                    "state_fidelity_min": float(fidelities.min()),
                    "compression_fidelity_mean": float(
                        compression_matrix[:, iteration_index].mean()
                    ),
                    "top1_count": int(
                        target_is_top[:, iteration_index].sum()
                    ),
                    "top1_rate": float(
                        target_is_top[:, iteration_index].mean()
                    ),
                    "minimum_probability_margin": float(margins.min()),
                }
            )

        ideal_iteration = ideal_grover_iterations(num_qubits)
        best_common_iteration = int(optical_matrix.mean(axis=0).argmax()) + 1

        def metrics_at(iteration):
            column = iteration - 1
            probabilities = optical_matrix[:, column]
            fidelities = fidelity_matrix[:, column]
            return {
                "probability_mean": float(probabilities.mean()),
                "probability_std": float(probabilities.std(ddof=0)),
                "probability_min": float(probabilities.min()),
                "probability_max": float(probabilities.max()),
                "state_fidelity_mean": float(fidelities.mean()),
                "state_fidelity_std": float(fidelities.std(ddof=0)),
                "top1_count": int(target_is_top[:, column].sum()),
                "top1_rate": float(target_is_top[:, column].mean()),
                "minimum_margin": float(margin_matrix[:, column].min()),
            }

        ideal_metrics = metrics_at(ideal_iteration)
        best_metrics = metrics_at(best_common_iteration)
        size_rows.append(
            {
                "num_qubits": num_qubits,
                "state_dimension": dimension,
                "completed_targets": len(target_payloads),
                "expected_targets": dimension,
                "simulated_iterations": iterations,
                "ideal_iteration": ideal_iteration,
                "ideal_optical_probability_mean": ideal_metrics[
                    "probability_mean"
                ],
                "ideal_optical_probability_std": ideal_metrics[
                    "probability_std"
                ],
                "ideal_optical_probability_min": ideal_metrics[
                    "probability_min"
                ],
                "ideal_state_fidelity_mean": ideal_metrics[
                    "state_fidelity_mean"
                ],
                "ideal_state_fidelity_std": ideal_metrics[
                    "state_fidelity_std"
                ],
                "ideal_top1_count": ideal_metrics["top1_count"],
                "ideal_top1_rate": ideal_metrics["top1_rate"],
                "best_common_iteration": best_common_iteration,
                "best_optical_probability_mean": best_metrics[
                    "probability_mean"
                ],
                "best_optical_probability_std": best_metrics[
                    "probability_std"
                ],
                "best_optical_probability_min": best_metrics[
                    "probability_min"
                ],
                "best_state_fidelity_mean": best_metrics[
                    "state_fidelity_mean"
                ],
                "best_state_fidelity_std": best_metrics[
                    "state_fidelity_std"
                ],
                "best_top1_count": best_metrics["top1_count"],
                "best_top1_rate": best_metrics["top1_rate"],
                "best_minimum_margin": best_metrics["minimum_margin"],
            }
        )

    _write_csv(output_root / "target_iteration_metrics.csv", metric_rows)
    _write_csv(output_root / "iteration_summary.csv", iteration_rows)
    _write_csv(output_root / "size_summary.csv", size_rows)
    return size_rows


def _write_run_config(
    output_root: Path,
    qubit_counts,
    extra_iterations: int,
    potmm,
):
    config = {
        "qubit_counts": list(qubit_counts),
        "extra_iterations_after_ideal": extra_iterations,
        "max_bond": grover.MAX_BOND,
        "active_wavelengths_nm": (
            grover.ACTIVE_WAVELENGTHS_NM_BY_LEFT_BOND
        ),
        "linear_phase_factors": (
            grover.LINEAR_PHASE_FACTORS_BY_RIGHT_BOND
        ),
        "detector_margin_pixels": grover.DETECTOR_MARGIN_PIXELS,
        "wavelength_bin_width_nm": grover.WAVELENGTH_BIN_WIDTH_NM,
        "readout_reducer": grover.READOUT_REDUCER,
        "calibration_file": str(grover.CALIBRATION_FILE),
        "z_m": potmm.z,
        "pixel_size_m": potmm.pixel_size,
        "grid_size": potmm.grid_size,
        "aperture_rate": potmm.aperture_rate,
        "grid_size_full": potmm.grid_size_full,
        "raw_optical_fields_saved": False,
    }
    path = output_root / "run_config.json"
    partial_path = path.with_suffix(".json.inprogress")
    with partial_path.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    os.replace(partial_path, path)


def run_size_scaling(
    qubit_counts=range(DEFAULT_MIN_QUBITS, DEFAULT_MAX_QUBITS + 1),
    *,
    output_root=DEFAULT_OUTPUT_ROOT,
    extra_iterations=DEFAULT_EXTRA_ITERATIONS,
    overwrite=False,
):
    """Run every target for each requested qubit count."""

    qubit_counts = tuple(int(value) for value in qubit_counts)
    if not qubit_counts:
        raise ValueError("qubit_counts must not be empty.")
    if any(value < 3 or value > 6 for value in qubit_counts):
        raise ValueError("This benchmark requires qubit counts from 3 to 6.")
    if extra_iterations < 0:
        raise ValueError("extra_iterations must be non-negative.")

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    potmm, base_calibration = build_potmm_and_calibration()
    run_signature = configuration_signature(potmm)
    encoded_hadamard = grover.build_encoded_hadamard()
    _write_run_config(
        output_root,
        qubit_counts,
        extra_iterations,
        potmm,
    )

    total_targets = sum(2**value for value in qubit_counts)
    total_potmm_calls = sum(
        2
        * value
        * (ideal_grover_iterations(value) + extra_iterations)
        * 2**value
        for value in qubit_counts
    )
    print("Device:", grover.DEVICE)
    print("Qubit counts:", qubit_counts)
    print("Total targets:", total_targets)
    print("Estimated POTMM calls:", total_potmm_calls)
    print("Raw optical fields saved: False")
    print("Output directory:", output_root.resolve())

    global_target_position = 0
    started = time.time()
    for num_qubits in qubit_counts:
        dimension = 2**num_qubits
        iterations = (
            ideal_grover_iterations(num_qubits) + extra_iterations
        )
        calibration = dynamic_calibration(
            base_calibration, num_qubits
        )
        qubit_dir = output_root / f"n{num_qubits:02d}"
        qubit_dir.mkdir(parents=True, exist_ok=True)

        print(
            f"\n=== n={num_qubits}, targets={dimension}, "
            f"iterations={iterations}, ideal="
            f"{ideal_grover_iterations(num_qubits)} ==="
        )
        for target in range(dimension):
            global_target_position += 1
            path = qubit_dir / f"target_{target:03d}.npz"
            if (
                not overwrite
                and _target_file_is_compatible(
                    path,
                    num_qubits,
                    target,
                    iterations,
                    run_signature,
                )
            ):
                print(
                    f"[{global_target_position}/{total_targets}] "
                    f"n={num_qubits}, target={target:03d}: complete, skipping"
                )
                continue

            print(
                f"[{global_target_position}/{total_targets}] "
                f"n={num_qubits}, target={target:03d}: running"
            )
            payload = run_one_target(
                num_qubits=num_qubits,
                target=target,
                iterations=iterations,
                potmm=potmm,
                calibration=calibration,
                encoded_hadamard=encoded_hadamard,
                run_signature=run_signature,
            )
            _save_target_result(path, payload)
            summarize_results(output_root, qubit_counts)

    size_rows = summarize_results(output_root, qubit_counts)
    elapsed = time.time() - started
    print(f"\nCompleted in {elapsed:.2f} s")
    print("Saved:", output_root / "target_iteration_metrics.csv")
    print("Saved:", output_root / "iteration_summary.csv")
    print("Saved:", output_root / "size_summary.csv")
    print("\nSize summary")
    for row in size_rows:
        print(
            f"n={row['num_qubits']}: ideal iteration "
            f"{row['ideal_iteration']}, mean P="
            f"{row['ideal_optical_probability_mean']:.6f}; "
            f"best common iteration {row['best_common_iteration']}, "
            f"mean P={row['best_optical_probability_mean']:.6f}, "
            f"top-1={row['best_top1_count']}/"
            f"{row['completed_targets']}"
        )
    return size_rows


def _parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Run all-target POTMM Grover size scaling for 3--6 qubits."
        )
    )
    parser.add_argument(
        "--min-qubits",
        type=int,
        default=DEFAULT_MIN_QUBITS,
        help="Smallest qubit count, inclusive (default: 3).",
    )
    parser.add_argument(
        "--max-qubits",
        type=int,
        default=DEFAULT_MAX_QUBITS,
        help="Largest qubit count, inclusive (default: 6).",
    )
    parser.add_argument(
        "--extra-iterations",
        type=int,
        default=DEFAULT_EXTRA_ITERATIONS,
        help=(
            "Iterations retained after the standard rounded optimum "
            "(default: 4)."
        ),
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
        help="Recompute compatible completed target files.",
    )
    return parser.parse_args()


def main():
    arguments = _parse_arguments()
    if not (
        3
        <= arguments.min_qubits
        <= arguments.max_qubits
        <= 6
    ):
        raise ValueError("Require 3 <= min-qubits <= max-qubits <= 6.")
    run_size_scaling(
        range(arguments.min_qubits, arguments.max_qubits + 1),
        output_root=arguments.output_dir,
        extra_iterations=arguments.extra_iterations,
        overwrite=arguments.overwrite,
    )


if __name__ == "__main__":
    main()
