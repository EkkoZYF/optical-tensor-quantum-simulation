"""Evaluate the HDF5 output of Grover_POTMM_all_targets_capture.py.

The evaluator intentionally does not load the saved optical-field ROIs.  It
reads only the small state/tensor datasets and therefore remains practical for
a full 128-target scan.

Main entry point
----------------
    evaluate_grover_scan(
        data_dir="grover_all_targets_q0351",
        output_dir="grover_all_targets_q0351/evaluation",
    )

The function evaluates three levels:

1. Algorithm level: target probability, digital-reference probability,
   top-1 success, state fidelity, and SVD compression fidelity.
2. Optical-layer level: fidelity, relative L2 error, and sign agreement of
   every optical Hadamard layer against the exact real-valued Hadamard
   contraction of its saved input tensors.
3. Site level: the same contraction metrics for every individual MPS site.

All reported layer errors use the tensors exactly as stored.  No fitted gain,
sign replacement, ideal-reference correction, or result modification is
applied.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import h5py
import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EPS = 1e-12
DEFAULT_DATA_DIR = Path("grover_all_targets_q0351")
PROBABILITY_THRESHOLDS = (0.50, 0.90, 0.95)


def _decode_text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _finite_mean(values):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else math.nan


def _finite_std(values):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    return float(finite.std(ddof=0)) if finite.size else math.nan


def _finite_min(values):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    return float(finite.min()) if finite.size else math.nan


def _finite_max(values):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    return float(finite.max()) if finite.size else math.nan


def _state_fidelity(first, second):
    first = np.asarray(first).reshape(-1).astype(np.complex128, copy=False)
    second = np.asarray(second).reshape(-1).astype(np.complex128, copy=False)
    first_norm = np.linalg.norm(first)
    second_norm = np.linalg.norm(second)
    if first_norm <= EPS or second_norm <= EPS:
        return math.nan
    overlap = np.vdot(first, second)
    value = abs(overlap) ** 2 / (first_norm**2 * second_norm**2)
    return float(np.clip(value.real, 0.0, 1.0))


def _relative_l2(measured, reference):
    measured = np.asarray(measured).reshape(-1)
    reference = np.asarray(reference).reshape(-1)
    denominator = np.linalg.norm(reference)
    if denominator <= EPS:
        return 0.0 if np.linalg.norm(measured) <= EPS else math.inf
    return float(np.linalg.norm(measured - reference) / denominator)


def _sign_agreement(measured, reference):
    measured = np.asarray(measured).reshape(-1).real
    reference = np.asarray(reference).reshape(-1).real
    valid = np.abs(reference) > EPS
    if not np.any(valid):
        return math.nan
    return float(
        np.mean(np.sign(measured[valid]) == np.sign(reference[valid]))
    )


def _imaginary_fraction(values):
    values = np.asarray(values).reshape(-1)
    denominator = np.linalg.norm(values)
    if denominator <= EPS:
        return 0.0
    return float(np.linalg.norm(values.imag) / denominator)


def _site_number(name):
    return int(name.rsplit("_", 1)[1])


def _evaluate_hadamard_layer(layer_group, target, iteration, layer):
    """Evaluate one saved optical H layer without changing its output."""

    site_names = sorted(
        (
            name
            for name in layer_group.keys()
            if name.startswith("site_")
            and isinstance(layer_group[name], h5py.Group)
            and "input_tensor" in layer_group[name]
            and "decoded_tensor" in layer_group[name]
        ),
        key=_site_number,
    )
    if not site_names:
        return None, []

    hadamard = np.asarray(
        [[1.0, 1.0], [1.0, -1.0]],
        dtype=np.float64,
    ) / math.sqrt(2.0)

    inputs = []
    measured_sites = []
    ideal_sites = []
    for name in site_names:
        site_group = layer_group[name]
        input_tensor = site_group["input_tensor"][:]
        measured = site_group["decoded_tensor"][:]

        # The POTMM encoding in the simulation explicitly uses tensor.real.
        # This is therefore the exact numerical contraction presented to the
        # optical processor, not a post-hoc ideal-reference correction.
        ideal = np.einsum(
            "pi,lir->lpr",
            hadamard,
            input_tensor.real,
            optimize=True,
        )
        inputs.append(input_tensor)
        measured_sites.append(measured)
        ideal_sites.append(ideal)

    # getresults() normalizes the whole seven-site layer by one global maximum.
    # Apply the same known normalization to the exact contractions so that the
    # raw relative error is evaluated on the same scale.
    ideal_peak = max(float(np.max(np.abs(value))) for value in ideal_sites)
    if ideal_peak > EPS:
        ideal_sites = [value / ideal_peak for value in ideal_sites]

    site_rows = []
    for name, input_tensor, measured, ideal in zip(
        site_names,
        inputs,
        measured_sites,
        ideal_sites,
    ):
        site_rows.append(
            {
                "target": target,
                "iteration": iteration,
                "layer": layer,
                "site": _site_number(name),
                "tensor_fidelity": _state_fidelity(measured, ideal),
                "relative_l2_error": _relative_l2(measured, ideal),
                "sign_agreement": _sign_agreement(measured, ideal),
                "input_imaginary_fraction": _imaginary_fraction(
                    input_tensor
                ),
                "measured_peak": float(np.max(np.abs(measured))),
                "ideal_peak_after_layer_normalization": float(
                    np.max(np.abs(ideal))
                ),
                "element_count": int(np.asarray(measured).size),
            }
        )

    measured_all = np.concatenate(
        [np.asarray(value).reshape(-1) for value in measured_sites]
    )
    ideal_all = np.concatenate(
        [np.asarray(value).reshape(-1) for value in ideal_sites]
    )
    input_all = np.concatenate(
        [np.asarray(value).reshape(-1) for value in inputs]
    )
    layer_row = {
        "target": target,
        "iteration": iteration,
        "layer": layer,
        "tensor_fidelity": _state_fidelity(measured_all, ideal_all),
        "relative_l2_error": _relative_l2(measured_all, ideal_all),
        "sign_agreement": _sign_agreement(measured_all, ideal_all),
        "input_imaginary_fraction": _imaginary_fraction(input_all),
        "measured_peak": float(np.max(np.abs(measured_all))),
        "ideal_peak_before_normalization": ideal_peak,
        "element_count": int(measured_all.size),
    }
    return layer_row, site_rows


def _iteration_record(handle, target, iteration):
    group = handle[f"iteration_{iteration:02d}"]
    probabilities = group["probabilities"][:]
    target_probability = float(
        group.attrs.get("target_probability", probabilities[target])
    )

    if "digital_target_probability" in group.attrs:
        digital_target_probability = float(
            group.attrs["digital_target_probability"]
        )
    elif "digital_reference_state" in group:
        digital_state = group["digital_reference_state"][:]
        digital_target_probability = float(abs(digital_state[target]) ** 2)
    else:
        digital_target_probability = math.nan

    if "state_fidelity" in group.attrs:
        state_fidelity = float(group.attrs["state_fidelity"])
    elif "state" in group and "digital_reference_state" in group:
        state_fidelity = _state_fidelity(
            group["state"][:],
            group["digital_reference_state"][:],
        )
    else:
        state_fidelity = math.nan

    if "compression_fidelity" in group.attrs:
        compression_fidelity = float(group.attrs["compression_fidelity"])
    elif "state" in group and "next_iteration_state" in group:
        compression_fidelity = _state_fidelity(
            group["state"][:],
            group["next_iteration_state"][:],
        )
    else:
        compression_fidelity = math.nan

    top_index = int(
        group.attrs.get("top_index", int(np.argmax(probabilities)))
    )
    top_probability = float(
        group.attrs.get("top_probability", probabilities[top_index])
    )
    return {
        "target": target,
        "iteration": iteration,
        "target_probability": target_probability,
        "digital_target_probability": digital_target_probability,
        "absolute_probability_error": abs(
            target_probability - digital_target_probability
        ),
        "squared_probability_error": (
            target_probability - digital_target_probability
        )
        ** 2,
        "state_fidelity": state_fidelity,
        "compression_fidelity": compression_fidelity,
        "top_index": top_index,
        "top_probability": top_probability,
        "target_is_top": int(top_index == target),
    }


def _write_csv(path, rows, fieldnames=None):
    if fieldnames is None:
        if not rows:
            return
        fieldnames = tuple(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _summarize_iterations(
    iteration_rows,
    layer_rows,
    iterations,
    thresholds,
):
    output = []
    for iteration in iterations:
        current = [
            row for row in iteration_rows if row["iteration"] == iteration
        ]
        probabilities = [row["target_probability"] for row in current]
        digital = [row["digital_target_probability"] for row in current]
        absolute_errors = [
            row["absolute_probability_error"] for row in current
        ]
        squared_errors = [
            row["squared_probability_error"] for row in current
        ]
        state_fidelities = [row["state_fidelity"] for row in current]
        compression_fidelities = [
            row["compression_fidelity"] for row in current
        ]
        row = {
            "iteration": iteration,
            "target_count": len(current),
            "mean_target_probability": _finite_mean(probabilities),
            "std_target_probability": _finite_std(probabilities),
            "minimum_target_probability": _finite_min(probabilities),
            "maximum_target_probability": _finite_max(probabilities),
            "mean_digital_target_probability": _finite_mean(digital),
            "probability_mae": _finite_mean(absolute_errors),
            "probability_rmse": math.sqrt(_finite_mean(squared_errors)),
            "top1_success_rate": _finite_mean(
                [value["target_is_top"] for value in current]
            ),
            "mean_state_fidelity": _finite_mean(state_fidelities),
            "minimum_state_fidelity": _finite_min(state_fidelities),
            "mean_compression_fidelity": _finite_mean(
                compression_fidelities
            ),
            "minimum_compression_fidelity": _finite_min(
                compression_fidelities
            ),
        }
        for threshold in thresholds:
            key = f"probability_at_least_{threshold:.2f}_rate"
            row[key] = _finite_mean(
                [float(value >= threshold) for value in probabilities]
            )

        for layer in (1, 2):
            selected = [
                value
                for value in layer_rows
                if value["iteration"] == iteration
                and value["layer"] == layer
            ]
            row[f"hadamard_{layer}_mean_tensor_fidelity"] = _finite_mean(
                [value["tensor_fidelity"] for value in selected]
            )
            row[f"hadamard_{layer}_mean_relative_l2_error"] = _finite_mean(
                [value["relative_l2_error"] for value in selected]
            )
            row[f"hadamard_{layer}_mean_sign_agreement"] = _finite_mean(
                [value["sign_agreement"] for value in selected]
            )
        output.append(row)
    return output


def _summarize_targets(iteration_rows, targets, thresholds):
    output = []
    for target in targets:
        current = sorted(
            (row for row in iteration_rows if row["target"] == target),
            key=lambda row: row["iteration"],
        )
        probabilities = np.asarray(
            [row["target_probability"] for row in current],
            dtype=np.float64,
        )
        best_position = int(np.nanargmax(probabilities))
        row = {
            "target": target,
            "target_bits": f"{target:07b}",
            "maximum_target_probability": float(probabilities[best_position]),
            "best_iteration": current[best_position]["iteration"],
            "final_target_probability": float(probabilities[-1]),
            "final_top_index": current[-1]["top_index"],
            "final_target_is_top": current[-1]["target_is_top"],
            "mean_state_fidelity": _finite_mean(
                [value["state_fidelity"] for value in current]
            ),
            "minimum_state_fidelity": _finite_min(
                [value["state_fidelity"] for value in current]
            ),
            "mean_compression_fidelity": _finite_mean(
                [value["compression_fidelity"] for value in current]
            ),
        }
        for threshold in thresholds:
            indices = np.flatnonzero(probabilities >= threshold)
            row[f"first_iteration_at_least_{threshold:.2f}"] = (
                int(current[int(indices[0])]["iteration"])
                if indices.size
                else ""
            )
        output.append(row)
    return output


def _make_probability_matrix(iteration_rows, targets, iterations, key):
    target_to_row = {target: position for position, target in enumerate(targets)}
    iteration_to_column = {
        iteration: position for position, iteration in enumerate(iterations)
    }
    matrix = np.full(
        (len(targets), len(iterations)),
        np.nan,
        dtype=np.float32,
    )
    for row in iteration_rows:
        matrix[
            target_to_row[row["target"]],
            iteration_to_column[row["iteration"]],
        ] = row[key]
    return matrix


def _plot_summary(
    output_path,
    iteration_summary,
    target_summary,
    thresholds,
    state_dimension,
):
    iterations = np.asarray(
        [row["iteration"] for row in iteration_summary]
    )
    mean_probability = np.asarray(
        [row["mean_target_probability"] for row in iteration_summary]
    )
    std_probability = np.asarray(
        [row["std_target_probability"] for row in iteration_summary]
    )
    digital_probability = np.asarray(
        [row["mean_digital_target_probability"] for row in iteration_summary]
    )
    theta = math.asin(1.0 / math.sqrt(state_dimension))
    analytic_probability = np.sin((2 * iterations + 1) * theta) ** 2

    figure, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))

    axis = axes[0, 0]
    axis.plot(iterations, mean_probability, "o-", label="POTMM mean")
    axis.fill_between(
        iterations,
        np.clip(mean_probability - std_probability, 0, 1),
        np.clip(mean_probability + std_probability, 0, 1),
        alpha=0.20,
        label="POTMM ±1 s.d.",
    )
    axis.plot(iterations, digital_probability, "s--", label="Digital bond-2")
    axis.plot(iterations, analytic_probability, "k:", label="Ideal Grover")
    axis.set_title("Target probability")
    axis.set_xlabel("Grover iteration")
    axis.set_ylabel("Probability")
    axis.set_ylim(0, 1.03)
    axis.legend(frameon=False, fontsize=8)

    axis = axes[0, 1]
    axis.plot(
        iterations,
        [row["top1_success_rate"] for row in iteration_summary],
        "o-",
        label="Target is top-1",
    )
    for threshold in thresholds:
        axis.plot(
            iterations,
            [
                row[f"probability_at_least_{threshold:.2f}_rate"]
                for row in iteration_summary
            ],
            marker="o",
            label=f"P(target) ≥ {threshold:.2f}",
        )
    axis.set_title("Success rate across targets")
    axis.set_xlabel("Grover iteration")
    axis.set_ylabel("Fraction of completed targets")
    axis.set_ylim(0, 1.03)
    axis.legend(frameon=False, fontsize=8)

    axis = axes[1, 0]
    axis.plot(
        iterations,
        [row["mean_state_fidelity"] for row in iteration_summary],
        "o-",
        label="Full-state fidelity",
    )
    axis.plot(
        iterations,
        [row["mean_compression_fidelity"] for row in iteration_summary],
        "o-",
        label="SVD compression fidelity",
    )
    for layer in (1, 2):
        axis.plot(
            iterations,
            [
                row[f"hadamard_{layer}_mean_tensor_fidelity"]
                for row in iteration_summary
            ],
            "o--",
            label=f"Optical H{layer} tensor fidelity",
        )
    axis.set_title("Fidelity by iteration")
    axis.set_xlabel("Grover iteration")
    axis.set_ylabel("Fidelity")
    axis.set_ylim(0, 1.01)
    axis.legend(frameon=False, fontsize=8)

    axis = axes[1, 1]
    targets = np.asarray([row["target"] for row in target_summary])
    maximums = np.asarray(
        [row["maximum_target_probability"] for row in target_summary]
    )
    axis.plot(targets, maximums, ".-", linewidth=0.8, markersize=3)
    axis.axhline(0.95, color="black", linestyle=":", linewidth=1)
    axis.set_title("Best probability for each target")
    axis.set_xlabel("Target index")
    axis.set_ylabel("Maximum target probability")
    axis.set_xlim(targets.min(), targets.max())
    axis.set_ylim(0, 1.03)

    for axis in axes.ravel():
        axis.grid(alpha=0.25)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def _plot_heatmap(output_path, matrix, targets, iterations):
    figure, axis = plt.subplots(figsize=(8.2, 7.2))
    image = axis.imshow(
        matrix,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        vmin=0,
        vmax=1,
        cmap="viridis",
    )
    axis.set_title("Target probability across all Grover simulations")
    axis.set_xlabel("Grover iteration")
    axis.set_ylabel("Target index")
    axis.set_xticks(np.arange(len(iterations)))
    axis.set_xticklabels(iterations)
    if len(targets) > 1:
        tick_positions = np.linspace(0, len(targets) - 1, 9).round().astype(int)
        axis.set_yticks(tick_positions)
        axis.set_yticklabels([targets[position] for position in tick_positions])
    colorbar = figure.colorbar(image, ax=axis, pad=0.02)
    colorbar.set_label("Target probability")
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def evaluate_grover_scan(
    data_dir=DEFAULT_DATA_DIR,
    output_dir=None,
    *,
    analyze_layers=True,
    probability_thresholds=PROBABILITY_THRESHOLDS,
):
    """Evaluate all completed target HDF5 files in ``data_dir``.

    Returns
    -------
    summary : dict
        Aggregate metrics and paths to the generated output files.
    """

    data_dir = Path(data_dir)
    if output_dir is None:
        output_dir = data_dir / "evaluation"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_paths = sorted(data_dir.glob("target_[0-9][0-9][0-9].h5"))
    if not candidate_paths:
        raise FileNotFoundError(
            f"No target_NNN.h5 files were found in: {data_dir.resolve()}"
        )

    iteration_rows = []
    layer_rows = []
    site_rows = []
    completed_targets = []
    skipped_files = []
    seen_targets = set()
    state_dimension = 128

    for path in candidate_paths:
        try:
            with h5py.File(path, "r") as handle:
                if not bool(handle.attrs.get("complete", False)):
                    skipped_files.append(path.name)
                    continue
                target = int(handle.attrs["target"])
                if target in seen_targets:
                    raise RuntimeError(f"Duplicate completed target: {target}")
                seen_targets.add(target)
                completed_targets.append(target)
                num_qubits = int(handle.attrs.get("num_qubits", 7))
                state_dimension = 2**num_qubits
                iteration_names = sorted(
                    name
                    for name in handle.keys()
                    if name.startswith("iteration_")
                )
                for iteration_name in iteration_names:
                    iteration = int(iteration_name.split("_")[1])
                    iteration_rows.append(
                        _iteration_record(handle, target, iteration)
                    )
                    if analyze_layers:
                        iteration_group = handle[iteration_name]
                        for layer in (1, 2):
                            layer_name = f"hadamard_{layer}"
                            if layer_name not in iteration_group:
                                continue
                            layer_row, current_site_rows = (
                                _evaluate_hadamard_layer(
                                    iteration_group[layer_name],
                                    target,
                                    iteration,
                                    layer,
                                )
                            )
                            if layer_row is not None:
                                layer_rows.append(layer_row)
                                site_rows.extend(current_site_rows)
        except OSError:
            skipped_files.append(path.name)

    if not completed_targets:
        raise RuntimeError("No completed target files could be read.")

    completed_targets.sort()
    iterations = sorted({row["iteration"] for row in iteration_rows})
    expected_targets = list(range(state_dimension))
    missing_targets = sorted(set(expected_targets) - set(completed_targets))

    iteration_summary = _summarize_iterations(
        iteration_rows,
        layer_rows,
        iterations,
        probability_thresholds,
    )
    target_summary = _summarize_targets(
        iteration_rows,
        completed_targets,
        probability_thresholds,
    )

    probability_matrix = _make_probability_matrix(
        iteration_rows,
        completed_targets,
        iterations,
        "target_probability",
    )
    digital_probability_matrix = _make_probability_matrix(
        iteration_rows,
        completed_targets,
        iterations,
        "digital_target_probability",
    )
    state_fidelity_matrix = _make_probability_matrix(
        iteration_rows,
        completed_targets,
        iterations,
        "state_fidelity",
    )
    compression_fidelity_matrix = _make_probability_matrix(
        iteration_rows,
        completed_targets,
        iterations,
        "compression_fidelity",
    )

    _write_csv(output_dir / "target_iteration_metrics.csv", iteration_rows)
    _write_csv(output_dir / "target_summary.csv", target_summary)
    _write_csv(output_dir / "iteration_summary.csv", iteration_summary)
    _write_csv(output_dir / "layer_metrics.csv", layer_rows)
    _write_csv(output_dir / "site_metrics.csv", site_rows)

    np.save(output_dir / "target_probability_matrix.npy", probability_matrix)
    np.save(
        output_dir / "digital_target_probability_matrix.npy",
        digital_probability_matrix,
    )
    np.save(
        output_dir / "state_fidelity_matrix.npy",
        state_fidelity_matrix,
    )
    np.save(
        output_dir / "compression_fidelity_matrix.npy",
        compression_fidelity_matrix,
    )

    summary_figure = output_dir / "grover_evaluation_summary.png"
    heatmap_figure = output_dir / "grover_target_probability_heatmap.png"
    _plot_summary(
        summary_figure,
        iteration_summary,
        target_summary,
        probability_thresholds,
        state_dimension,
    )
    _plot_heatmap(
        heatmap_figure,
        probability_matrix,
        completed_targets,
        iterations,
    )

    mean_probabilities = np.asarray(
        [row["mean_target_probability"] for row in iteration_summary]
    )
    best_common_position = int(np.nanargmax(mean_probabilities))
    best_common = iteration_summary[best_common_position]
    maximum_probabilities = [
        row["maximum_target_probability"] for row in target_summary
    ]

    summary = {
        "data_directory": str(data_dir.resolve()),
        "output_directory": str(output_dir.resolve()),
        "completed_target_count": len(completed_targets),
        "completed_targets": completed_targets,
        "missing_targets": missing_targets,
        "skipped_files": skipped_files,
        "iterations": iterations,
        "best_common_iteration": best_common["iteration"],
        "best_common_mean_target_probability": best_common[
            "mean_target_probability"
        ],
        "best_common_minimum_target_probability": best_common[
            "minimum_target_probability"
        ],
        "best_common_top1_success_rate": best_common["top1_success_rate"],
        "mean_of_target_specific_maximum_probability": _finite_mean(
            maximum_probabilities
        ),
        "minimum_of_target_specific_maximum_probability": _finite_min(
            maximum_probabilities
        ),
        "mean_state_fidelity_at_best_common_iteration": best_common[
            "mean_state_fidelity"
        ],
        "mean_compression_fidelity_at_best_common_iteration": best_common[
            "mean_compression_fidelity"
        ],
        "probability_mae_at_best_common_iteration": best_common[
            "probability_mae"
        ],
        "probability_rmse_at_best_common_iteration": best_common[
            "probability_rmse"
        ],
        "analyzed_optical_layers": bool(analyze_layers),
        "summary_figure": str(summary_figure.resolve()),
        "heatmap_figure": str(heatmap_figure.resolve()),
    }
    with (output_dir / "evaluation_summary.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print("\nGrover all-target evaluation")
    print("=" * 36)
    print(
        f"Completed targets: {len(completed_targets)}/{state_dimension}"
    )
    if missing_targets:
        print("Missing targets:", missing_targets)
    print("Best common iteration:", summary["best_common_iteration"])
    print(
        "Mean target probability:",
        f"{summary['best_common_mean_target_probability']:.6f}",
    )
    print(
        "Worst-target probability:",
        f"{summary['best_common_minimum_target_probability']:.6f}",
    )
    print(
        "Top-1 success rate:",
        f"{summary['best_common_top1_success_rate']:.2%}",
    )
    print(
        "Mean full-state fidelity:",
        f"{summary['mean_state_fidelity_at_best_common_iteration']:.6f}",
    )
    print(
        "Mean SVD compression fidelity:",
        f"{summary['mean_compression_fidelity_at_best_common_iteration']:.6f}",
    )
    print(
        "Target-probability MAE / RMSE:",
        f"{summary['probability_mae_at_best_common_iteration']:.6f} / "
        f"{summary['probability_rmse_at_best_common_iteration']:.6f}",
    )
    print("Saved evaluation to:", output_dir.resolve())
    return summary


def _parse_arguments():
    parser = argparse.ArgumentParser(
        description="Evaluate a completed all-target POTMM Grover scan."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing target_NNN.h5 files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Evaluation output directory (default: DATA_DIR/evaluation).",
    )
    parser.add_argument(
        "--skip-layers",
        action="store_true",
        help="Skip per-layer and per-site optical contraction evaluation.",
    )
    return parser.parse_args()


def main():
    arguments = _parse_arguments()
    evaluate_grover_scan(
        data_dir=arguments.data_dir,
        output_dir=arguments.output_dir,
        analyze_layers=not arguments.skip_layers,
    )


if __name__ == "__main__":
    main()
