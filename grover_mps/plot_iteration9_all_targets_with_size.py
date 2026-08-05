"""Create four Grover all-target figures from saved simulation results.

Figure 1
    Blue bars: probabilities of the correct marked states from POTMM.
    Red points: largest probabilities among the other 127 unmarked states.
    Black dashed curve: marked-state probabilities from the saved standard
    bond-2 MPS Grover reference at ``DISPLAY_ITERATION`` (default: 9).

Figure 2
    Mean full-state fidelity between POTMM and the standard bond-2 MPS Grover
    reference across all targets at each iteration. Error bars show one
    population standard deviation across targets (mean +/- 1 s.d.). The
    plotted range is iteration 1 through ``MAX_ITERATION`` (default: 12).

Figure 3
    Mean marked-state probability across all targets at each iteration.
    POTMM error bars show one population standard deviation across targets;
    the saved standard bond-2 MPS Grover result is plotted for comparison.

Figure 4
    Mean marked-state probability for the 3--6-qubit all-target size scans at
    the standard rounded Grover-optimal iteration for each system size. Error
    bars show one population standard deviation across all targets, and the
    overlaid points show the individual target probabilities.

The script reads only the small state/probability datasets from each HDF5
file.  It does not load optical-field ROI data.  The standard bond-2 reference
does not need to be rerun: it was saved as ``digital_reference_state`` during
    the original capture and later iteration extensions.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Parameters for direct execution in PyCharm
# ---------------------------------------------------------------------------
DATA_DIR = Path("grover_all_targets_q0351")
SIZE_SCALING_DIR = Path("grover_size_scaling_n3_n6")
DISPLAY_ITERATION = 9
MAX_ITERATION = 12
STANDARD_BASELINE_ITERATION = 8
OUTPUT_DIR = DATA_DIR / "evaluation"
SHOW_FIGURE = True

TARGET_COLOR = "#3B75AF"
FAILURE_COLOR = "#E07A5F"
COMPETITOR_COLOR = "#C43C39"
REFERENCE_COLOR = "#222222"
FIDELITY_COLOR = "#7656A5"
RANDOM_COLOR = "#777777"


def _state_fidelity(first, second, eps=1e-12):
    first = np.asarray(first).reshape(-1).astype(np.complex128, copy=False)
    second = np.asarray(second).reshape(-1).astype(np.complex128, copy=False)
    first_norm = np.linalg.norm(first)
    second_norm = np.linalg.norm(second)
    if first_norm <= eps or second_norm <= eps:
        return np.nan
    overlap = np.vdot(first, second)
    value = abs(overlap) ** 2 / (first_norm**2 * second_norm**2)
    return float(np.clip(value.real, 0.0, 1.0))


def _read_group_fidelity(iteration_group, path, group_name):
    for dataset_name in ("state", "digital_reference_state"):
        if dataset_name not in iteration_group:
            raise RuntimeError(
                f"{group_name}/{dataset_name} is missing from {path.name}."
            )

    optical_state = np.asarray(iteration_group["state"][:]).reshape(-1)
    digital_state = np.asarray(
        iteration_group["digital_reference_state"][:]
    ).reshape(-1)
    if optical_state.size != digital_state.size:
        raise RuntimeError(
            f"Optical/digital state size mismatch in "
            f"{path.name}/{group_name}."
        )

    state_fidelity = _state_fidelity(optical_state, digital_state)
    stored_fidelity = float(
        iteration_group.attrs.get("state_fidelity", state_fidelity)
    )
    if not np.isclose(
        state_fidelity,
        stored_fidelity,
        rtol=1e-5,
        atol=1e-7,
    ):
        raise RuntimeError(
            f"Recomputed fidelity does not match the saved value in "
            f"{path.name}/{group_name}."
        )
    return state_fidelity


def _read_iteration_results(
    data_dir,
    display_iteration,
    max_iteration,
):
    rows = []
    fidelity_rows = []
    group_name = f"iteration_{display_iteration:02d}"

    for path in sorted(data_dir.glob("target_[0-9][0-9][0-9].h5")):
        try:
            with h5py.File(path, "r") as handle:
                if not bool(handle.attrs.get("complete", False)):
                    continue
                if group_name not in handle:
                    continue

                target = int(handle.attrs["target"])
                iteration_group = handle[group_name]
                for dataset_name in (
                    "probabilities",
                    "state",
                    "digital_reference_state",
                ):
                    if dataset_name not in iteration_group:
                        raise RuntimeError(
                            f"{group_name}/{dataset_name} is missing from "
                            f"{path.name}."
                        )

                probabilities = np.asarray(
                    iteration_group["probabilities"][:],
                    dtype=np.float64,
                ).reshape(-1)
                optical_state = np.asarray(
                    iteration_group["state"][:]
                ).reshape(-1)
                digital_state = np.asarray(
                    iteration_group["digital_reference_state"][:]
                ).reshape(-1)

                if target < 0 or target >= probabilities.size:
                    raise RuntimeError(
                        f"Invalid target {target} in {path.name}."
                    )
                if optical_state.size != probabilities.size:
                    raise RuntimeError(
                        f"Optical state/probability size mismatch in "
                        f"{path.name}."
                    )
                if digital_state.size != probabilities.size:
                    raise RuntimeError(
                        f"Digital reference size mismatch in {path.name}."
                    )
                if not np.all(np.isfinite(probabilities)):
                    raise RuntimeError(
                        f"Non-finite probabilities in {path.name}."
                    )

                digital_norm = np.linalg.norm(digital_state)
                if digital_norm <= 1e-12:
                    raise RuntimeError(
                        f"Zero-norm digital reference in {path.name}."
                    )
                digital_state = digital_state / digital_norm
                digital_probabilities = np.abs(digital_state) ** 2

                top_index = int(np.argmax(probabilities))
                target_probability = float(probabilities[target])
                digital_top_index = int(np.argmax(digital_probabilities))
                digital_target_probability = float(
                    digital_probabilities[target]
                )

                incorrect_probabilities = probabilities.copy()
                incorrect_probabilities[target] = -np.inf
                largest_incorrect_index = int(
                    np.argmax(incorrect_probabilities)
                )
                largest_incorrect_probability = float(
                    incorrect_probabilities[largest_incorrect_index]
                )

                state_fidelity = _state_fidelity(
                    optical_state,
                    digital_state,
                )
                stored_fidelity = float(
                    iteration_group.attrs.get(
                        "state_fidelity",
                        state_fidelity,
                    )
                )
                if not np.isclose(
                    state_fidelity,
                    stored_fidelity,
                    rtol=1e-5,
                    atol=1e-7,
                ):
                    raise RuntimeError(
                        f"Recomputed fidelity does not match the saved "
                        f"value in {path.name}."
                    )

                rows.append(
                    {
                        "target": target,
                        "target_bits": f"{target:07b}",
                        "target_probability": target_probability,
                        "digital_bond2_target_probability": (
                            digital_target_probability
                        ),
                        "largest_incorrect_index": (
                            largest_incorrect_index
                        ),
                        "largest_incorrect_probability": (
                            largest_incorrect_probability
                        ),
                        "probability_margin": (
                            target_probability
                            - largest_incorrect_probability
                        ),
                        "top_index": top_index,
                        "target_is_top": top_index == target,
                        "digital_bond2_top_index": digital_top_index,
                        "digital_bond2_target_is_top": (
                            digital_top_index == target
                        ),
                        "full_state_fidelity": state_fidelity,
                        "probability_sum": float(probabilities.sum()),
                        "digital_probability_sum": float(
                            digital_probabilities.sum()
                        ),
                        "file": path.name,
                    }
                )

                for current_iteration in range(1, max_iteration + 1):
                    current_group_name = (
                        f"iteration_{current_iteration:02d}"
                    )
                    if current_group_name not in handle:
                        raise RuntimeError(
                            f"{current_group_name} is missing from "
                            f"{path.name}."
                        )
                    current_group = handle[current_group_name]
                    current_fidelity = _read_group_fidelity(
                        current_group,
                        path,
                        current_group_name,
                    )
                    if "probabilities" not in current_group:
                        raise RuntimeError(
                            f"{current_group_name}/probabilities is missing "
                            f"from {path.name}."
                        )
                    current_probabilities = np.asarray(
                        current_group["probabilities"][:],
                        dtype=np.float64,
                    ).reshape(-1)
                    current_digital_state = np.asarray(
                        current_group["digital_reference_state"][:]
                    ).reshape(-1)
                    if target >= current_probabilities.size:
                        raise RuntimeError(
                            f"Invalid target {target} in "
                            f"{path.name}/{current_group_name}."
                        )
                    if current_digital_state.size != (
                        current_probabilities.size
                    ):
                        raise RuntimeError(
                            f"Digital reference/probability size mismatch "
                            f"in {path.name}/{current_group_name}."
                        )
                    if not np.all(np.isfinite(current_probabilities)):
                        raise RuntimeError(
                            f"Non-finite probabilities in "
                            f"{path.name}/{current_group_name}."
                        )
                    current_digital_norm = np.linalg.norm(
                        current_digital_state
                    )
                    if current_digital_norm <= 1e-12:
                        raise RuntimeError(
                            f"Zero-norm digital reference in "
                            f"{path.name}/{current_group_name}."
                        )
                    current_digital_probabilities = np.abs(
                        current_digital_state / current_digital_norm
                    ) ** 2
                    fidelity_rows.append(
                        {
                            "target": target,
                            "iteration": current_iteration,
                            "full_state_fidelity": current_fidelity,
                            "target_probability": float(
                                current_probabilities[target]
                            ),
                            "digital_bond2_target_probability": float(
                                current_digital_probabilities[target]
                            ),
                        }
                    )
        except OSError as error:
            print(f"Skipping unreadable file {path.name}: {error}")

    if not rows:
        raise RuntimeError(
            f"No completed iteration-{display_iteration} results were "
            f"found in "
            f"{data_dir.resolve()}."
        )

    rows.sort(key=lambda row: row["target"])
    targets = [row["target"] for row in rows]
    if len(set(targets)) != len(targets):
        raise RuntimeError("Duplicate target indices were found.")
    fidelity_rows.sort(
        key=lambda row: (row["iteration"], row["target"])
    )
    return rows, fidelity_rows


def _standard_grover_iteration(num_qubits):
    dimension = 2**num_qubits
    theta = math.asin(1.0 / math.sqrt(dimension))
    return int(round(math.pi / (4.0 * theta) - 0.5))


def _read_size_scaling_standard_iterations(size_scaling_dir):
    """Read each 3--6-qubit result at its standard Grover optimum."""

    size_scaling_dir = Path(size_scaling_dir)
    summary_path = size_scaling_dir / "iteration_summary.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(
            "Size-scaling iteration summary was not found: "
            f"{summary_path.resolve()}"
        )

    required_columns = {
        "num_qubits",
        "completed_targets",
        "expected_targets",
        "iteration",
        "optical_probability_mean",
        "optical_probability_std",
        "optical_probability_min",
        "optical_probability_max",
        "top1_rate",
    }
    rows_by_size = {}
    with summary_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise RuntimeError(f"CSV header is missing from {summary_path}.")
        missing = required_columns.difference(reader.fieldnames)
        if missing:
            raise RuntimeError(
                f"Missing columns in {summary_path.name}: {sorted(missing)}"
            )

        for row in reader:
            num_qubits = int(row["num_qubits"])
            if num_qubits not in (3, 4, 5, 6):
                continue
            completed_targets = int(row["completed_targets"])
            expected_targets = int(row["expected_targets"])
            if completed_targets != expected_targets:
                raise RuntimeError(
                    f"The n={num_qubits} size scan is incomplete: "
                    f"{completed_targets}/{expected_targets} targets."
                )
            parsed = {
                "num_qubits": num_qubits,
                "target_count": completed_targets,
                "iteration": int(row["iteration"]),
                "mean_probability": float(
                    row["optical_probability_mean"]
                ),
                "probability_std": float(
                    row["optical_probability_std"]
                ),
                "probability_min": float(
                    row["optical_probability_min"]
                ),
                "probability_max": float(
                    row["optical_probability_max"]
                ),
                "top1_rate": float(row["top1_rate"]),
            }
            numeric_values = np.asarray(
                [
                    parsed["mean_probability"],
                    parsed["probability_std"],
                    parsed["probability_min"],
                    parsed["probability_max"],
                    parsed["top1_rate"],
                ],
                dtype=np.float64,
            )
            if not np.all(np.isfinite(numeric_values)):
                raise RuntimeError(
                    f"Non-finite size-scaling metric for n={num_qubits}."
                )
            rows_by_size.setdefault(num_qubits, []).append(parsed)

    missing_sizes = [
        num_qubits
        for num_qubits in (3, 4, 5, 6)
        if num_qubits not in rows_by_size
    ]
    if missing_sizes:
        raise RuntimeError(
            "Missing completed size-scaling results for qubit counts: "
            f"{missing_sizes}."
        )

    selected_rows = []
    for num_qubits in (3, 4, 5, 6):
        rows = rows_by_size[num_qubits]
        standard_iteration = _standard_grover_iteration(num_qubits)
        matches = [
            row for row in rows if row["iteration"] == standard_iteration
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected exactly one n={num_qubits}, iteration="
                f"{standard_iteration} row; found {len(matches)}."
            )
        selected = dict(matches[0])
        selected["standard_iteration"] = selected.pop("iteration")
        selected_rows.append(selected)
    return selected_rows, summary_path


def _read_size_scaling_target_samples(size_scaling_dir, selected_rows):
    """Read per-target probabilities at each standard Grover iteration."""

    metrics_path = Path(size_scaling_dir) / "target_iteration_metrics.csv"
    if not metrics_path.is_file():
        raise FileNotFoundError(
            "Size-scaling target metrics were not found: "
            f"{metrics_path.resolve()}"
        )

    standard_iteration_by_size = {
        int(row["num_qubits"]): int(row["standard_iteration"])
        for row in selected_rows
    }
    samples = {num_qubits: [] for num_qubits in standard_iteration_by_size}
    required_columns = {
        "num_qubits",
        "target",
        "iteration",
        "optical_target_probability",
    }

    with metrics_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise RuntimeError(f"CSV header is missing from {metrics_path}.")
        missing = required_columns.difference(reader.fieldnames)
        if missing:
            raise RuntimeError(
                f"Missing columns in {metrics_path.name}: {sorted(missing)}"
            )

        for row in reader:
            num_qubits = int(row["num_qubits"])
            if num_qubits not in standard_iteration_by_size:
                continue
            if int(row["iteration"]) != standard_iteration_by_size[num_qubits]:
                continue
            samples[num_qubits].append(
                (
                    int(row["target"]),
                    float(row["optical_target_probability"]),
                )
            )

    probability_samples = {}
    summary_by_size = {
        int(row["num_qubits"]): row for row in selected_rows
    }
    for num_qubits, target_probability_pairs in samples.items():
        target_probability_pairs.sort(key=lambda item: item[0])
        targets = [item[0] for item in target_probability_pairs]
        expected_targets = list(range(2**num_qubits))
        if targets != expected_targets:
            raise RuntimeError(
                f"Expected targets 0--{2**num_qubits - 1} for n={num_qubits} "
                f"at iteration {standard_iteration_by_size[num_qubits]}."
            )

        values = np.asarray(
            [item[1] for item in target_probability_pairs],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(values)):
            raise RuntimeError(
                f"Non-finite target probability found for n={num_qubits}."
            )

        summary = summary_by_size[num_qubits]
        if not np.isclose(values.mean(), summary["mean_probability"], atol=1e-10):
            raise RuntimeError(
                f"Per-target mean does not match iteration_summary.csv for "
                f"n={num_qubits}."
            )
        if not np.isclose(
            values.std(ddof=0), summary["probability_std"], atol=1e-10
        ):
            raise RuntimeError(
                f"Per-target standard deviation does not match "
                f"iteration_summary.csv for n={num_qubits}."
            )
        probability_samples[num_qubits] = values

    return probability_samples, metrics_path


def plot_iteration_targets(
    data_dir=DATA_DIR,
    *,
    display_iteration=DISPLAY_ITERATION,
    max_iteration=MAX_ITERATION,
    size_scaling_dir=SIZE_SCALING_DIR,
    output_dir=None,
    show_figure=SHOW_FIGURE,
):
    """Create separate final-probability, fidelity, and progression figures."""

    if not 1 <= display_iteration <= max_iteration:
        raise ValueError(
            "Require 1 <= display_iteration <= max_iteration."
        )
    if not 1 <= STANDARD_BASELINE_ITERATION <= max_iteration:
        raise ValueError(
            "STANDARD_BASELINE_ITERATION must be included in the "
            "plotted iteration range."
        )

    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Data directory was not found: {data_dir.resolve()}"
        )
    if output_dir is None:
        output_dir = data_dir / "evaluation"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    size_standard_rows, size_summary_source = (
        _read_size_scaling_standard_iterations(size_scaling_dir)
    )
    size_probability_samples, size_metrics_source = (
        _read_size_scaling_target_samples(
            size_scaling_dir,
            size_standard_rows,
        )
    )

    rows, fidelity_rows = _read_iteration_results(
        data_dir,
        display_iteration,
        max_iteration,
    )
    targets = np.asarray([row["target"] for row in rows], dtype=int)
    target_probabilities = np.asarray(
        [row["target_probability"] for row in rows],
        dtype=np.float64,
    )
    digital_target_probabilities = np.asarray(
        [row["digital_bond2_target_probability"] for row in rows],
        dtype=np.float64,
    )
    largest_incorrect_probabilities = np.asarray(
        [row["largest_incorrect_probability"] for row in rows],
        dtype=np.float64,
    )
    target_to_row = {
        target: row_index for row_index, target in enumerate(targets)
    }
    fidelity_matrix = np.full(
        (len(targets), max_iteration),
        np.nan,
        dtype=np.float64,
    )
    probability_matrix = np.full_like(fidelity_matrix, np.nan)
    digital_probability_matrix = np.full_like(fidelity_matrix, np.nan)
    for fidelity_row in fidelity_rows:
        target_row = target_to_row[fidelity_row["target"]]
        iteration_column = fidelity_row["iteration"] - 1
        fidelity_matrix[target_row, iteration_column] = (
            fidelity_row["full_state_fidelity"]
        )
        probability_matrix[target_row, iteration_column] = (
            fidelity_row["target_probability"]
        )
        digital_probability_matrix[target_row, iteration_column] = (
            fidelity_row["digital_bond2_target_probability"]
        )
    if not (
        np.all(np.isfinite(fidelity_matrix))
        and np.all(np.isfinite(probability_matrix))
        and np.all(np.isfinite(digital_probability_matrix))
    ):
        raise RuntimeError(
            "Some target/iteration metrics are missing."
        )

    fidelity_iterations = np.arange(1, max_iteration + 1, dtype=int)
    fidelity_means = fidelity_matrix.mean(axis=0)
    fidelity_stds = fidelity_matrix.std(axis=0, ddof=0)
    fidelity_medians = np.median(fidelity_matrix, axis=0)
    fidelity_minima = fidelity_matrix.min(axis=0)
    fidelity_maxima = fidelity_matrix.max(axis=0)
    state_fidelities = fidelity_matrix[:, display_iteration - 1]
    probability_means = probability_matrix.mean(axis=0)
    probability_stds = probability_matrix.std(axis=0, ddof=0)
    probability_medians = np.median(probability_matrix, axis=0)
    probability_minima = probability_matrix.min(axis=0)
    probability_maxima = probability_matrix.max(axis=0)
    digital_probability_means = digital_probability_matrix.mean(axis=0)
    digital_probability_stds = digital_probability_matrix.std(
        axis=0,
        ddof=0,
    )
    standard_baseline_probability = float(
        digital_probability_means[STANDARD_BASELINE_ITERATION - 1]
    )
    display_mean_probability = float(target_probabilities.mean())

    target_is_top = np.asarray(
        [row["target_is_top"] for row in rows],
        dtype=bool,
    )
    margins = target_probabilities - largest_incorrect_probabilities
    top1_count = int(target_is_top.sum())

    bar_colors = np.where(
        target_is_top,
        TARGET_COLOR,
        FAILURE_COLOR,
    )

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 10,
            "axes.linewidth": 1.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
        }
    )

    probability_figure, probability_axis = plt.subplots(
        figsize=(15.0, 4.5)
    )

    probability_axis.bar(
        targets,
        target_probabilities,
        width=0.82,
        color=bar_colors,
        linewidth=0,
        label="POTMM marked-state probability",
        zorder=2,
    )
    probability_axis.scatter(
        targets,
        largest_incorrect_probabilities,
        s=13,
        marker="o",
        facecolor=COMPETITOR_COLOR,
        edgecolor="white",
        linewidth=0.25,
        label="Largest POTMM unmarked-state probability",
        zorder=4,
    )
    probability_axis.axhline(
        standard_baseline_probability,
        color=REFERENCE_COLOR,
        linewidth=1.2,
        linestyle="-.",
        label=(
            f"Standard bond-2 MPS mean at iteration "
            f"{STANDARD_BASELINE_ITERATION} "
            f"({standard_baseline_probability:.3f})"
        ),
        zorder=3,
    )
    probability_axis.axhline(
        display_mean_probability,
        color=TARGET_COLOR,
        linewidth=1.25,
        linestyle="--",
        label=(
            f"POTMM mean at iteration {display_iteration} "
            f"({display_mean_probability:.3f})"
        ),
        zorder=3,
    )
    probability_axis.axhline(
        1.0 / 128.0,
        color=RANDOM_COLOR,
        linewidth=0.9,
        linestyle=":",
        label="Uniform probability (1/128)",
        zorder=1,
    )
    probability_axis.set_title(
        "Marked-state identification at Grover iteration "
        f"{display_iteration}  "
        f"(top-1: {top1_count}/{len(rows)})",
        loc="left",
        pad=8,
    )
    probability_axis.set_ylabel("Probability")
    probability_axis.set_xlabel("Marked-state index")
    probability_axis.set_xlim(-1.2, 128.2)
    probability_axis.set_ylim(0.0, 1.02)
    probability_axis.set_yticks(np.linspace(0, 1, 6))
    probability_axis.grid(
        axis="y",
        color="#D0D0D0",
        linewidth=0.6,
        alpha=0.65,
    )
    probability_axis.spines["top"].set_visible(False)
    probability_axis.spines["right"].set_visible(False)
    major_target_ticks = list(range(0, 128, 16)) + [127]
    probability_axis.set_xticks(major_target_ticks)
    probability_axis.set_xticklabels(
        [str(value) for value in major_target_ticks]
    )
    probability_axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.56, 0.99),
        ncol=3,
        frameon=False,
        fontsize=8.4,
    )
    probability_figure.tight_layout()

    fidelity_figure, fidelity_axis = plt.subplots(
        figsize=(8.4, 4.8)
    )
    fidelity_axis.bar(
        fidelity_iterations,
        fidelity_means,
        yerr=fidelity_stds,
        width=0.68,
        color=FIDELITY_COLOR,
        linewidth=0,
        alpha=0.92,
        label="Mean fidelity across targets",
        error_kw={
            "ecolor": "#333333",
            "elinewidth": 1.0,
            "capsize": 3.0,
            "capthick": 1.0,
        },
        zorder=2,
    )
    fidelity_axis.axhline(
        1.0,
        color=REFERENCE_COLOR,
        linewidth=1.0,
        linestyle=":",
        label="Perfect agreement",
        zorder=1,
    )
    fidelity_axis.set_title(
        "Mean full-state fidelity across "
        f"{len(rows)} targets (error bars: +/- 1 s.d.)",
        loc="left",
        pad=6,
    )
    fidelity_axis.set_xlabel("Grover iteration")
    fidelity_axis.set_ylabel("State fidelity")
    fidelity_axis.set_xlim(0.35, max_iteration + 0.65)
    fidelity_axis.set_ylim(0.0, 1.03)
    fidelity_axis.set_xticks(fidelity_iterations)
    fidelity_axis.set_yticks(np.linspace(0, 1, 6))
    fidelity_axis.grid(
        axis="y",
        color="#D0D0D0",
        linewidth=0.6,
        alpha=0.65,
    )
    fidelity_axis.spines["top"].set_visible(False)
    fidelity_axis.spines["right"].set_visible(False)
    fidelity_axis.legend(
        loc="lower left",
        ncol=2,
        frameon=False,
        fontsize=8.4,
    )
    fidelity_figure.tight_layout()

    progression_figure, progression_axis = plt.subplots(
        figsize=(8.4, 4.8)
    )
    progression_axis.errorbar(
        fidelity_iterations,
        probability_means,
        yerr=probability_stds,
        color=TARGET_COLOR,
        marker="o",
        markersize=5.0,
        linewidth=1.8,
        elinewidth=1.0,
        capsize=3.5,
        capthick=1.0,
        label="POTMM mean +/- 1 s.d.",
        zorder=3,
    )
    progression_axis.plot(
        fidelity_iterations,
        digital_probability_means,
        color=REFERENCE_COLOR,
        marker="s",
        markersize=4.5,
        linewidth=1.6,
        linestyle="--",
        label="Standard bond-2 MPS Grover",
        zorder=2,
    )
    progression_axis.axhline(
        1.0 / 128.0,
        color=RANDOM_COLOR,
        linewidth=0.9,
        linestyle=":",
        label="Uniform probability (1/128)",
        zorder=1,
    )
    progression_axis.axvline(
        display_iteration,
        color=FIDELITY_COLOR,
        linewidth=1.0,
        linestyle="-.",
        label=f"Selected iteration ({display_iteration})",
        zorder=1,
    )
    progression_axis.set_title(
        f"Mean marked-state probability across {len(rows)} targets",
        loc="left",
        pad=8,
    )
    progression_axis.set_xlabel("Grover iteration")
    progression_axis.set_ylabel("Marked-state probability")
    progression_axis.set_xlim(0.65, max_iteration + 0.35)
    progression_axis.set_ylim(0.0, 1.03)
    progression_axis.set_xticks(fidelity_iterations)
    progression_axis.set_yticks(np.linspace(0, 1, 6))
    progression_axis.grid(
        axis="y",
        color="#D0D0D0",
        linewidth=0.6,
        alpha=0.65,
    )
    progression_axis.spines["top"].set_visible(False)
    progression_axis.spines["right"].set_visible(False)
    progression_axis.legend(
        loc="upper left",
        frameon=False,
        fontsize=8.8,
    )
    progression_figure.tight_layout()

    size_qubits = np.asarray(
        [row["num_qubits"] for row in size_standard_rows], dtype=int
    )
    size_probability_means = np.asarray(
        [row["mean_probability"] for row in size_standard_rows],
        dtype=np.float64,
    )
    size_probability_stds = np.asarray(
        [row["probability_std"] for row in size_standard_rows],
        dtype=np.float64,
    )
    size_standard_iterations = np.asarray(
        [row["standard_iteration"] for row in size_standard_rows], dtype=int
    )

    size_figure, size_axis = plt.subplots(figsize=(6.8, 4.8))
    size_axis.bar(
        size_qubits,
        size_probability_means,
        width=0.62,
        color=TARGET_COLOR,
        linewidth=0,
        alpha=0.55,
        label="Mean probability",
        zorder=2,
    )

    # Fixed seed makes the horizontal jitter identical in every run. The
    # y-values are the actual probabilities of all 2**n marked targets.
    jitter_rng = np.random.default_rng(20260803)
    for index, num_qubits in enumerate(size_qubits):
        sample_values = size_probability_samples[int(num_qubits)]
        sample_x = num_qubits + jitter_rng.uniform(
            -0.20,
            0.20,
            size=sample_values.size,
        )
        size_axis.scatter(
            sample_x,
            sample_values,
            s=21,
            color=TARGET_COLOR,
            alpha=0.68,
            edgecolors="white",
            linewidths=0.35,
            label="Individual targets" if index == 0 else None,
            zorder=3,
        )

    size_axis.errorbar(
        size_qubits,
        size_probability_means,
        yerr=size_probability_stds,
        fmt="none",
        ecolor="#333333",
        elinewidth=1.2,
        capsize=4.0,
        capthick=1.2,
        label="Mean +/- 1 s.d.",
        zorder=4,
    )
    annotation_offset = max(
        0.025,
        0.025 * float(np.max(size_probability_means + size_probability_stds)),
    )
    for num_qubits, mean, std, standard_iteration in zip(
        size_qubits,
        size_probability_means,
        size_probability_stds,
        size_standard_iterations,
    ):
        size_axis.text(
            num_qubits,
            mean + std + annotation_offset,
            f"{mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=9.0,
            color="#333333",
        )
    size_axis.set_title(
        "Marked-state probability at the standard Grover optimum",
        loc="left",
        pad=8,
    )
    size_axis.set_xlabel("Number of qubits")
    size_axis.set_ylabel("Mean marked-state probability")
    size_axis.set_xlim(2.45, 6.55)
    size_axis.set_xticks(size_qubits)
    size_axis.set_ylim(
        0.0,
        max(
            1.02,
            float(np.max(size_probability_means + size_probability_stds))
            + 3.0 * annotation_offset,
        ),
    )
    size_axis.set_yticks(np.linspace(0, 1, 6))
    size_axis.grid(
        axis="y",
        color="#D0D0D0",
        linewidth=0.6,
        alpha=0.65,
    )
    size_axis.spines["top"].set_visible(False)
    size_axis.spines["right"].set_visible(False)
    size_axis.legend(
        loc="lower left",
        frameon=False,
        fontsize=8.8,
    )
    size_figure.tight_layout()

    probability_png_path = output_dir / (
        f"iteration_{display_iteration:02d}_target_probabilities.png"
    )
    probability_pdf_path = output_dir / (
        f"iteration_{display_iteration:02d}_target_probabilities.pdf"
    )
    fidelity_png_path = output_dir / (
        f"iteration_01_{max_iteration:02d}_fidelity.png"
    )
    fidelity_pdf_path = output_dir / (
        f"iteration_01_{max_iteration:02d}_fidelity.pdf"
    )
    progression_png_path = output_dir / (
        f"iteration_01_{max_iteration:02d}_probability_progression.png"
    )
    progression_pdf_path = output_dir / (
        f"iteration_01_{max_iteration:02d}_probability_progression.pdf"
    )
    size_png_path = output_dir / (
        "qubit_03_06_standard_iteration_probability.png"
    )
    size_pdf_path = output_dir / (
        "qubit_03_06_standard_iteration_probability.pdf"
    )
    csv_path = output_dir / (
        f"iteration_{display_iteration:02d}_plot_data.csv"
    )
    fidelity_summary_path = output_dir / (
        f"iteration_01_{max_iteration:02d}_fidelity_summary.csv"
    )
    probability_summary_path = output_dir / (
        f"iteration_01_{max_iteration:02d}_probability_summary.csv"
    )
    size_plot_data_path = output_dir / (
        "qubit_03_06_standard_iteration_probability.csv"
    )
    probability_figure.savefig(
        probability_png_path,
        dpi=600,
        bbox_inches="tight",
    )
    probability_figure.savefig(
        probability_pdf_path,
        bbox_inches="tight",
    )
    fidelity_figure.savefig(
        fidelity_png_path,
        dpi=600,
        bbox_inches="tight",
    )
    fidelity_figure.savefig(
        fidelity_pdf_path,
        bbox_inches="tight",
    )
    progression_figure.savefig(
        progression_png_path,
        dpi=600,
        bbox_inches="tight",
    )
    progression_figure.savefig(
        progression_pdf_path,
        bbox_inches="tight",
    )
    size_figure.savefig(
        size_png_path,
        dpi=600,
        bbox_inches="tight",
    )
    size_figure.savefig(
        size_pdf_path,
        bbox_inches="tight",
    )

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    fidelity_summary_rows = []
    for column, current_iteration in enumerate(fidelity_iterations):
        fidelity_summary_rows.append(
            {
                "iteration": int(current_iteration),
                "target_count": len(rows),
                "mean_fidelity": float(fidelity_means[column]),
                "std_fidelity": float(fidelity_stds[column]),
                "median_fidelity": float(fidelity_medians[column]),
                "min_fidelity": float(fidelity_minima[column]),
                "max_fidelity": float(fidelity_maxima[column]),
            }
        )
    with fidelity_summary_path.open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fidelity_summary_rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(fidelity_summary_rows)

    probability_summary_rows = []
    for column, current_iteration in enumerate(fidelity_iterations):
        probability_summary_rows.append(
            {
                "iteration": int(current_iteration),
                "target_count": len(rows),
                "potmm_mean_probability": float(
                    probability_means[column]
                ),
                "potmm_std_probability": float(
                    probability_stds[column]
                ),
                "potmm_median_probability": float(
                    probability_medians[column]
                ),
                "potmm_min_probability": float(
                    probability_minima[column]
                ),
                "potmm_max_probability": float(
                    probability_maxima[column]
                ),
                "digital_bond2_mean_probability": float(
                    digital_probability_means[column]
                ),
                "digital_bond2_std_probability": float(
                    digital_probability_stds[column]
                ),
            }
        )
    with probability_summary_path.open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=probability_summary_rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(probability_summary_rows)

    with size_plot_data_path.open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=size_standard_rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(size_standard_rows)

    print(f"Completed targets: {len(rows)}")
    print(f"Top-1 targets: {top1_count}/{len(rows)}")
    print(
        "POTMM marked-state probability, mean ± std: "
        f"{target_probabilities.mean():.6f} ± "
        f"{target_probabilities.std(ddof=0):.6f}"
    )
    print(
        "POTMM marked-state probability range: "
        f"{target_probabilities.min():.6f}–"
        f"{target_probabilities.max():.6f}"
    )
    print(
        "Minimum target-to-competitor margin: "
        f"{margins.min():.6f}"
    )
    print(
        f"Standard bond-2 MPS iteration-{display_iteration} target "
        "probability, mean ± std: "
        f"{digital_target_probabilities.mean():.6f} ± "
        f"{digital_target_probabilities.std(ddof=0):.6f}"
    )
    print(
        f"Standard iteration-{STANDARD_BASELINE_ITERATION} baseline: "
        f"{standard_baseline_probability:.6f}"
    )
    print(
        f"Iteration-{display_iteration} full-state fidelity, "
        "mean +/- std: "
        f"{state_fidelities.mean():.6f} ± "
        f"{state_fidelities.std(ddof=0):.6f}"
    )
    print("\nFull-state fidelity by iteration")
    print("iteration    mean        std")
    for summary_row in fidelity_summary_rows:
        print(
            f"{summary_row['iteration']:>9d}  "
            f"{summary_row['mean_fidelity']:.6f}  "
            f"{summary_row['std_fidelity']:.6f}"
        )
    print("\nMarked-state probability by iteration")
    print("iteration  POTMM mean  POTMM std  bond-2 mean")
    for summary_row in probability_summary_rows:
        print(
            f"{summary_row['iteration']:>9d}  "
            f"{summary_row['potmm_mean_probability']:.6f}  "
            f"{summary_row['potmm_std_probability']:.6f}  "
            f"{summary_row['digital_bond2_mean_probability']:.6f}"
        )
    print("\nProbability at the standard Grover optimum by system size")
    print("qubits  standard iteration  mean        std")
    for row in size_standard_rows:
        print(
            f"{row['num_qubits']:>6d}  "
            f"{row['standard_iteration']:>18d}  "
            f"{row['mean_probability']:.6f}  "
            f"{row['probability_std']:.6f}"
        )
    print("Saved:", probability_png_path.resolve())
    print("Saved:", probability_pdf_path.resolve())
    print("Saved:", fidelity_png_path.resolve())
    print("Saved:", fidelity_pdf_path.resolve())
    print("Saved:", progression_png_path.resolve())
    print("Saved:", progression_pdf_path.resolve())
    print("Saved:", size_png_path.resolve())
    print("Saved:", size_pdf_path.resolve())
    print("Saved:", csv_path.resolve())
    print("Saved:", fidelity_summary_path.resolve())
    print("Saved:", probability_summary_path.resolve())
    print("Saved:", size_plot_data_path.resolve())
    print("Size-scaling source:", size_summary_source.resolve())

    if show_figure:
        plt.show()
    else:
        plt.close(probability_figure)
        plt.close(fidelity_figure)
        plt.close(progression_figure)
        plt.close(size_figure)

    return {
        "display_iteration": display_iteration,
        "max_iteration": max_iteration,
        "standard_baseline_iteration": STANDARD_BASELINE_ITERATION,
        "standard_baseline_probability": standard_baseline_probability,
        "display_mean_probability": display_mean_probability,
        "rows": rows,
        "target_probabilities": target_probabilities,
        "largest_incorrect_probabilities": (
            largest_incorrect_probabilities
        ),
        "digital_target_probabilities": digital_target_probabilities,
        "state_fidelities": state_fidelities,
        "fidelity_matrix": fidelity_matrix,
        "fidelity_means": fidelity_means,
        "fidelity_stds": fidelity_stds,
        "probability_matrix": probability_matrix,
        "probability_means": probability_means,
        "probability_stds": probability_stds,
        "digital_probability_means": digital_probability_means,
        "digital_probability_stds": digital_probability_stds,
        "probability_margins": margins,
        "top1_count": top1_count,
        "probability_png_path": probability_png_path,
        "probability_pdf_path": probability_pdf_path,
        "fidelity_png_path": fidelity_png_path,
        "fidelity_pdf_path": fidelity_pdf_path,
        "progression_png_path": progression_png_path,
        "progression_pdf_path": progression_pdf_path,
        "size_standard_rows": size_standard_rows,
        "size_png_path": size_png_path,
        "size_pdf_path": size_pdf_path,
        "size_plot_data_path": size_plot_data_path,
        "csv_path": csv_path,
        "fidelity_summary_path": fidelity_summary_path,
        "probability_summary_path": probability_summary_path,
    }


def _parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Plot all-target Grover probabilities, fidelities, and trends."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory containing target_NNN.h5 files.",
    )
    parser.add_argument(
        "--display-iteration",
        "--iteration",
        dest="display_iteration",
        type=int,
        default=DISPLAY_ITERATION,
        help=(
            "Iteration used for the 128-target success-probability plot "
            f"(default: {DISPLAY_ITERATION})."
        ),
    )
    parser.add_argument(
        "--max-iteration",
        type=int,
        default=MAX_ITERATION,
        help=(
            "Last iteration included in probability/fidelity trends "
            "(default: 12)."
        ),
    )
    parser.add_argument(
        "--size-scaling-dir",
        type=Path,
        default=SIZE_SCALING_DIR,
        help=(
            "Directory containing the 3--6-qubit iteration_summary.csv."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: DATA_DIR/evaluation).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save the figures without opening plot windows.",
    )
    return parser.parse_args()


def main():
    arguments = _parse_arguments()
    plot_iteration_targets(
        data_dir=arguments.data_dir,
        display_iteration=arguments.display_iteration,
        max_iteration=arguments.max_iteration,
        size_scaling_dir=arguments.size_scaling_dir,
        output_dir=arguments.output_dir,
        show_figure=not arguments.no_show,
    )


if __name__ == "__main__":
    main()
