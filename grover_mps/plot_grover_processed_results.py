"""Plot the processed 128-target Grover results without HDF5 files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_DATA_DIR = Path("grover_all_targets_q0351")
DEFAULT_DISPLAY_ITERATION = 9
DEFAULT_MAX_ITERATION = 12
STANDARD_BASELINE_ITERATION = 8

POTMM_COLOR = "#3B75AF"
REFERENCE_COLOR = "#222222"
FIDELITY_COLOR = "#7656A5"


def _load_processed_data(data_dir: Path):
    paths = {
        "probability": data_dir / "all_target_probability_curves.npy",
        "digital": data_dir / "all_digital_target_probability_curves.npy",
        "fidelity": data_dir / "all_target_fidelity_curves.npy",
        "summary": data_dir / "all_targets_summary.csv",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing processed result files: " + ", ".join(missing))

    probability = np.load(paths["probability"], allow_pickle=False).astype(
        np.float64,
        copy=False,
    )
    digital = np.load(paths["digital"], allow_pickle=False).astype(
        np.float64,
        copy=False,
    )
    fidelity = np.load(paths["fidelity"], allow_pickle=False).astype(
        np.float64,
        copy=False,
    )

    if probability.ndim != 2 or probability.shape != digital.shape:
        raise ValueError("The POTMM and digital probability arrays must have equal 2-D shapes.")
    if fidelity.shape != probability.shape:
        raise ValueError("The fidelity array must match the probability-array shape.")
    if not all(np.isfinite(array).all() for array in (probability, digital, fidelity)):
        raise ValueError("Processed arrays contain non-finite values.")

    with paths["summary"].open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    targets = np.asarray([int(row["target"]) for row in rows], dtype=int)
    expected_targets = np.arange(probability.shape[0], dtype=int)
    if not np.array_equal(targets, expected_targets):
        raise ValueError("all_targets_summary.csv is not ordered from target 0 upward.")

    final_saved = np.asarray(
        [float(row["final_target_probability"]) for row in rows],
        dtype=np.float64,
    )
    if not np.allclose(final_saved, probability[:, -1], rtol=1e-6, atol=1e-7):
        raise ValueError("Summary and probability curves are inconsistent.")

    return targets, probability, digital, fidelity


def plot_processed_results(
    data_dir=DEFAULT_DATA_DIR,
    *,
    display_iteration=DEFAULT_DISPLAY_ITERATION,
    max_iteration=DEFAULT_MAX_ITERATION,
    output_dir=None,
    show=True,
):
    data_dir = Path(data_dir)
    targets, probability, digital, fidelity = _load_processed_data(data_dir)

    available_iterations = probability.shape[1]
    if not 1 <= display_iteration <= available_iterations:
        raise ValueError(f"display_iteration must be between 1 and {available_iterations}.")
    if not 1 <= max_iteration <= available_iterations:
        raise ValueError(f"max_iteration must be between 1 and {available_iterations}.")
    if STANDARD_BASELINE_ITERATION > max_iteration:
        raise ValueError("max_iteration must include the standard iteration-8 baseline.")

    if output_dir is None:
        output_dir = data_dir / "evaluation_processed"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    probability = probability[:, :max_iteration]
    digital = digital[:, :max_iteration]
    fidelity = fidelity[:, :max_iteration]
    iterations = np.arange(1, max_iteration + 1)

    display_values = probability[:, display_iteration - 1]
    display_mean = float(display_values.mean())
    standard_baseline = float(digital[:, STANDARD_BASELINE_ITERATION - 1].mean())

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "svg.fonttype": "none",
            "axes.linewidth": 0.9,
        }
    )

    target_figure, target_axis = plt.subplots(figsize=(12.0, 4.0))
    target_axis.bar(targets, display_values, width=0.82, color=POTMM_COLOR, linewidth=0)
    target_axis.axhline(
        display_mean,
        color=POTMM_COLOR,
        linestyle="--",
        linewidth=1.3,
        label=f"POTMM mean, iteration {display_iteration}: {display_mean:.3f}",
    )
    target_axis.axhline(
        standard_baseline,
        color=REFERENCE_COLOR,
        linestyle="-.",
        linewidth=1.3,
        label=f"Standard bond-2 mean, iteration 8: {standard_baseline:.3f}",
    )
    target_axis.set(xlabel="Marked-state index", ylabel="Marked-state probability")
    target_axis.set_xlim(-1.2, probability.shape[0] + 0.2)
    target_axis.set_ylim(0.0, 1.02)
    target_axis.set_xticks(list(range(0, probability.shape[0], 16)) + [probability.shape[0] - 1])
    target_axis.grid(axis="y", color="#D0D0D0", linewidth=0.6, alpha=0.65)
    target_axis.spines[["top", "right"]].set_visible(False)
    target_axis.legend(frameon=False)
    target_figure.tight_layout()

    progression_figure, progression_axis = plt.subplots(figsize=(6.5, 4.5))
    progression_axis.errorbar(
        iterations,
        probability.mean(axis=0),
        yerr=probability.std(axis=0, ddof=0),
        color=POTMM_COLOR,
        marker="o",
        capsize=3,
        label="POTMM mean ± 1 s.d.",
    )
    progression_axis.plot(
        iterations,
        digital.mean(axis=0),
        color=REFERENCE_COLOR,
        marker="s",
        linestyle="--",
        label="Standard bond-2 MPS",
    )
    progression_axis.set(xlabel="Grover iteration", ylabel="Marked-state probability")
    progression_axis.set_xticks(iterations)
    progression_axis.set_ylim(0.0, 1.03)
    progression_axis.grid(axis="y", color="#D0D0D0", linewidth=0.6, alpha=0.65)
    progression_axis.spines[["top", "right"]].set_visible(False)
    progression_axis.legend(frameon=False)
    progression_figure.tight_layout()

    fidelity_figure, fidelity_axis = plt.subplots(figsize=(6.5, 4.5))
    fidelity_axis.errorbar(
        iterations,
        fidelity.mean(axis=0),
        yerr=fidelity.std(axis=0, ddof=0),
        color=FIDELITY_COLOR,
        marker="o",
        capsize=3,
        label="Mean ± 1 s.d.",
    )
    fidelity_axis.set(xlabel="Grover iteration", ylabel="Full-state fidelity")
    fidelity_axis.set_xticks(iterations)
    fidelity_axis.set_ylim(0.0, 1.03)
    fidelity_axis.grid(axis="y", color="#D0D0D0", linewidth=0.6, alpha=0.65)
    fidelity_axis.spines[["top", "right"]].set_visible(False)
    fidelity_axis.legend(frameon=False)
    fidelity_figure.tight_layout()

    output_paths = {
        "targets": output_dir / f"iteration_{display_iteration:02d}_targets.svg",
        "probability": output_dir / f"iteration_01_{max_iteration:02d}_probability.svg",
        "fidelity": output_dir / f"iteration_01_{max_iteration:02d}_fidelity.svg",
    }
    target_figure.savefig(output_paths["targets"], bbox_inches="tight")
    progression_figure.savefig(output_paths["probability"], bbox_inches="tight")
    fidelity_figure.savefig(output_paths["fidelity"], bbox_inches="tight")

    print(f"Targets: {probability.shape[0]}")
    print(f"Iterations: {max_iteration}")
    print(f"Iteration {display_iteration} probability: {display_mean:.6f} ± {display_values.std(ddof=0):.6f}")
    for path in output_paths.values():
        print("Saved:", path.resolve())

    if show:
        plt.show()
    else:
        plt.close(target_figure)
        plt.close(progression_figure)
        plt.close(fidelity_figure)

    return output_paths


def _parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--display-iteration", type=int, default=DEFAULT_DISPLAY_ITERATION)
    parser.add_argument("--max-iteration", type=int, default=DEFAULT_MAX_ITERATION)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


def main():
    arguments = _parse_arguments()
    plot_processed_results(
        data_dir=arguments.data_dir,
        display_iteration=arguments.display_iteration,
        max_iteration=arguments.max_iteration,
        output_dir=arguments.output_dir,
        show=not arguments.no_show,
    )


if __name__ == "__main__":
    main()
