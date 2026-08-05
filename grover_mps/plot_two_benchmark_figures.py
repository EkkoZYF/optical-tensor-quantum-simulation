"""Plot the two compact benchmark figures used for manuscript presentation.

Figure 1
    Dense single-contraction fidelity versus bond dimension.  Individual
    random tensors are shown as light points and the black curve is mean ± SD.

Figure 2
    Brickwork depth benchmark on one shared fidelity axis.  Grouped bars show
    digital truncation fidelity and overlaid lines show closed-loop POTMM
    fidelity.  Color consistently identifies ``chi_max`` in both encodings.

Both figures are saved independently as editable SVG files.

Default use::

    python plot_two_benchmark_figures.py

Explicit paths::

    python plot_two_benchmark_figures.py \
        --dense-dir dense_mps_bond_scaling \
        --brickwork-dir brickwork_mps_scaling \
        --output-dir benchmark_two_figures
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


# Normally only these paths need editing.
DENSE_RESULTS_DIR = Path("dense_mps_bond_scaling")
BRICKWORK_RESULTS_DIR = Path("brickwork_mps_scaling")
FIGURE_OUTPUT_DIR = Path("benchmark_two_figures")

DEFAULT_DPI = 300
DEFAULT_SHOW_TITLES = False
BRICKWORK_Y_LIMITS = (0.0, 1.02)

# Fixed, color-blind-friendly bond mapping shared by both figures.
BOND_COLORS = {
    1: "#666666",
    2: "#0072B2",
    4: "#E69F00",
    8: "#D55E00",
}


def configure_matplotlib():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.linewidth": 0.9,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 4,
            "ytick.major.size": 4,
            "lines.linewidth": 1.9,
            "lines.markersize": 5.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def read_csv(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find result file: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"Result file contains no rows: {path}")
    return rows


def require_columns(rows, required, source):
    available = set(rows[0])
    missing = [column for column in required if column not in available]
    if missing:
        raise KeyError(
            f"{source} is missing columns {missing}. "
            f"Available columns: {sorted(available)}"
        )


def as_float(row, key):
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"Column {key!r} contains a non-finite value.")
    return value


def as_int(row, key):
    return int(round(as_float(row, key)))


def load_dense_results(dense_dir):
    dense_dir = Path(dense_dir)
    summary_path = dense_dir / "bond_dimension_summary.csv"
    summary = read_csv(summary_path)
    require_columns(
        summary,
        (
            "bond_dimension",
            "completed_samples",
            "expected_samples",
            "contraction_fidelity_mean",
            "contraction_fidelity_std",
        ),
        summary_path,
    )

    sample_path = dense_dir / "sample_metrics.csv"
    samples = []
    if sample_path.is_file():
        samples = read_csv(sample_path)
        require_columns(
            samples,
            ("bond_dimension", "contraction_fidelity"),
            sample_path,
        )
    return summary, samples


def load_brickwork_results(brickwork_dir):
    summary_path = Path(brickwork_dir) / "depth_summary.csv"
    rows = read_csv(summary_path)
    require_columns(
        rows,
        (
            "max_bond",
            "depth",
            "completed_samples",
            "expected_samples",
            "truncation_fidelity_mean",
            "truncation_fidelity_std",
            "closed_loop_optical_fidelity_mean",
            "closed_loop_optical_fidelity_std",
        ),
        summary_path,
    )
    return rows


def warn_if_incomplete(rows, group_keys, label):
    incomplete = []
    for row in rows:
        completed = as_int(row, "completed_samples")
        expected = as_int(row, "expected_samples")
        if completed != expected:
            group = ", ".join(f"{key}={row[key]}" for key in group_keys)
            incomplete.append(f"{group}: {completed}/{expected}")
    if incomplete:
        print(f"Warning: {label} has incomplete groups:")
        for item in incomplete:
            print("  ", item)


def save_figure(figure, output_dir, filename, dpi):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in ("svg",):
        path = output_dir / f"{filename}.{suffix}"
        figure.savefig(
            path,
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
        )
        paths.append(path)
    return paths


def dense_y_limits(summary, samples):
    values = []
    for row in summary:
        mean = as_float(row, "contraction_fidelity_mean")
        deviation = as_float(row, "contraction_fidelity_std")
        values.extend((mean - deviation, mean + deviation))
    values.extend(as_float(row, "contraction_fidelity") for row in samples)
    minimum = min(values)
    maximum = max(values)
    span = max(maximum - minimum, 0.02)
    return max(0.0, minimum - 0.16 * span), max(
        1.002,
        maximum + 0.12 * span,
    )


def plot_dense_benchmark(
    summary,
    samples,
    *,
    output_dir,
    dpi,
    show_title,
):
    summary = sorted(summary, key=lambda row: as_int(row, "bond_dimension"))
    bonds = [as_int(row, "bond_dimension") for row in summary]
    positions = np.arange(len(bonds), dtype=np.float64)
    means = np.asarray(
        [as_float(row, "contraction_fidelity_mean") for row in summary],
        dtype=np.float64,
    )
    deviations = np.asarray(
        [as_float(row, "contraction_fidelity_std") for row in summary],
        dtype=np.float64,
    )

    figure, axis = plt.subplots(figsize=(5.2, 4.0))
    scatter_label_used = False
    for position, bond in zip(positions, bonds):
        values = np.asarray(
            [
                as_float(row, "contraction_fidelity")
                for row in samples
                if as_int(row, "bond_dimension") == bond
            ],
            dtype=np.float64,
        )
        if values.size:
            jitter = np.linspace(-0.10, 0.10, values.size)
            axis.scatter(
                position + jitter,
                values,
                s=18,
                color=BOND_COLORS.get(bond, "#777777"),
                alpha=0.30,
                edgecolors="none",
                zorder=2,
                label="Individual tensors" if not scatter_label_used else None,
            )
            scatter_label_used = True

    axis.errorbar(
        positions,
        means,
        yerr=deviations,
        color="#222222",
        marker="o",
        markerfacecolor="white",
        markeredgecolor="#222222",
        markeredgewidth=1.2,
        capsize=4,
        elinewidth=1.3,
        label="Mean ± SD",
        zorder=4,
    )
    axis.axhline(
        1.0,
        color="#555555",
        linestyle="--",
        linewidth=1.0,
        zorder=1,
    )
    axis.set_xticks(positions, [str(bond) for bond in bonds])
    axis.set_xlabel(r"Bond dimension, $\chi$")
    axis.set_ylabel("Contraction fidelity")
    axis.set_ylim(*dense_y_limits(summary, samples))
    axis.grid(axis="y", color="#D0D0D0", linewidth=0.7, alpha=0.65)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    if show_title:
        axis.set_title("Dense random MPS contraction")
    axis.legend(frameon=False, loc="lower left")
    figure.tight_layout()
    paths = save_figure(
        figure,
        output_dir,
        "dense_contraction_fidelity_vs_bond",
        dpi,
    )
    return figure, paths


def rows_for_bond(rows, bond):
    selected = [row for row in rows if as_int(row, "max_bond") == bond]
    return sorted(selected, key=lambda row: as_int(row, "depth"))


def plot_combined_brickwork_benchmark(
    rows,
    *,
    output_dir,
    dpi,
    show_title,
):
    bonds = sorted({as_int(row, "max_bond") for row in rows})
    depths = sorted({as_int(row, "depth") for row in rows})
    depth_array = np.asarray(depths, dtype=np.float64)

    # Three grouped bars occupy 66% of the distance between adjacent depths.
    group_width = 0.66
    bar_width = group_width / max(len(bonds), 1)
    offsets = (
        np.arange(len(bonds), dtype=np.float64)
        - (len(bonds) - 1) / 2.0
    ) * bar_width

    figure, axis = plt.subplots(figsize=(7.0, 4.4))

    for offset, bond in zip(offsets, bonds):
        selected = rows_for_bond(rows, bond)
        selected_depths = [as_int(row, "depth") for row in selected]
        if selected_depths != depths:
            raise RuntimeError(
                f"chi={bond} has depth values {selected_depths}, "
                f"expected {depths}."
            )
        color = BOND_COLORS.get(bond, "#777777")

        truncation_mean = np.asarray(
            [as_float(row, "truncation_fidelity_mean") for row in selected],
            dtype=np.float64,
        )
        truncation_std = np.asarray(
            [as_float(row, "truncation_fidelity_std") for row in selected],
            dtype=np.float64,
        )
        optical_mean = np.asarray(
            [
                as_float(row, "closed_loop_optical_fidelity_mean")
                for row in selected
            ],
            dtype=np.float64,
        )
        optical_std = np.asarray(
            [
                as_float(row, "closed_loop_optical_fidelity_std")
                for row in selected
            ],
            dtype=np.float64,
        )

        # Bars: digital truncation fidelity.
        axis.bar(
            depth_array + offset,
            truncation_mean,
            width=bar_width * 0.88,
            yerr=truncation_std,
            color=color,
            edgecolor=color,
            linewidth=0.8,
            alpha=0.30,
            error_kw={
                "ecolor": color,
                "elinewidth": 1.0,
                "capsize": 2.5,
                "capthick": 1.0,
            },
            zorder=2,
        )

        # Lines: closed-loop POTMM fidelity.  The line is placed at the centre
        # of each depth group so the bars remain a background comparison.
        axis.errorbar(
            depth_array,
            optical_mean,
            yerr=optical_std,
            color=color,
            marker="o",
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.3,
            capsize=3,
            elinewidth=1.1,
            linewidth=2.0,
            zorder=5,
        )

    axis.axhline(
        1.0,
        color="#555555",
        linestyle="--",
        linewidth=1.0,
        zorder=1,
    )
    axis.set_xticks(depth_array, [str(depth) for depth in depths])
    axis.set_xlim(depth_array.min() - 0.55, depth_array.max() + 0.55)
    axis.set_ylim(*BRICKWORK_Y_LIMITS)
    axis.set_xlabel("Brickwork depth")
    axis.set_ylabel("State fidelity")
    axis.grid(axis="y", color="#D0D0D0", linewidth=0.7, alpha=0.65)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    if show_title:
        axis.set_title("Brickwork truncation and closed-loop POTMM fidelity")

    # The first legend explains color; the second independently explains mark
    # type.  Both are placed above the axes so neither can hide a low-fidelity
    # curve at later depths.
    bond_handles = [
        Line2D(
            [0],
            [0],
            color=BOND_COLORS.get(bond, "#777777"),
            marker="o",
            markerfacecolor="white",
            linewidth=2.0,
            label=rf"$\chi_{{\max}}={bond}$",
        )
        for bond in bonds
    ]
    bond_legend = axis.legend(
        handles=bond_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.015),
        frameon=False,
        ncol=len(bonds),
        borderaxespad=0.0,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    axis.add_artist(bond_legend)

    metric_handles = [
        Patch(
            facecolor="#777777",
            edgecolor="#555555",
            alpha=0.30,
            label="Digital truncation",
        ),
        Line2D(
            [0],
            [0],
            color="#333333",
            marker="o",
            markerfacecolor="white",
            linewidth=2.0,
            label="Closed-loop POTMM",
        ),
    ]
    axis.legend(
        handles=metric_handles,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.015),
        frameon=False,
        ncol=2,
        borderaxespad=0.0,
        columnspacing=1.0,
        handletextpad=0.4,
    )

    figure.tight_layout()
    paths = save_figure(
        figure,
        output_dir,
        "brickwork_truncation_bars_optical_lines_vs_depth",
        dpi,
    )
    return figure, paths


def generate_two_figures(
    *,
    dense_dir=DENSE_RESULTS_DIR,
    brickwork_dir=BRICKWORK_RESULTS_DIR,
    output_dir=FIGURE_OUTPUT_DIR,
    dpi=DEFAULT_DPI,
    show_titles=DEFAULT_SHOW_TITLES,
    show=False,
):
    configure_matplotlib()
    dense_summary, dense_samples = load_dense_results(dense_dir)
    brickwork_summary = load_brickwork_results(brickwork_dir)
    warn_if_incomplete(
        dense_summary,
        ("bond_dimension",),
        "dense benchmark",
    )
    warn_if_incomplete(
        brickwork_summary,
        ("max_bond", "depth"),
        "brickwork benchmark",
    )

    figures = []
    paths = []
    figure, saved = plot_dense_benchmark(
        dense_summary,
        dense_samples,
        output_dir=output_dir,
        dpi=dpi,
        show_title=show_titles,
    )
    figures.append(figure)
    paths.extend(saved)

    figure, saved = plot_combined_brickwork_benchmark(
        brickwork_summary,
        output_dir=output_dir,
        dpi=dpi,
        show_title=show_titles,
    )
    figures.append(figure)
    paths.extend(saved)

    print("Generated two separate figures:")
    for path in paths:
        print(" ", path)

    if show:
        plt.show()
    else:
        for figure in figures:
            plt.close(figure)
    return paths


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Plot a dense contraction figure and a combined brickwork "
            "bar-plus-line figure."
        )
    )
    parser.add_argument(
        "--dense-dir",
        type=Path,
        default=DENSE_RESULTS_DIR,
        help="Directory containing bond_dimension_summary.csv.",
    )
    parser.add_argument(
        "--brickwork-dir",
        type=Path,
        default=BRICKWORK_RESULTS_DIR,
        help="Directory containing depth_summary.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=FIGURE_OUTPUT_DIR,
        help="Directory for the two editable SVG figures.",
    )
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument(
        "--titles",
        action="store_true",
        help="Add a short title above each figure.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display figures after saving them.",
    )
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    generate_two_figures(
        dense_dir=arguments.dense_dir,
        brickwork_dir=arguments.brickwork_dir,
        output_dir=arguments.output_dir,
        dpi=arguments.dpi,
        show_titles=arguments.titles,
        show=arguments.show,
    )


if __name__ == "__main__":
    main()
