"""Plot sliced EMD against absolute validation-accuracy change for a paper."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator


HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE_DIR = HERE / "results" / "emd_cluster_accuracy"
DEFAULT_OUTPUT_DIR = HERE / "results" / "emd_accuracy_correlation"
DEFAULT_DATASETS = ("madelon", "vehicle", "philippine")
DATASET_LABELS = {
    "madelon": "Madelon",
    "arrhytmia": "Arrhythmia",
    "google": "Google",
    "wine_red": "Wine Red",
    "vehicle": "Vehicle",
    "philippine": "Philippine",
}
FONT_SIZE = 19
MARKER_SIZE = 58
POINT_COLOR = "#4C72B0"


def load_results(source_dir, datasets, model, clusters):
    results = {}
    for dataset in datasets:
        stem = f"{dataset}_{model}_k{clusters}"
        assignment_path = source_dir / f"{stem}_assignments.csv"
        distance_path = source_dir / f"{stem}_distance_matrix.csv"
        if not assignment_path.exists():
            raise FileNotFoundError(f"Assignment file not found: {assignment_path}")
        if not distance_path.exists():
            raise FileNotFoundError(f"Distance matrix not found: {distance_path}")

        assignments = pd.read_csv(assignment_path)
        required = {"pipeline_id", "val_accuracy"}
        missing = required.difference(assignments.columns)
        if missing:
            raise ValueError(f"{assignment_path} is missing columns: {sorted(missing)}")

        assignments = assignments.set_index("pipeline_id")
        raw_distances = pd.read_csv(distance_path, index_col="pipeline_id")
        pipeline_ids = [int(value) for value in raw_distances.index]
        distance_matrix = raw_distances.to_numpy(dtype=float)
        accuracies = assignments.loc[pipeline_ids, "val_accuracy"].to_numpy(dtype=float)
        upper_i, upper_j = np.triu_indices(len(pipeline_ids), k=1)
        pairs = pd.DataFrame({
            "sliced_emd": distance_matrix[upper_i, upper_j],
            "absolute_accuracy_change": np.abs(
                accuracies[upper_i] - accuracies[upper_j]
            ),
        })
        results[dataset] = pairs
    return results


def plot_results(results, output_dir, output_stem):
    datasets = list(results)
    n_panels = len(datasets)
    n_columns = min(n_panels, 3)
    n_rows = math.ceil(n_panels / n_columns)
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(5.7 * n_columns, 5.1 * n_rows),
        squeeze=False,
    )
    flat_axes = axes.ravel()

    for ax, dataset in zip(flat_axes, datasets):
        pairs = results[dataset]
        x = pairs["sliced_emd"].to_numpy(dtype=float)
        y = pairs["absolute_accuracy_change"].to_numpy(dtype=float)
        max_distance = float(np.max(x)) if len(x) else 0.0
        if max_distance > 0.0:
            x = x / max_distance
        ax.scatter(
            x,
            y,
            s=MARKER_SIZE,
            alpha=0.50,
            color=POINT_COLOR,
            edgecolors="white",
            linewidths=0.30,
            rasterized=True,
            zorder=3,
        )

        ax.set_title(DATASET_LABELS.get(dataset, dataset), fontsize=FONT_SIZE + 2, pad=10)
        ax.set_xlabel("Sliced EMD", fontsize=FONT_SIZE, labelpad=8)
        ax.set_xlim(-0.025, 1.025)
        if ax is flat_axes[0]:
            ax.set_ylabel(
                "Absolute Validation\nAccuracy Change", fontsize=FONT_SIZE, labelpad=8
            )
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.tick_params(axis="both", labelsize=FONT_SIZE)
        ax.grid(linestyle="--", linewidth=0.7, alpha=0.55, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for ax in flat_axes[n_panels:]:
        ax.set_visible(False)

    fig.tight_layout(w_pad=1.4, h_pad=1.4)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"{output_stem}.pdf"
    png_path = output_dir / f"{output_stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        help="Datasets to plot; multiple datasets are placed side by side.",
    )
    parser.add_argument("--model", default="logreg")
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-stem", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    results = load_results(args.source_dir, args.datasets, args.model, args.clusters)
    output_stem = args.output_stem or (
        "emd_accuracy_correlation_" + "_".join(args.datasets) + f"_{args.model}"
    )
    pdf_path, png_path = plot_results(results, args.output_dir, output_stem)
    print(f"Wrote {pdf_path}")
    print(f"Wrote {png_path}")


if __name__ == "__main__":
    main()
