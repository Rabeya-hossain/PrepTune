"""Create the paper figure for accuracy within sliced-EMD clusters."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = HERE / "results" / "emd_cluster_accuracy"
DEFAULT_DATASETS = ("madelon", "vehicle", "philippine")
DATASET_LABELS = {
    "madelon": "Madelon",
    "vehicle": "Vehicle",
    "philippine": "Philippine",
}
CLUSTER_COLORS = (
    "#4C72B0",
    "#DD8452",
    "#55A868",
    "#C44E52",
    "#8172B2",
)
FONT_SIZE = 23


def load_assignments(results_dir, datasets, model, clusters):
    tables = {}
    for dataset in datasets:
        path = results_dir / f"{dataset}_{model}_k{clusters}_assignments.csv"
        if not path.exists():
            raise FileNotFoundError(f"Cluster assignment file not found: {path}")
        table = pd.read_csv(path)
        required = {"pipeline_id", "cluster", "val_accuracy"}
        missing = required.difference(table.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        tables[dataset] = table.sort_values(
            ["cluster", "pipeline_id"], kind="stable"
        ).reset_index(drop=True)
    return tables


def plot_cluster_accuracy(tables, output_dir, output_stem):
    datasets = list(tables)
    cluster_ids = sorted(
        set().union(*(set(table["cluster"].astype(int)) for table in tables.values()))
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.3), constrained_layout=False)
    for ax, dataset in zip(axes, datasets):
        table = tables[dataset]
        x = np.arange(len(table))
        labels = table["cluster"].to_numpy(dtype=int)
        accuracy = table["val_accuracy"].to_numpy(dtype=float)

        for cluster in cluster_ids:
            mask = labels == cluster
            if not np.any(mask):
                continue
            ax.scatter(
                x[mask],
                accuracy[mask],
                s=70,
                alpha=0.88,
                color=CLUSTER_COLORS[cluster % len(CLUSTER_COLORS)],
                edgecolors="white",
                linewidths=0.35,
                label=f"Cluster {cluster + 1}",
                zorder=3,
            )

        changes = np.flatnonzero(labels[1:] != labels[:-1]) + 1
        for boundary in changes:
            ax.axvline(
                boundary - 0.5,
                color="0.72",
                linestyle="--",
                linewidth=0.8,
                zorder=1,
            )

        ax.set_title(DATASET_LABELS.get(dataset, dataset), fontsize=FONT_SIZE + 2, pad=9)
        ax.set_xlim(-2, max(len(table) + 1, 2))
        ax.set_xticks([])
        ax.set_xlabel(
            "Pipeline Configurations\n(Grouped by Cluster)",
            fontsize=FONT_SIZE,
            labelpad=10,
        )
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.tick_params(axis="y", labelsize=FONT_SIZE)
        ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.55, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Validation Accuracy", fontsize=FONT_SIZE, labelpad=9)

    handles = [
        plt.Line2D(
            [], [], marker="o", linestyle="none", markersize=8,
            markerfacecolor=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
            markeredgecolor="white", markeredgewidth=0.35,
            label=f"Cluster {c + 1}",
        )
        for c in cluster_ids
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=len(handles),
        frameon=False,
        fontsize=FONT_SIZE,
        handletextpad=0.35,
        columnspacing=1.15,
    )
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.10, top=0.77, wspace=0.20)

    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"{output_stem}.pdf"
    png_path = output_dir / f"{output_stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--model", default="logreg")
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument(
        "--output-stem", default="emd_cluster_accuracy_madelon_vehicle_philippine"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    tables = load_assignments(
        args.results_dir, DEFAULT_DATASETS, args.model, args.clusters
    )
    pdf_path, png_path = plot_cluster_accuracy(
        tables, args.output_dir, args.output_stem
    )
    print(f"Wrote {pdf_path}")
    print(f"Wrote {png_path}")


if __name__ == "__main__":
    main()
