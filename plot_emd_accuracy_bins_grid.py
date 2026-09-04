"""Create a compact paper grid from completed EMD distance-range bins.

The default layout has three model rows and four dataset columns. Bars show the
median absolute validation-accuracy gap; upper whiskers end at the 90th
percentile. This script only reads existing ``*_bin_summary.csv`` files.
"""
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
DEFAULT_RESULTS_DIR = HERE / "results" / "emd_accuracy_distance_bins"
DEFAULT_DATASETS = ("madelon", "vehicle", "christine", "arrhytmia")
DEFAULT_MODELS = ("logreg", "rf", "torch_nn2_relu100")
BIN_LABELS = ("0.0–0.1", "0.1–0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–1.0")

DATASET_LABELS = {
    "madelon": "Madelon",
    "vehicle": "Vehicle",
    "christine": "Christine",
    "arrhytmia": "Arrhythmia"
}
MODEL_LABELS = {
    "logreg": "LR",
    "rf": "RF",
    "torch_nn2_relu100": "NN",
}

BAR_COLOR = "#4C72B0"
WHISKER_COLOR = "#2F2F2F"
FONT_SIZE = 25
X_LABEL_OFFSET = 0.02


def _summary_path(results_dir: Path, dataset: str, model: str) -> Path:
    return results_dir / f"{dataset}_{model}_emd_accuracy_bins_bin_summary.csv"


def load_summaries(results_dir, datasets, models):
    summaries = {}
    missing_files = []
    required_columns = {
        "emd_distance_range_bin",
        "median_absolute_validation_accuracy_gap",
        "p90_absolute_validation_accuracy_gap",
    }

    for model in models:
        for dataset in datasets:
            path = _summary_path(results_dir, dataset, model)
            if not path.exists():
                missing_files.append(path)
                continue

            table = pd.read_csv(path)
            missing_columns = required_columns.difference(table.columns)
            if missing_columns:
                raise ValueError(f"{path} is missing columns: {sorted(missing_columns)}")
            if len(table) != len(BIN_LABELS):
                raise ValueError(
                    f"Expected {len(BIN_LABELS)} distance-range bins in {path}, "
                    f"found {len(table)}"
                )
            summaries[(model, dataset)] = table

    if missing_files:
        formatted = "\n".join(f"  - {path}" for path in missing_files)
        raise FileNotFoundError(f"Missing completed bin-summary files:\n{formatted}")
    return summaries


def _panel_values(table):
    medians = table["median_absolute_validation_accuracy_gap"].to_numpy(dtype=float)
    p90 = table["p90_absolute_validation_accuracy_gap"].to_numpy(dtype=float)
    upper_error = np.maximum(p90 - medians, 0.0)
    return medians, upper_error


def plot_grid(summaries, datasets, models, output_dir, output_stem, shared_y=False):
    # Three model rows by four dataset columns is compact and reads naturally:
    # columns compare datasets and rows compare downstream models.
    n_rows = len(models)
    n_columns = len(datasets)
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(15.8, 7.2),
        sharex=True,
        sharey=False,
        squeeze=False,
    )
    x = np.arange(len(BIN_LABELS))

    row_y_limits = {}
    if shared_y:
        for model in models:
            row_max = max(
                float(
                    summaries[(model, dataset)][
                        "p90_absolute_validation_accuracy_gap"
                    ].max()
                )
                for dataset in datasets
            )
            row_y_limits[model] = (0.0, row_max * 1.18 if row_max > 0 else 1.0)

    for row, model in enumerate(models):
        for column, dataset in enumerate(datasets):
            ax = axes[row, column]
            medians, upper_error = _panel_values(summaries[(model, dataset)])

            ax.bar(
                x,
                medians,
                width=0.72,
                color=BAR_COLOR,
                edgecolor="black",
                linewidth=0.45,
                alpha=0.90,
                zorder=2,
            )
            ax.errorbar(
                x,
                medians,
                yerr=np.vstack([np.zeros_like(upper_error), upper_error]),
                fmt="none",
                ecolor=WHISKER_COLOR,
                elinewidth=1.35,
                capsize=3.5,
                capthick=1.2,
                zorder=3,
            )
            p90_values = medians + upper_error
            if not shared_y:
                finite_p90 = p90_values[np.isfinite(p90_values)]
                panel_max = float(np.max(finite_p90)) if len(finite_p90) else 0.0
                ax.set_ylim(0.0, panel_max * 1.18 if panel_max > 0 else 1.0)
            label_offset = ax.get_ylim()[1] * 0.012
            # for bar_x, median, p90 in zip(x, medians, p90_values):
            #     ax.text(
            #         bar_x,
            #         median * 0.5 if median > 0 else label_offset,
            #         f"{median:.2f}",
            #         ha="center",
            #         va="center",
            #         fontsize=10,
            #         color="black",
            #         clip_on=False,
            #         zorder=4,
            #     )
            #     ax.text(
            #         bar_x,
            #         p90 + 1.5 * label_offset,
            #         f"{p90:.2f}",
            #         ha="center",
            #         va="bottom",
            #         fontsize=10,
            #         color="black",
            #         clip_on=False,
            #         zorder=4,
            #     )

            if row == 0:
                ax.set_title(
                    DATASET_LABELS.get(dataset, dataset),
                    fontsize=FONT_SIZE ,
                    pad=7,
                )
            if column == 0:
                ax.text(
                    -0.36,
                    0.5,
                    MODEL_LABELS.get(model, model),
                    transform=ax.transAxes,
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=FONT_SIZE ,
                    # fontweight="semibold",
                )

            ax.set_xlim(-0.60, len(BIN_LABELS) - 0.40)
            if shared_y:
                ax.set_ylim(*row_y_limits[model])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            ax.tick_params(
                axis="y",
                labelsize=FONT_SIZE - 1,
                left=True,
                labelleft=True,
            )
            ax.tick_params(axis="x", length=0)
            ax.grid(
                axis="y",
                linestyle="--",
                linewidth=0.65,
                alpha=0.55,
                zorder=0,
            )
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            if row == n_rows - 1:
                ax.set_xticks(x - X_LABEL_OFFSET)
                ax.set_xticklabels(
                    BIN_LABELS,
                    rotation=45,
                    ha="right",
                    rotation_mode="anchor",
                    fontsize=FONT_SIZE - 2,
                )
            else:
                ax.set_xticks(x)
                ax.set_xticklabels([])

    fig.supxlabel("Normalized Pairwise Sliced-EMD Distance", fontsize=FONT_SIZE , y=-0.06)
    fig.supylabel(
        "Absolute Validation Accuracy Gap",
        fontsize=FONT_SIZE ,
        x=0.01,
    )
    fig.subplots_adjust(
        left=0.105,
        right=0.992,
        bottom=0.135,
        top=0.96,
        wspace=0.35,
        hspace=0.16,
    )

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
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument(
        "--output-stem",
        default="emd_accuracy",
    )
    parser.add_argument(
        "--shared-y-by-row",
        action="store_true",
        help="Optionally use one shared y-axis range for all datasets in each model row.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    summaries = load_summaries(args.results_dir, args.datasets, args.models)
    pdf_path, png_path = plot_grid(
        summaries,
        args.datasets,
        args.models,
        args.output_dir,
        args.output_stem,
        shared_y=args.shared_y_by_row,
    )
    print(f"Wrote {pdf_path}")
    print(f"Wrote {png_path}")


if __name__ == "__main__":
    main()
