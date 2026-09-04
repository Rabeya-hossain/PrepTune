#!/usr/bin/env python3
"""Plot PrepTune accuracy across materialization budgets."""

from __future__ import annotations

import argparse
import math
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASETS = (
    "madelon", "arrhytmia", "christine", "vehicle",
    "google", "wine_red", "philippine", "diabetes130",
)
MODELS = ("lr", "rf", "nn")
DISPLAY_DATASET = {
    "madelon": "MDL",
    "arrhytmia": "ARR",
    "christine": "CHR",
    "vehicle": "VCL",
    "google": "GGL",
    "wine_red": "WNR",
    "philippine": "PLN",
    "diabetes130": "D130",
}
COLORS = (
    "#4C72B0", "#55A868", "#8172B2", "#937860",
    "#DA8BC3", "#7F7F7F", "#CCB974", "#64B5CD",
)
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
RESULT_PATTERN = re.compile(
    r"^(?P<dataset>.+)_guideducb_summary_m(?P<budget>\d+)_"
    r"(?P<model>lr|rf|nn)\.txt$"
)


def read_test_accuracy(path: Path) -> float | None:
    text = path.read_text(encoding="utf-8")
    section_match = re.search(
        r"(?ms)^Metric \d+: accuracy\s*$"
        r"(?P<section>.*?)(?=^Metric \d+:|\Z)",
        text,
    )
    if section_match is None:
        raise ValueError("no accuracy section")
    section = section_match.group("section")
    evaluations = re.search(r"(?m)^Evaluations:\s*(\d+)\s*$", section)
    if evaluations is not None and int(evaluations.group(1)) == 0:
        return None
    score = re.search(
        r"(?m)^Best test score \(accuracy\):\s*"
        r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*$",
        section,
    )
    if score is None:
        raise ValueError("no best test accuracy")
    return float(score.group(1))


def load_results(results_dir: Path, datasets: list[str]):
    values = {}
    for path in sorted(results_dir.glob("*_guideducb_summary_m*_*.txt")):
        match = RESULT_PATTERN.fullmatch(path.name)
        if match is None or match.group("dataset") not in datasets:
            continue
        try:
            score = read_test_accuracy(path)
        except ValueError as exc:
            warnings.warn(f"Skipping {path}: {exc}")
            continue
        if score is not None:
            values[(match.group("dataset"), match.group("model"), int(match.group("budget")))] = score
    budgets = sorted({budget for _, _, budget in values})
    if not budgets:
        raise FileNotFoundError(f"No materialization results found in {results_dir}")
    return budgets, values


def plot(args: argparse.Namespace) -> tuple[Path, Path]:
    budgets, values = load_results(args.results_dir, args.datasets)
    fig, axes = plt.subplots(1, 3, figsize=(5.45, 1.95), sharey=True)

    for ax, model in zip(axes, MODELS):
        for index, dataset in enumerate(args.datasets):
            scores = [values.get((dataset, model, budget), math.nan) for budget in budgets]
            ax.plot(
                budgets, scores,
                color=COLORS[index % len(COLORS)],
                marker=MARKERS[index % len(MARKERS)],
                linewidth=1.15, markersize=3.1, markeredgewidth=0.5,
                label=DISPLAY_DATASET.get(dataset, dataset),
                zorder=3,
            )
        ax.set_ylim(0.5, 0.92)
        ax.set_yticks(np.arange(0.5, 0.92, 0.1))
        ax.set_xticks(budgets)
        ax.set_title(model.upper(), fontsize=9.0, pad=4)
        ax.tick_params(axis="both", labelsize=9.0, pad=1.5)
        ax.grid(
            axis="both", linestyle="--", linewidth=0.4,
            alpha=0.5, zorder=0,
        )
        plt.setp(
            ax.get_xticklabels(), rotation=45, ha="right",
            rotation_mode="anchor",
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.95),
        ncol=8, fontsize=9.0, frameon=False,
        handlelength=1.25, handletextpad=0.30, columnspacing=0.65,
        borderaxespad=0.0,
    )
    fig.supxlabel("Materialization Budget", fontsize=9.0, y=0.08)
    fig.supylabel("Test Accuracy", fontsize=9.0, x=0.018)
    fig.subplots_adjust(
        left=0.09, right=0.99, top=0.78, bottom=0.30, wspace=0.08,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    png = args.output_dir / "materialization_budgets.png"
    pdf = args.output_dir / "materialization_budgets.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.0)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)
    return png, pdf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "HPO_feb" / "results")
    parser.add_argument(
        "--output-dir", type=Path,
        default=REPO_ROOT / "HPO_feb" / "results" / "materialization_comparison",
    )
    return parser.parse_args()


def main() -> None:
    png, pdf = plot(parse_args())
    print(f"Materialization plots: {png}, {pdf}")


if __name__ == "__main__":
    main()
