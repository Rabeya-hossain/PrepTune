"""Re-bin existing pairwise EMD results by position in the observed EMD range.

This script does not materialize pipelines or train models. It reads the raw
``sliced_emd`` and ``absolute_validation_accuracy_gap`` values already stored
in ``*_pairs.csv``, normalizes EMD within each dataset/model to [0, 1], and
writes corrected distance-range bins to a separate results directory.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = REPO_ROOT / "HPO_feb" / "results" / "emd_accuracy_percentile_bins"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "HPO_feb" / "results" / "emd_accuracy_distance_bins"
DEFAULT_DATASETS = ("madelon", "vehicle", "google", "philippine")
DEFAULT_MODELS = ("logreg", "rf", "torch_nn2_relu100")
BIN_EDGES = np.asarray([0.0, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00])
BIN_LABELS = ("0.0-0.1", "0.1-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0")


def _read_pairs(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No pipeline pairs found in {path}")
    required = {"sliced_emd", "absolute_validation_accuracy_gap"}
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return rows


def _assign_distance_bins(rows: list[dict]) -> tuple[list[dict], float, float]:
    distances = np.asarray([float(row["sliced_emd"]) for row in rows])
    minimum = float(np.min(distances))
    maximum = float(np.max(distances))
    width = maximum - minimum
    normalized = (
        (distances - minimum) / width
        if width > 0.0
        else np.zeros_like(distances, dtype=float)
    )
    indices = np.searchsorted(BIN_EDGES[1:], normalized, side="right")
    indices = np.minimum(indices, len(BIN_LABELS) - 1)

    corrected = []
    obsolete_columns = {"emd_percentile", "emd_bin"}
    for row, normalized_distance, bin_index in zip(rows, normalized, indices):
        output_row = {
            key: value for key, value in row.items() if key not in obsolete_columns
        }
        output_row["normalized_sliced_emd"] = float(normalized_distance)
        output_row["emd_distance_range_bin"] = BIN_LABELS[int(bin_index)]
        corrected.append(output_row)
    return corrected, minimum, maximum


def _summarize(corrected_rows: list[dict], minimum: float, maximum: float):
    distance_width = maximum - minimum
    summaries = []
    for index, label in enumerate(BIN_LABELS):
        rows = [
            row for row in corrected_rows
            if row["emd_distance_range_bin"] == label
        ]
        distances = np.asarray([float(row["sliced_emd"]) for row in rows])
        gaps = np.asarray([
            float(row["absolute_validation_accuracy_gap"]) for row in rows
        ])
        normalized_lower = float(BIN_EDGES[index])
        normalized_upper = float(BIN_EDGES[index + 1])
        summaries.append({
            "bin_index": index,
            "emd_distance_range_bin": label,
            "normalized_emd_lower_bound": normalized_lower,
            "normalized_emd_upper_bound": normalized_upper,
            "raw_emd_lower_bound": minimum + normalized_lower * distance_width,
            "raw_emd_upper_bound": minimum + normalized_upper * distance_width,
            "pair_count": int(len(rows)),
            "min_sliced_emd": float(np.min(distances)) if len(rows) else None,
            "median_sliced_emd": float(np.median(distances)) if len(rows) else None,
            "max_sliced_emd": float(np.max(distances)) if len(rows) else None,
            "median_absolute_validation_accuracy_gap": (
                float(np.median(gaps)) if len(rows) else None
            ),
            "p90_absolute_validation_accuracy_gap": (
                float(np.percentile(gaps, 90)) if len(rows) else None
            ),
        })
    return summaries


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_plot(path: Path, summaries: list[dict], title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(BIN_LABELS))
    medians = np.asarray([
        np.nan if row["median_absolute_validation_accuracy_gap"] is None
        else row["median_absolute_validation_accuracy_gap"]
        for row in summaries
    ])
    p90 = np.asarray([
        np.nan if row["p90_absolute_validation_accuracy_gap"] is None
        else row["p90_absolute_validation_accuracy_gap"]
        for row in summaries
    ])
    upper = np.maximum(p90 - medians, 0.0)

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.bar(
        x, medians, width=0.72, color="#4C72B0", edgecolor="black",
        linewidth=0.6, alpha=0.90, zorder=2,
    )
    ax.errorbar(
        x, medians, yerr=np.vstack([np.zeros_like(upper), upper]),
        fmt="none", ecolor="#2F2F2F", elinewidth=1.8, capsize=6,
        capthick=1.5, zorder=3,
    )
    ax.set_xticks(x, BIN_LABELS)
    ax.set_xlabel("Sliced-EMD Distance Range (%)", fontsize=18, labelpad=8)
    ax.set_ylabel("Absolute Validation Accuracy Gap", fontsize=18, labelpad=8)
    ax.set_title(title, fontsize=20, pad=10)
    ax.tick_params(axis="both", labelsize=16)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.55, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def process_one(input_path, output_dir, dataset, model):
    rows = _read_pairs(input_path)
    corrected, minimum, maximum = _assign_distance_bins(rows)
    summaries = _summarize(corrected, minimum, maximum)
    stem = f"{dataset}_{model}_emd_accuracy_bins"

    _write_csv(output_dir / f"{stem}_pairs.csv", corrected)
    _write_csv(output_dir / f"{stem}_bin_summary.csv", summaries)
    _write_plot(
        output_dir / f"{stem}_plot",
        summaries,
        f"{dataset} ({model})",
    )
    metadata = {
        "dataset": dataset,
        "model": model,
        "source_pairs_file": str(input_path),
        "pipeline_pair_count": len(corrected),
        "minimum_sliced_emd": minimum,
        "maximum_sliced_emd": maximum,
        "binning": "position within dataset-model observed sliced-EMD range",
        "bin_edges": BIN_EDGES.tolist(),
        "bin_statistics": summaries,
    }
    (output_dir / f"{stem}_summary.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_summaries = []
    for dataset in args.datasets:
        for model in args.models:
            filename = f"{dataset}_{model}_emd_accuracy_bins_pairs.csv"
            input_path = args.input_dir / filename
            if not input_path.is_file():
                raise FileNotFoundError(f"Existing pair file not found: {input_path}")
            summary = process_one(
                input_path, args.output_dir, dataset, model
            )
            all_summaries.append(summary)
            print(
                f"{dataset}/{model}: {summary['pipeline_pair_count']} pairs; "
                f"EMD range [{summary['minimum_sliced_emd']:.6g}, "
                f"{summary['maximum_sliced_emd']:.6g}]"
            )

    (args.output_dir / "all_summaries.json").write_text(
        json.dumps(all_summaries, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote corrected distance-bin results to {args.output_dir}")


if __name__ == "__main__":
    main()
