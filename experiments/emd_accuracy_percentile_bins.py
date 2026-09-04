"""Evaluate whether small sliced EMD implies a small validation-accuracy gap.

For each requested dataset/model, this standalone experiment:

1. randomly samples at most 100 pipeline configurations;
2. materializes and evaluates them with the same SearchEvaluator as runner.py;
3. computes all pairwise sliced-EMD distances and absolute validation-accuracy
   gaps;
4. normalizes EMD over its observed dataset/model range and assigns pairs to
   0.0-0.1, 0.1-0.2, 0.2-0.4, 0.4-0.6, 0.6-0.8, and 0.8-1.0 distance bins; and
5. reports the median and 90th-percentile accuracy gap in each bin.

No search, clustering, or main experiment code is modified.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from HPO_feb.experiments.dataset_config import (  # noqa: E402
    expand_dataset_configs_by_model,
    load_dataset_config_from_json,
)
from HPO_feb.experiments.runner import (  # noqa: E402
    FIXED_SPLIT_RANDOM_STATE,
    _build_evaluator,
    _resolve_dataset_run,
)
from HPO_feb.metrics.emd import compute_emd_distance_matrix  # noqa: E402


DEFAULT_DATASETS = ("madelon", "arrhytmia", "google", "wine_red")
BIN_EDGES = np.asarray([0.0, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00])
BIN_LABELS = ("0.0-0.1", "0.1-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0")


def _point_key(point):
    return tuple((operator, repr(parameter)) for operator, parameter in point)


def _safe_name(value):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(value))


def _load_runs(dataset_names, model_override):
    configs = []
    for dataset_name in dataset_names:
        candidate = Path(dataset_name)
        config_path = (
            candidate
            if candidate.suffix.lower() == ".json"
            else REPO_ROOT / "data" / dataset_name / "info.json"
        )
        config = load_dataset_config_from_json(config_path)
        if model_override:
            config["model"] = model_override
            config["models"] = [model_override]
        configs.append(config)
    return [
        _resolve_dataset_run(config)
        for config in expand_dataset_configs_by_model(configs)
    ]


def _sample_materialize_evaluate(dataset_run, max_pipelines, random_state):
    evaluator = _build_evaluator(
        dataset_run,
        random_state=random_state,
        split_random_state=FIXED_SPLIT_RANDOM_STATE,
    )
    all_points = list(dataset_run["search_space"])
    requested = min(int(max_pipelines), len(all_points))
    rng = np.random.default_rng(random_state)
    selected_indices = rng.choice(len(all_points), size=requested, replace=False)

    records = []
    seen = set()
    for sampled_id, point_index in enumerate(selected_indices):
        point = all_points[int(point_index)]
        key = _point_key(point)
        if key in seen:
            continue
        seen.add(key)

        ctx = evaluator.transform(point)
        if ctx is None:
            continue
        metrics = evaluator.evaluate(point)
        if not metrics.get("valid", True):
            continue

        Xtr_numeric = np.asarray(
            ctx.get("Xtr_numeric", ctx["Xtr"]), dtype=float
        )
        records.append({
            "pipeline_id": len(records),
            "sampled_id": sampled_id,
            "point": point,
            "Xtr_numeric": Xtr_numeric,
            "ytr": np.asarray(ctx["ytr"]),
            "numeric_feature_names": list(ctx.get("numeric_feature_names") or [f"x_{i}" for i in range(Xtr_numeric.shape[1])]),
            "val_accuracy": float(metrics["val_acc"]),
            "test_accuracy": float(metrics["test_acc"]),
            "val_score": float(metrics["val_score"]),
            "test_score": float(metrics["test_score"]),
            "n_train_rows": int(Xtr_numeric.shape[0]),
            "n_features": int(Xtr_numeric.shape[1]),
        })
    return records, len(all_points), requested


def _make_pair_rows(records):
    datasets = [
        (record["Xtr_numeric"], record["ytr"], record["numeric_feature_names"])
        for record in records
    ]
    distance_matrix = compute_emd_distance_matrix(datasets)
    upper_i, upper_j = np.triu_indices(len(records), k=1)
    distances = distance_matrix[upper_i, upper_j]
    accuracies = np.asarray([record["val_accuracy"] for record in records])
    gaps = np.abs(accuracies[upper_i] - accuracies[upper_j])

    min_distance = float(np.min(distances))
    max_distance = float(np.max(distances))
    distance_range = max_distance - min_distance
    if distance_range > 0.0:
        normalized_distances = (distances - min_distance) / distance_range
    else:
        normalized_distances = np.zeros_like(distances, dtype=float)
    bin_indices = np.searchsorted(
        BIN_EDGES[1:], normalized_distances, side="right"
    )
    bin_indices = np.minimum(bin_indices, len(BIN_LABELS) - 1)

    pair_rows = []
    for pair_id, (i, j) in enumerate(zip(upper_i, upper_j)):
        bin_index = int(bin_indices[pair_id])
        pair_rows.append({
            "pair_id": pair_id,
            "pipeline_i": int(records[i]["pipeline_id"]),
            "pipeline_j": int(records[j]["pipeline_id"]),
            "sliced_emd": float(distances[pair_id]),
            "normalized_sliced_emd": float(normalized_distances[pair_id]),
            "emd_distance_range_bin": BIN_LABELS[bin_index],
            "val_accuracy_i": float(accuracies[i]),
            "val_accuracy_j": float(accuracies[j]),
            "absolute_validation_accuracy_gap": float(gaps[pair_id]),
        })
    return pair_rows, distance_matrix


def _summarize_bins(pair_rows):
    summaries = []
    for bin_index, label in enumerate(BIN_LABELS):
        rows = [
            row for row in pair_rows
            if row["emd_distance_range_bin"] == label
        ]
        gaps = np.asarray(
            [row["absolute_validation_accuracy_gap"] for row in rows], dtype=float
        )
        distances = np.asarray([row["sliced_emd"] for row in rows], dtype=float)
        summaries.append({
            "bin_index": bin_index,
            "emd_distance_range_bin": label,
            "normalized_emd_lower_bound": float(BIN_EDGES[bin_index]),
            "normalized_emd_upper_bound": float(BIN_EDGES[bin_index + 1]),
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


def _write_csv(path, rows, fieldnames):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_pipeline_csv(path, records):
    rows = [{
        "pipeline_id": r["pipeline_id"],
        "sampled_id": r["sampled_id"],
        "point": repr(r["point"]),
        "val_accuracy": r["val_accuracy"],
        "test_accuracy": r["test_accuracy"],
        "val_score": r["val_score"],
        "test_score": r["test_score"],
        "n_train_rows": r["n_train_rows"],
        "n_features": r["n_features"],
    } for r in records]
    _write_csv(path, rows, list(rows[0]) if rows else ["pipeline_id"])


def _write_plot(path, bin_summaries, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(bin_summaries))
    medians = np.asarray([
        row["median_absolute_validation_accuracy_gap"]
        if row["median_absolute_validation_accuracy_gap"] is not None else np.nan
        for row in bin_summaries
    ], dtype=float)
    p90 = np.asarray([
        row["p90_absolute_validation_accuracy_gap"]
        if row["p90_absolute_validation_accuracy_gap"] is not None else np.nan
        for row in bin_summaries
    ], dtype=float)
    upper_error = np.maximum(p90 - medians, 0.0)

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.bar(
        x,
        medians,
        color="#4C72B0",
        width=0.72,
        edgecolor="black",
        linewidth=0.6,
        alpha=0.88,
        label="Median absolute accuracy gap",
        zorder=2,
    )
    ax.errorbar(
        x,
        medians,
        yerr=np.vstack([np.zeros_like(upper_error), upper_error]),
        fmt="none",
        ecolor="#2F2F2F",
        elinewidth=1.8,
        capsize=6,
        capthick=1.5,
        label="90th percentile",
        zorder=3,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(BIN_LABELS, fontsize=16)
    ax.set_xlabel("Normalized Sliced-EMD Distance Range (%)", fontsize=18, labelpad=8)
    ax.set_ylabel("Absolute Validation Accuracy Gap", fontsize=18, labelpad=8)
    ax.set_title(title, fontsize=20, pad=10)
    ax.tick_params(axis="y", labelsize=16)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.55, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=14, loc="best")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_one(dataset_run, args):
    records, search_space_size, requested = _sample_materialize_evaluate(
        dataset_run, args.max_pipelines, args.random_state
    )
    if len(records) < 2:
        raise RuntimeError(
            f"Fewer than two valid pipelines for {dataset_run['name']} / "
            f"{dataset_run['model_spec']['name']}"
        )

    pair_rows, distance_matrix = _make_pair_rows(records)
    bin_summaries = _summarize_bins(pair_rows)
    dataset_name = _safe_name(dataset_run["name"])
    model_name = _safe_name(dataset_run["model_spec"]["name"])
    stem = f"{dataset_name}_{model_name}_emd_accuracy_bins"

    _write_pipeline_csv(args.output_dir / f"{stem}_pipelines.csv", records)
    _write_csv(
        args.output_dir / f"{stem}_pairs.csv",
        pair_rows,
        list(pair_rows[0]),
    )
    _write_csv(
        args.output_dir / f"{stem}_bin_summary.csv",
        bin_summaries,
        list(bin_summaries[0]),
    )
    np.save(args.output_dir / f"{stem}_distance_matrix.npy", distance_matrix)
    _write_plot(
        args.output_dir / f"{stem}_plot",
        bin_summaries,
        f"{dataset_run['name']} ({dataset_run['model_spec']['name']})",
    )

    summary = {
        "dataset": dataset_run["name"],
        "model": dataset_run["model_spec"]["name"],
        "metric": dataset_run["metric"],
        "random_state": args.random_state,
        "sampling": "uniform random without replacement",
        "search_space_size": search_space_size,
        "requested_sample_size": requested,
        "valid_materialized_pipelines": len(records),
        "pair_count": len(pair_rows),
        "emd_distance_range_bins": list(BIN_LABELS),
        "bin_statistics": bin_summaries,
    }
    (args.output_dir / f"{stem}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", default=list(DEFAULT_DATASETS),
        help="Dataset directory names under data/, or paths to info.json files.",
    )
    parser.add_argument(
        "--model", default=None,
        help="Optional model override; otherwise every model in info.json is run.",
    )
    parser.add_argument("--max-pipelines", type=int, default=100)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "HPO_feb" / "results" / "emd_accuracy_distance_bins",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.max_pipelines < 2:
        raise ValueError("--max-pipelines must be at least 2.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for dataset_run in _load_runs(args.datasets, args.model):
        print(
            f"Running {dataset_run['name']} / {dataset_run['model_spec']['name']} "
            f"with at most {args.max_pipelines} random pipelines",
            flush=True,
        )
        summary = run_one(dataset_run, args)
        summaries.append(summary)
        print(json.dumps(summary, indent=2), flush=True)

    (args.output_dir / "all_summaries.json").write_text(
        json.dumps(summaries, indent=2) + "\n"
    )
    print(f"Wrote results to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
