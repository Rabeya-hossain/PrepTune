"""Cluster materialized pipelines by sliced EMD and plot their accuracies.

The experiment follows the materialization and clustering path in search/ucb.py:
LHS-like pipeline sampling, numeric training-set materialization, pairwise sliced
EMD, MDS of the precomputed distance matrix, and KMeans.  It is standalone and
does not run UCB, sensitivity filtering, or retraining-budget experiments.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import MDS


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
from HPO_feb.search.sampling import lhs_like_sample  # noqa: E402


DEFAULT_DATASETS = ("madelon", "arrhytmia", "google", "wine_red")


def _point_key(point):
    return tuple((operator, repr(parameter)) for operator, parameter in point)


def _safe_name(value):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(value))


def _load_runs(dataset_names, model_override):
    configs = []
    for dataset_name in dataset_names:
        config_path = REPO_ROOT / "data" / dataset_name / "info.json"
        config = load_dataset_config_from_json(config_path)
        if model_override:
            config["model"] = model_override
            config["models"] = [model_override]
        configs.append(config)
    expanded = expand_dataset_configs_by_model(configs)
    return [_resolve_dataset_run(config) for config in expanded]


def _materialize_and_evaluate(dataset_run, max_pipelines, random_state):
    evaluator = _build_evaluator(
        dataset_run,
        random_state=random_state,
        split_random_state=FIXED_SPLIT_RANDOM_STATE,
    )
    all_points = list(dataset_run["search_space"])
    sample_size = min(int(max_pipelines), len(all_points))
    sampled = lhs_like_sample(
        all_points, sample_size, np.random.default_rng(random_state)
    )

    records = []
    seen = set()
    for sampled_id, point in enumerate(sampled):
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

        records.append({
            "pipeline_id": len(records),
            "sampled_id": sampled_id,
            "point": point,
            "Xtr_numeric": np.asarray(
                ctx.get("Xtr_numeric", ctx["Xtr"]), dtype=float
            ),
            "ytr": np.asarray(ctx["ytr"]),
            "val_accuracy": float(metrics["val_acc"]),
            "test_accuracy": float(metrics["test_acc"]),
            "val_score": float(metrics["val_score"]),
            "test_score": float(metrics["test_score"]),
        })
    return records, len(all_points), sample_size


def _cluster(records, n_clusters, random_state):
    datasets = [(record["Xtr_numeric"], record["ytr"]) for record in records]
    distance_matrix = compute_emd_distance_matrix(datasets)
    n = len(records)
    actual_clusters = min(int(n_clusters), n)

    if n == 1:
        embedding = np.zeros((1, 1), dtype=float)
        labels = np.zeros(1, dtype=int)
    else:
        embedding = MDS(
            n_components=min(5, n - 1),
            dissimilarity="precomputed",
            random_state=random_state,
        ).fit_transform(distance_matrix)
        labels = KMeans(
            n_clusters=actual_clusters,
            random_state=random_state,
        ).fit_predict(embedding)

    for record, label in zip(records, labels):
        record["cluster"] = int(label)
    return distance_matrix, embedding, actual_clusters


def _write_assignments(path, ordered_records):
    fields = [
        "display_index", "pipeline_id", "sampled_id", "cluster",
        "val_accuracy", "test_accuracy", "val_score", "test_score", "point",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for display_index, record in enumerate(ordered_records):
            writer.writerow({
                "display_index": display_index,
                "pipeline_id": record["pipeline_id"],
                "sampled_id": record["sampled_id"],
                "cluster": record["cluster"],
                "val_accuracy": record["val_accuracy"],
                "test_accuracy": record["test_accuracy"],
                "val_score": record["val_score"],
                "test_score": record["test_score"],
                "point": repr(record["point"]),
            })


def _write_distance_matrix(path, records, distance_matrix):
    ids = [record["pipeline_id"] for record in records]
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pipeline_id", *ids])
        for pipeline_id, row in zip(ids, distance_matrix):
            writer.writerow([pipeline_id, *[float(value) for value in row]])


def _cluster_statistics(records):
    statistics = []
    for cluster in sorted({record["cluster"] for record in records}):
        accuracies = np.asarray([
            record["val_accuracy"] for record in records
            if record["cluster"] == cluster
        ])
        statistics.append({
            "cluster": cluster,
            "size": int(len(accuracies)),
            "mean_val_accuracy": float(np.mean(accuracies)),
            "std_val_accuracy": float(np.std(accuracies)),
            "min_val_accuracy": float(np.min(accuracies)),
            "max_val_accuracy": float(np.max(accuracies)),
        })
    return statistics


def _write_plot(path, ordered_records, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(ordered_records))
    accuracies = np.asarray([r["val_accuracy"] for r in ordered_records])
    clusters = np.asarray([r["cluster"] for r in ordered_records])

    fig, ax = plt.subplots(figsize=(10, 4.8))
    color_map = plt.get_cmap("tab10")
    for cluster in sorted(set(clusters)):
        mask = clusters == cluster
        ax.scatter(
            x[mask], accuracies[mask], s=34, alpha=0.8,
            color=color_map(int(cluster) % 10), label=f"Cluster {cluster}",
        )

    # Records are ordered by cluster, so draw boundaries between color groups.
    for index in range(1, len(ordered_records)):
        if clusters[index] != clusters[index - 1]:
            ax.axvline(index - 0.5, color="0.75", linewidth=0.8, linestyle="--")

    ax.set_xlabel("Pipeline index (grouped by EMD cluster)")
    ax.set_ylabel("Validation accuracy")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, ncol=min(5, len(set(clusters))))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run_one(dataset_run, args):
    records, search_space_size, requested_size = _materialize_and_evaluate(
        dataset_run, args.max_pipelines, args.random_state
    )
    if not records:
        raise RuntimeError(
            f"No valid pipelines materialized for {dataset_run['name']} / "
            f"{dataset_run['model_spec']['name']}"
        )

    distance_matrix, embedding, actual_clusters = _cluster(
        records, args.clusters, args.random_state
    )
    # Group by cluster but preserve original pipeline order within each cluster.
    ordered_records = sorted(records, key=lambda r: (r["cluster"], r["pipeline_id"]))

    dataset_name = _safe_name(dataset_run["name"])
    model_name = _safe_name(dataset_run["model_spec"]["name"])
    stem = f"{dataset_name}_{model_name}_k{actual_clusters}"
    _write_assignments(args.output_dir / f"{stem}_assignments.csv", ordered_records)
    _write_distance_matrix(
        args.output_dir / f"{stem}_distance_matrix.csv", records, distance_matrix
    )
    np.save(args.output_dir / f"{stem}_mds_embedding.npy", embedding)
    _write_plot(
        args.output_dir / f"{stem}_accuracy_by_cluster.png",
        ordered_records,
        f"{dataset_run['name']} ({dataset_run['model_spec']['name']}): "
        "validation accuracy by EMD cluster",
    )

    summary = {
        "dataset": dataset_run["name"],
        "model": dataset_run["model_spec"]["name"],
        "search_space_size": search_space_size,
        "requested_sample_size": requested_size,
        "valid_materialized_pipelines": len(records),
        "requested_clusters": int(args.clusters),
        "actual_clusters": actual_clusters,
        "cluster_statistics": _cluster_statistics(records),
    }
    (args.output_dir / f"{stem}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", default=list(DEFAULT_DATASETS),
        help="Dataset config directory names under data/.",
    )
    parser.add_argument(
        "--max-pipelines", type=int, default=100,
        help="Maximum sampled configurations per dataset/model (default: 100).",
    )
    parser.add_argument(
        "--clusters", type=int, default=5,
        help="Number of EMD clusters (default: 5).",
    )
    parser.add_argument(
        "--model", default=None,
        help="Optional model override; otherwise use every model in each info.json.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--output-dir", type=Path,
        default=REPO_ROOT / "HPO_feb" / "results" / "emd_cluster_accuracy",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.max_pipelines < 1:
        raise ValueError("--max-pipelines must be at least 1.")
    if args.clusters < 1:
        raise ValueError("--clusters must be at least 1.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for dataset_run in _load_runs(args.datasets, args.model):
        print(
            f"Running {dataset_run['name']} / {dataset_run['model_spec']['name']} "
            f"with at most {args.max_pipelines} pipelines and {args.clusters} clusters",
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
