"""Measure pairwise sliced-EMD distance versus downstream accuracy change.

This experiment deliberately reuses the same configuration loading, pipeline
sampling, materialization, evaluator, and EMD implementation as runner.py and
search/ucb.py.  It does not perform MDS or clustering.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr


# Support both ``python -m HPO_feb.experiments.emd_accuracy_correlation`` and
# direct execution of this file.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from HPO_feb.experiments.runner import (  # noqa: E402
    FIXED_SPLIT_RANDOM_STATE,
    _build_evaluator,
    _resolve_dataset_run,
)
from HPO_feb.experiments.dataset_config import (  # noqa: E402
    expand_dataset_configs_by_model,
    load_dataset_config_from_json,
)
from HPO_feb.metrics.emd import max_feature_emd  # noqa: E402
from HPO_feb.search.sampling import lhs_like_sample  # noqa: E402


DEFAULT_DATASETS = ("madelon")


def _point_key(point):
    return tuple((op, repr(param)) for op, param in point)


def _safe_name(value):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(value))


def _correlation(x, y, function):
    """Return finite correlation results, including for constant/short input."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
        return {"statistic": None, "pvalue": None}
    result = function(x, y)
    return {"statistic": float(result.statistic), "pvalue": float(result.pvalue)}


def _write_pipeline_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "pipeline_id", "point", "val_accuracy", "test_accuracy",
                "val_score", "test_score", "n_train_rows", "n_features",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def _write_pair_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "pipeline_i", "pipeline_j", "sliced_emd",
                "accuracy_i", "accuracy_j", "absolute_accuracy_change",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def _write_plot(path, distances, accuracy_changes, title):
    # Import lazily so CSV/JSON output still works on a headless installation
    # where matplotlib is unavailable.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(distances, accuracy_changes, s=18, alpha=0.55, edgecolors="none")
    ax.set_xlabel("Pairwise sliced EMD")
    ax.set_ylabel("Absolute validation accuracy change")
    ax.set_title(title)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def run_one(dataset_run, *, max_pipelines, random_state, output_dir):
    evaluator = _build_evaluator(
        dataset_run,
        random_state=random_state,
        split_random_state=FIXED_SPLIT_RANDOM_STATE,
    )
    all_points = list(dataset_run["search_space"])
    sample_size = min(int(max_pipelines), len(all_points))
    rng = np.random.default_rng(random_state)
    sampled_points = lhs_like_sample(all_points, sample_size, rng)

    materialized = []
    pipeline_rows = []
    seen = set()
    for point in sampled_points:
        key = _point_key(point)
        if key in seen:
            continue
        seen.add(key)

        # This is the same representation used by ucb.py for EMD clustering.
        ctx = evaluator.transform(point)
        if ctx is None:
            continue
        metrics = evaluator.evaluate(point)
        if not metrics.get("valid", True):
            continue

        pipeline_id = len(materialized)
        Xtr = np.asarray(ctx.get("Xtr_numeric", ctx["Xtr"]), dtype=float)
        ytr = np.asarray(ctx["ytr"])
        val_accuracy = float(metrics["val_acc"])
        names = list(ctx.get("numeric_feature_names") or [f"x_{i}" for i in range(Xtr.shape[1])])
        materialized.append((pipeline_id, point, Xtr, ytr, names, val_accuracy))
        pipeline_rows.append({
            "pipeline_id": pipeline_id,
            "point": repr(point),
            "val_accuracy": val_accuracy,
            "test_accuracy": float(metrics["test_acc"]),
            "val_score": float(metrics["val_score"]),
            "test_score": float(metrics["test_score"]),
            "n_train_rows": int(Xtr.shape[0]),
            "n_features": int(Xtr.shape[1]),
        })

    pair_rows = []
    distances = []
    accuracy_changes = []
    for i in range(len(materialized)):
        id_i, _, Xi, yi, names_i, accuracy_i = materialized[i]
        for j in range(i + 1, len(materialized)):
            id_j, _, Xj, yj, names_j, accuracy_j = materialized[j]
            distance = float(max_feature_emd(Xi, Xj, y1=yi, y2=yj, feature_names1=names_i, feature_names2=names_j))
            accuracy_change = abs(accuracy_i - accuracy_j)
            distances.append(distance)
            accuracy_changes.append(accuracy_change)
            pair_rows.append({
                "pipeline_i": id_i,
                "pipeline_j": id_j,
                "sliced_emd": distance,
                "accuracy_i": accuracy_i,
                "accuracy_j": accuracy_j,
                "absolute_accuracy_change": accuracy_change,
            })

    dataset_name = _safe_name(dataset_run["name"])
    model_name = _safe_name(dataset_run["model_spec"]["name"])
    stem = f"{dataset_name}_{model_name}"
    _write_pipeline_csv(output_dir / f"{stem}_pipelines.csv", pipeline_rows)
    _write_pair_csv(output_dir / f"{stem}_pairs.csv", pair_rows)
    plot_written = _write_plot(
        output_dir / f"{stem}_scatter.png",
        distances,
        accuracy_changes,
        f"{dataset_run['name']} ({dataset_run['model_spec']['name']})",
    )

    summary = {
        "dataset": dataset_run["name"],
        "model": dataset_run["model_spec"]["name"],
        "metric": dataset_run["metric"],
        "search_space_size": len(all_points),
        "requested_sample_size": sample_size,
        "valid_materialized_pipelines": len(materialized),
        "pair_count": len(pair_rows),
        "accuracy_difference": "absolute validation accuracy difference",
        "pearson": _correlation(distances, accuracy_changes, pearsonr),
        "spearman": _correlation(distances, accuracy_changes, spearmanr),
        "plot_written": plot_written,
    }
    (output_dir / f"{stem}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    return summary


def _load_runs(dataset_names, model_override=None):
    configs = []
    for name in dataset_names:
        config_path = REPO_ROOT / "data" / name / "info.json"
        config = load_dataset_config_from_json(config_path)
        if model_override:
            config["model"] = model_override
            config["models"] = [model_override]
        configs.append(config)
    return [_resolve_dataset_run(config) for config in expand_dataset_configs_by_model(configs)]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", default=list(DEFAULT_DATASETS),
        help="Dataset config directory names under data/.",
    )
    parser.add_argument(
        "--max-pipelines", type=int, default=100,
        help="Maximum number of configurations sampled per dataset/model (default: 100).",
    )
    parser.add_argument(
        "--model", default=None,
        help="Optional model override (for example: logreg, rf, or nn).",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--output-dir", type=Path,
        default=REPO_ROOT / "HPO_feb" / "results" / "emd_accuracy_correlation",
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
            f"with at most {args.max_pipelines} pipelines",
            flush=True,
        )
        summary = run_one(
            dataset_run,
            max_pipelines=args.max_pipelines,
            random_state=args.random_state,
            output_dir=args.output_dir,
        )
        summaries.append(summary)
        print(json.dumps(summary, indent=2), flush=True)

    combined_path = args.output_dir / "all_summaries.json"
    combined_path.write_text(json.dumps(summaries, indent=2) + "\n")
    print(f"Wrote results to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
