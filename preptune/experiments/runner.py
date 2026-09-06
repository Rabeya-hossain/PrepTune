"""Run PrepTune or its parameter-space-reduction ablation."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preptune.experiments.dataset_config import expand_dataset_configs_by_model, load_dataset_config_from_json
from preptune.search import SearchEvaluator, preptune_search
from preptune.search.models import normalize_metric_name

# ``preptune`` and the bundled ``data`` directory share the paper-code root.
REPO_ROOT = Path(__file__).resolve().parents[2]
PREPTUNE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PREPTUNE_ROOT / "results"
MODEL_SPECS = {
    "logreg": {"name": "logreg", "params": {"max_iter": 1000}},
    "rf": {"name": "rf", "params": {"n_estimators": 50, "n_jobs": -1, "class_weight": "balanced"}},
    "torch_nn2_relu100": {"name": "torch_nn2_relu100", "params": {"hidden_dim": 100, "dropout": .1, "epochs": 200, "patience": 10, "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 64, "device": "cpu"}},
    "mlp2_relu100": {"name": "mlp2_relu100", "params": {"hidden_layer_sizes": (100,), "activation": "relu", "max_iter": 300}},
    "categoricalNB": {"name": "categoricalNB", "params": {}},
}
MODEL_ALIASES = {"nn": "torch_nn2_relu100", "nb": "categoricalNB", "categoricalnb": "categoricalNB", "categorical_nb": "categoricalNB"}


def _config_path(value):
    path = Path(value)
    candidates = [path, REPO_ROOT / path]
    if path.suffix.lower() != ".json":
        candidates.insert(1, REPO_ROOT / "data" / path / "info.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"No dataset configuration found for {value!r}")


def load_dataset_configs(args):
    return expand_dataset_configs_by_model([
        load_dataset_config_from_json(_config_path(value)) for value in args.datasets
    ])


def _model_spec(name):
    name = MODEL_ALIASES.get(str(name).lower(), str(name))
    if name not in MODEL_SPECS:
        raise ValueError(f"Unsupported model {name!r}; choose from {sorted(MODEL_SPECS)}")
    return MODEL_SPECS[name]


def _dataset_run(config):
    path = Path(config["dataset"])
    if not path.is_file():
        path = REPO_ROOT / path
    path = path.resolve()
    metrics = config.get("metric", "accuracy")
    metrics = metrics if isinstance(metrics, list) else [metrics]
    return {
        "path": str(path), "name": str(config.get("name", path.parent.name)),
        "search_space": config["search_space"],
        "model_spec": _model_spec(config.get("model", "logreg")),
        "metrics": list(dict.fromkeys(normalize_metric_name(str(x)) for x in metrics)),
        "test_size": float(config.get("test_size", .2)), "val_size": float(config.get("val_size", .2)),
        "cat_imputation": str(config.get("cat_imputation", "mode")),
        "cat_encoding": str(config.get("cat_encoding", "onehot")),
        "materialization_budget": config.get("materialization_budget"),
        "budget": config.get("budget"), "emd_threshold": config.get("emd_threshold"),
    }


def _best(history):
    row = max(history, key=lambda item: item["score"])
    metrics = row.get("metrics", {})
    return {
        "metric_name": metrics.get("metric_name", "accuracy"),
        "val_score": float(metrics.get("val_score", row["score"])),
        "test_score": float(metrics.get("test_score", 0)),
        "val_acc": float(metrics.get("val_acc", 0)), "test_acc": float(metrics.get("test_acc", 0)),
    }


def _safe(value):
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(value)).strip("_")


def _report(run, results, args, materialization, budget):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    method_tag = args.method
    model_tag = {"logreg": "lr", "torch_nn2_relu100": "nn", "mlp2_relu100": "nn"}.get(run["model_spec"]["name"], run["model_spec"]["name"])
    path = args.output_dir / f"{_safe(run['name'])}_{method_tag}_summary_{_safe(model_tag)}.txt"
    with path.open("w") as handle:
        handle.write(f"Dataset: {run['path']}\nName: {run['name']}\nMethod: {args.method}\nModel: {run['model_spec']['name']}\n")
        handle.write(f"Materialization budget: {materialization}\nEvaluation budget: {budget}\n")
        for result in results:
            best = result["best"]
            handle.write(f"\nMetric: {result['metric']}\nRuntime seconds: {result['runtime']:.6f}\nEvaluations: {len(result['history'])}\n")
            handle.write(f"Best validation score ({best['metric_name']}): {best['val_score']:.6f}\nBest test score ({best['metric_name']}): {best['test_score']:.6f}\n")
            handle.write(f"Best validation accuracy: {best['val_acc']:.6f}\nBest test accuracy: {best['test_acc']:.6f}\nBest point: {result['point']!r}\n")
            handle.write("History:\n")
            for rank, row in enumerate(result["history"], 1):
                handle.write(f"{rank},{row.get('stage', '')},{float(row['score']):.6f},{row.get('point')!r}\n")
    return path


def _run_one(run, metric, args, budget, materialization, threshold):
    evaluator = SearchEvaluator.from_dataset(
        run["path"], run["model_spec"], test_size=run["test_size"], val_size=run["val_size"],
        random_state=args.seed, split_random_state=42, cat_imputation=run["cat_imputation"],
        cat_encoding=run["cat_encoding"], metric=metric,
    )
    space, search_budget = run["search_space"], materialization
    if args.method == "preptune":
        from preptune.experiments.sensitivity import filter_search_space_by_adjacent_sensitivity
        sensitivity_budget = max(1, min(materialization - 1, int(np.floor(.35 * materialization))))
        search_budget = max(1, materialization - sensitivity_budget)
        filtered = filter_search_space_by_adjacent_sensitivity(
            space, evaluator, random_state=args.seed, emd_threshold=threshold,
            beam_width=10, materialization_budget=sensitivity_budget,
        )
        space = filtered["search_space"]
        print(f"[SensitivityFilter] {filtered['original_size']} -> {filtered['filtered_size']} points")
    else:
        print(f"[SensitivityFilter] skipped; using all {len(space)} points")
    return preptune_search(
        space, evaluator, budget=budget, random_state=args.seed, materialization_budget=search_budget,
        initial_clusters=args.initial_clusters,
        initial_per_cluster=args.initial_per_cluster,
        refine_clusters=args.refine_clusters,
        refine_per_cluster=args.refine_per_cluster,
    )


def run_experiments(configs, args):
    for config in configs:
        run = _dataset_run(config)
        budget = int(args.budget if args.budget is not None else run["budget"] or 4)
        materialization = int(args.materialization_budget if args.materialization_budget is not None else run["materialization_budget"] or 100)
        threshold = float(args.emd_threshold if args.emd_threshold is not None else run["emd_threshold"] or .1)
        if materialization < 2:
            raise ValueError("materialization budget must be at least 2")
        results = []
        for metric in run["metrics"]:
            started = time.perf_counter()
            point, score, history, comparison = _run_one(run, metric, args, budget, materialization, threshold)
            results.append({"metric": metric, "point": point, "score": score, "history": history, "comparison": comparison, "best": _best(history), "runtime": time.perf_counter() - started})
        print(f"Saved report: {_report(run, results, args, materialization, budget)}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", dest="datasets", required=True, help="Dataset name or info.json path; repeat for multiple datasets.")
    parser.add_argument("--method", choices=["preptune", "parameter_space_reduction_ablation"], default="preptune")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--materialization-budget", type=int)
    parser.add_argument("--emd-threshold", type=float)
    parser.add_argument("--initial-clusters", type=int, default=2)
    parser.add_argument("--initial-per-cluster", type=int, default=2)
    parser.add_argument("--refine-clusters", type=int, default=2)
    parser.add_argument("--refine-per-cluster", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_experiments(load_dataset_configs(args), args)


if __name__ == "__main__":
    main()
