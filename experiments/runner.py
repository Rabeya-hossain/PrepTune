"""Experiment runner: loads dataset configs and runs UCB/Bayes HPO search."""
from __future__ import annotations

import argparse
import ast
import csv
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.simplefilter("ignore")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
try:
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except Exception:
    pass

# Make the package importable whether this file is run as a script or as a module.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from HPO_feb.experiments.dataset_config import (
    expand_dataset_configs_by_model,
    load_dataset_config_from_json,
)
from HPO_feb.search import (
    SearchEvaluator,
    bayes_rf_search,
    guided_ucb_cluster_search,
    gpt_sequential_search,
    claude_sequential_search,
    smac3_search,
    ucb_cluster_search,
    vanilla_gp_bo_search,
)
from HPO_feb.search.models import normalize_metric_name


REPO_ROOT = Path(__file__).resolve().parents[2]
FIXED_SPLIT_RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Model catalogue
# ---------------------------------------------------------------------------

MODEL_SPECS = {
    "torch_nn2_relu100": {
        "name": "torch_nn2_relu100",
        "params": {
            "hidden_dim": 100, "dropout": 0.1, "epochs": 200, "patience": 10,
            "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 64, "device": "cpu",
        },
    },
    "rf": {
        "name": "rf",
        "params": {
            "n_estimators": 50, "max_depth": None,
            "min_samples_split": 2, "min_samples_leaf": 1, "n_jobs": -1,
            "class_weight": "balanced",
        },
    },
    "logreg": {"name": "logreg", "params": {"max_iter": 1000}},
    "mlp2_relu100": {
        "name": "mlp2_relu100",
        "params": {"hidden_layer_sizes": (100,), "activation": "relu", "max_iter": 300},
    },
    "categoricalNB": {"name": "categoricalNB", "params": {}},
}


MODEL_ALIASES = {
    "categoricalnb": "categoricalNB",
    "categorical_nb": "categoricalNB",
    "categorical-naive-bayes": "categoricalNB",
    "categorical_naive_bayes": "categoricalNB",
    "nb": "categoricalNB",
    "nn": "torch_nn2_relu100",
}


def _resolve_model_spec(model: str):
    model = str(model).strip()
    model = MODEL_ALIASES.get(model.lower(), model)
    if model not in MODEL_SPECS:
        raise ValueError(f"Unsupported model: {model}. Choose from: {sorted(MODEL_SPECS)}")
    return MODEL_SPECS[model]


# ---------------------------------------------------------------------------
# Dataset/path utilities
# ---------------------------------------------------------------------------

def _dataset_tag(path):
    p = Path(path)
    return p.parent.name if p.parent.name else p.stem


def _resolve_dataset_path(path_str: str) -> str:
    path = Path(path_str)
    if path.exists():
        return str(path)
    candidate = (REPO_ROOT / path_str).resolve()
    if candidate.exists():
        return str(candidate)
    return path_str


def _resolve_dataset_config_path(dataset_name: str) -> Path:
    name = str(dataset_name).strip()
    if not name:
        raise ValueError("Dataset name cannot be empty.")

    candidates = []
    p = Path(name)
    if p.suffix.lower() == ".json":
        candidates.extend([p, (REPO_ROOT / p).resolve()])
    candidates.extend([
        Path("data") / name / "info.json",
        (REPO_ROOT /"data" / name / "info.json").resolve(),
    ])

    for candidate in candidates:
        if candidate.exists():
            return candidate

    attempted = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not find dataset config for '{dataset_name}'. Tried: {attempted}"
    )


# ---------------------------------------------------------------------------
# Search space / config loading
# ---------------------------------------------------------------------------

DEFAULT_DATASET_NAMES = [
    "../baselines/DiffPrep/data/wall-robot-navigation/data.csv",
    "../baselines/DiffPrep/data/abalone/data.csv",
    "../baselines/DiffPrep/data/pbcseq/data.csv",
    "../baselines/DiffPrep/data/house_prices/data.csv",
]
DEFAULT_MODEL = "logreg"
DEFAULT_METRIC = "accuracy"
DEFAULT_TEST_SIZE = 0.2
DEFAULT_VAL_SIZE = 0.2
DEFAULT_CAT_IMPUTATION = "mode"
DEFAULT_CAT_ENCODING = "onehot"

DEFAULT_SEARCH_SPACE = [
    [("imputation", "mean"), ("polynomialfeatures", 2), ("feature_selection", 40)],
]


def _build_default_dataset_config(dataset_path: str):
    return {
        "dataset": dataset_path,
        "search_space": DEFAULT_SEARCH_SPACE,
        "model": DEFAULT_MODEL,
        "metric": DEFAULT_METRIC,
        "test_size": DEFAULT_TEST_SIZE,
        "val_size": DEFAULT_VAL_SIZE,
        "cat_imputation": DEFAULT_CAT_IMPUTATION,
        "cat_encoding": DEFAULT_CAT_ENCODING,
    }


def _load_dataset_config_entry(dataset_entry: str):
    try:
        cfg_path = _resolve_dataset_config_path(dataset_entry)
    except FileNotFoundError:
        resolved = Path(_resolve_dataset_path(dataset_entry))
        if resolved.exists() and resolved.is_file():
            return _build_default_dataset_config(str(resolved))
        raise
    return load_dataset_config_from_json(cfg_path)


def load_dataset_configs(args):
    datasets = args.datasets or DEFAULT_DATASET_NAMES
    if not datasets:
        raise ValueError(
            "No datasets provided. Pass --dataset or set DEFAULT_DATASET_NAMES in runner.py."
        )
    return expand_dataset_configs_by_model(
        [_load_dataset_config_entry(name) for name in datasets]
    )


def _resolve_dataset_run(dataset_config):
    dataset_path = _resolve_dataset_path(dataset_config["dataset"])
    search_space = dataset_config.get("search_space") or DEFAULT_SEARCH_SPACE
    if not search_space:
        raise KeyError(
            "Dataset config is missing 'search_space'. Set it in the dataset JSON or "
            "set DEFAULT_SEARCH_SPACE in runner.py."
        )
    metrics = _normalize_metric_list(dataset_config.get("metric", DEFAULT_METRIC))
    return {
        "dataset_path": dataset_path,
        "tag": _dataset_tag(dataset_path),
        "name": str(dataset_config.get("name", _dataset_tag(dataset_path))),
        "search_space": search_space,
        "model_spec": _resolve_model_spec(str(dataset_config["model"]).strip()),
        "metric": metrics[0],
        "metrics": metrics,
        "test_size": float(dataset_config["test_size"]),
        "val_size": float(dataset_config["val_size"]),
        "cat_imputation": str(dataset_config["cat_imputation"]),
        "cat_encoding": str(dataset_config.get("cat_encoding", DEFAULT_CAT_ENCODING)),
        "materialization_budget": dataset_config.get("materialization_budget"),
        "retraining_budget": dataset_config.get("retraining_budget"),
        "emd_threshold": dataset_config.get("emd_threshold"),
    }


def _normalize_metric_list(metric_config):
    if isinstance(metric_config, (list, tuple)):
        raw_metrics = metric_config
    else:
        raw_metrics = [metric_config]

    metrics = []
    for metric in raw_metrics:
        normalized = normalize_metric_name(str(metric))
        if normalized not in metrics:
            metrics.append(normalized)
    if not metrics:
        metrics.append(normalize_metric_name(DEFAULT_METRIC))
    return metrics


def _build_evaluator(dataset_run, *, random_state, split_random_state=None):
    """Load splits once and return a SearchEvaluator that owns them."""
    if split_random_state is None:
        split_random_state = FIXED_SPLIT_RANDOM_STATE
    return SearchEvaluator.from_dataset(
        dataset_run["dataset_path"], dataset_run["model_spec"],
        test_size=dataset_run["test_size"],
        val_size=dataset_run["val_size"],
        random_state=random_state,
        split_random_state=split_random_state,
        cat_imputation=dataset_run["cat_imputation"],
        cat_encoding=dataset_run["cat_encoding"],
        metric=dataset_run["metric"],
    )


# ---------------------------------------------------------------------------
# Result helpers
# ---------------------------------------------------------------------------

def _best_history_metrics(history):
    if not history:
        return {"metric_name": "accuracy", "val_score": 0.0, "test_score": 0.0, "val_acc": 0.0, "test_acc": 0.0}
    best = max(history, key=lambda h: h["score"])
    m = best.get("metrics", {})
    return {
        "metric_name": str(m.get("metric_name", "accuracy")),
        "val_score": float(m.get("val_score", best["score"])),
        "test_score": float(m.get("test_score", 0.0)),
        "val_acc": float(m.get("val_acc", 0.0)),
        "test_acc": float(m.get("test_acc", 0.0)),
    }


def _write_history_csv(history, csv_path):
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "stage", "score", "metric_name", "val_score", "test_score",
            "val_acc", "test_acc", "point", "candidate_id", "selection_reason",
            "response_id", "api_provider", "api_model", "reasoning_effort", "api_usage",
            "requested_sample_rows", "actual_sample_rows", "input_characters",
            "sample_once", "dataset_insights",
        ])
        for row in history:
            m = row.get("metrics", {})
            writer.writerow([
                row.get("stage", ""),
                f"{float(row.get('score', 0.0)):.6f}",
                str(m.get("metric_name", "accuracy")),
                f"{float(m.get('val_score', 0.0)):.6f}",
                f"{float(m.get('test_score', 0.0)):.6f}",
                f"{float(m.get('val_acc', 0.0)):.6f}",
                f"{float(m.get('test_acc', 0.0)):.6f}",
                repr(row.get("point")),
                row.get("candidate_id", ""),
                row.get("selection_reason", row.get("gpt_reason", "")),
                row.get("response_id", ""),
                row.get("api_provider", ""),
                row.get("api_model", ""),
                row.get("reasoning_effort", ""),
                repr(row.get("api_usage", "")),
                row.get("requested_sample_rows", ""),
                row.get("actual_sample_rows", ""),
                row.get("input_characters", ""),
                row.get("sample_once", ""),
                row.get("dataset_insights", ""),
            ])


def _read_gpt_history_csv(csv_path):
    history = []
    with Path(csv_path).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            point = ast.literal_eval(row["point"])
            metrics = {
                "valid": True,
                "metric_name": row.get("metric_name", "accuracy"),
                "val_score": float(row["val_score"]),
                "test_score": float(row["test_score"]),
                "val_acc": float(row["val_acc"]),
                "test_acc": float(row["test_acc"]),
            }
            history.append({
                "stage": row.get("stage", "gpt"),
                "point": point,
                "score": float(row["score"]),
                "metrics": metrics,
                "candidate_id": int(row["candidate_id"]),
                "selection_reason": row.get("selection_reason", ""),
                "response_id": row.get("response_id", ""),
                "api_provider": row.get("api_provider", "openai"),
                "api_model": row.get("api_model", ""),
                "reasoning_effort": row.get("reasoning_effort", ""),
                "requested_sample_rows": int(row.get("requested_sample_rows") or 0),
                "actual_sample_rows": int(row.get("actual_sample_rows") or 0),
                "sample_once": str(row.get("sample_once", "")).lower() == "true",
                "dataset_insights": row.get("dataset_insights", ""),
                "input_characters": int(row.get("input_characters") or 0),
                "api_usage": row.get("api_usage", ""),
            })
    return history


def _write_guided_comparison_csv(rows, csv_path):
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "round_path", "round_depth", "method", "rank", "assigned_cluster",
            "assigned_distance", "is_good_hit", "score", "was_new_evaluation", "point",
        ])
        for row in rows:
            writer.writerow([
                row.get("round_path", ""),
                row.get("round_depth", ""),
                row.get("method", ""),
                row.get("rank", ""),
                row.get("assigned_cluster", ""),
                f"{float(row.get('assigned_distance', 0.0)):.6f}",
                row.get("is_good_hit", 0),
                f"{float(row.get('score', 0.0)):.6f}",
                row.get("was_new_evaluation", 0),
                repr(row.get("point")),
            ])


def _safe_file_stem(name):
    cleaned = []
    for ch in str(name):
        if ch.isalnum() or ch in {"-", "_"}:
            cleaned.append(ch)
        else:
            cleaned.append("_")
    stem = "".join(cleaned).strip("_")
    return stem or "dataset"


def _model_file_tag(dataset_run):
    model_name = str(dataset_run["model_spec"]["name"]).strip()
    short_names = {
        "logreg": "lr",
        "rf": "rf",
        "torch_nn2_relu100": "nn",
        "mlp2_relu100": "nn",
    }
    return _safe_file_stem(short_names.get(model_name, model_name.lower()))


def _write_guided_dataset_report(
    dataset_run,
    metric_results,
    output_dir="results",
    *,
    method="guided_ucb",
    file_suffix="guideducb",
    materialization_budget=None,
    retraining_budget=None,
    retraining_experiment=False,
):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_name = _safe_file_stem(dataset_run.get("name") or dataset_run["tag"])
    budget_suffix = (
        f"_m{int(materialization_budget)}" if materialization_budget is not None else ""
    )
    if retraining_experiment:
        if retraining_budget is None:
            raise ValueError(
                "retraining_budget is required when retraining_experiment is enabled"
            )
        budget_suffix += f"_r{int(retraining_budget)}"
    model_suffix = (
        f"_{_model_file_tag(dataset_run)}"
        if method in {"guided_ucb", "guided_ucb_fullspace"}
        else ""
    )
    report_path = out_dir / (
        f"{dataset_name}_{file_suffix}_summary{budget_suffix}{model_suffix}.txt"
    )

    with report_path.open("w") as f:
        f.write(f"Dataset: {dataset_run['dataset_path']}\n")
        f.write(f"Name: {dataset_run.get('name', dataset_run['tag'])}\n")
        f.write(f"Method: {method}\n")
        f.write(f"Model: {dataset_run['model_spec']['name']}\n")
        if materialization_budget is not None:
            f.write(f"Materialization budget: {int(materialization_budget)}\n")
        if retraining_experiment:
            f.write(f"Retraining budget: {int(retraining_budget)}\n")
        f.write(f"Metrics: {', '.join(result['metric'] for result in metric_results)}\n")

        for result_idx, result in enumerate(metric_results, start=1):
            best = result["best"]
            history = result["history"]
            comparison_rows = result["comparison_rows"]
            f.write("\n\n")
            f.write("=" * 88 + "\n")
            f.write(f"Metric {result_idx}: {result['metric']}\n")
            f.write("=" * 88 + "\n")
            f.write(f"Runtime seconds: {result['runtime_seconds']:.6f}\n")
            f.write(f"Evaluations: {len(history)}\n")
            f.write(
                f"Best validation score ({best['metric_name']}): {best['val_score']:.6f}\n"
            )
            f.write(
                f"Best test score ({best['metric_name']}): {best['test_score']:.6f}\n"
            )
            f.write(f"Best validation accuracy: {best['val_acc']:.6f}\n")
            f.write(f"Best test accuracy: {best['test_acc']:.6f}\n")
            f.write(f"Best point: {repr(result['best_point'])}\n")
            f.write(
                f"Cluster predictor: {result['cluster_predictor']}\n"
                f"Cluster-membership hit-rate: {result['predictor_hits']}/"
                f"{result['predictor_suggestions']} "
                f"({result['predictor_hit_rate']:.6f})\n"
            )

            f.write("\nEvaluated Points History\n")
            f.write(
                "rank,stage,score,metric_name,val_score,test_score,val_acc,test_acc,point\n"
            )
            for rank, row in enumerate(history, start=1):
                m = row.get("metrics", {})
                f.write(
                    ",".join([
                        str(rank),
                        str(row.get("stage", "")),
                        f"{float(row.get('score', 0.0)):.6f}",
                        str(m.get("metric_name", result["metric"])),
                        f"{float(m.get('val_score', 0.0)):.6f}",
                        f"{float(m.get('test_score', 0.0)):.6f}",
                        f"{float(m.get('val_acc', 0.0)):.6f}",
                        f"{float(m.get('test_acc', 0.0)):.6f}",
                        repr(row.get("point")),
                    ])
                    + "\n"
                )

            f.write("\nGuided Cluster-Predictor Suggestion Log\n")
            f.write(
                "round_path,round_depth,method,rank,assigned_cluster,"
                "assigned_distance,is_good_hit,score,was_new_evaluation,point\n"
            )
            for row in comparison_rows:
                f.write(
                    ",".join([
                        str(row.get("round_path", "")),
                        str(row.get("round_depth", "")),
                        str(row.get("method", "")),
                        str(row.get("rank", "")),
                        str(row.get("assigned_cluster", "")),
                        f"{float(row.get('assigned_distance', 0.0)):.6f}",
                        str(row.get("is_good_hit", 0)),
                        f"{float(row.get('score', 0.0)):.6f}",
                        str(row.get("was_new_evaluation", 0)),
                        repr(row.get("point")),
                    ])
                    + "\n"
                )

    return report_path


def _write_bo_dataset_report(
    dataset_run,
    metric_results,
    output_dir="results",
    method="bo",
    retraining_budget=None,
    retraining_experiment=False,
):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_name = _safe_file_stem(dataset_run.get("name") or dataset_run["tag"])
    model_suffix = f"_{_model_file_tag(dataset_run)}"
    budget_suffix = ""
    if retraining_experiment:
        if retraining_budget is None:
            raise ValueError(
                "retraining_budget is required when retraining_experiment is enabled"
            )
        budget_suffix = f"_r{int(retraining_budget)}"
    report_path = out_dir / (
        f"{dataset_name}_{method}_summary{budget_suffix}{model_suffix}.txt"
    )

    with report_path.open("w") as f:
        f.write(f"Dataset: {dataset_run['dataset_path']}\n")
        f.write(f"Name: {dataset_run.get('name', dataset_run['tag'])}\n")
        f.write(f"Method: {method}\n")
        f.write(f"Model: {dataset_run['model_spec']['name']}\n")
        if retraining_experiment:
            f.write(f"Retraining budget: {int(retraining_budget)}\n")
        f.write(f"Metrics: {', '.join(result['metric'] for result in metric_results)}\n")

        for result_idx, result in enumerate(metric_results, start=1):
            run_rows = result["runs"]
            avg = result["average"]
            f.write("\n\n")
            f.write("=" * 88 + "\n")
            f.write(f"Metric {result_idx}: {result['metric']}\n")
            f.write("=" * 88 + "\n")
            f.write(f"Runs: {len(run_rows)}\n")
            f.write(f"Seeds: {repr(result['seeds'])}\n")
            f.write(f"Average validation score ({avg['metric_name']}): {avg['val_score']:.6f}\n")
            f.write(f"Average test score ({avg['metric_name']}): {avg['test_score']:.6f}\n")
            f.write(f"Average validation accuracy: {avg['val_acc']:.6f}\n")
            f.write(f"Average test accuracy: {avg['test_acc']:.6f}\n")
            f.write(f"Average evaluations: {avg['evaluations']:.2f}\n")
            f.write(f"Average runtime seconds: {avg['runtime_seconds']:.6f}\n")

            f.write("\nBest Result Per Run\n")
            f.write(
                "run,seed,runtime_seconds,evaluations,metric_name,"
                "best_val_score,best_test_score,best_val_acc,best_test_acc,best_point\n"
            )
            for row in run_rows:
                best = row["best"]
                f.write(
                    ",".join([
                        str(row["run"]),
                        str(row["seed"]),
                        f"{row['runtime_seconds']:.6f}",
                        str(row["evaluations"]),
                        str(best["metric_name"]),
                        f"{best['val_score']:.6f}",
                        f"{best['test_score']:.6f}",
                        f"{best['val_acc']:.6f}",
                        f"{best['test_acc']:.6f}",
                        repr(row["best_point"]),
                    ])
                    + "\n"
                )

            f.write("\nEvaluated Points History By Run\n")
            for row in run_rows:
                f.write(f"\nRun {row['run']} | seed={row['seed']}\n")
                f.write(
                    "rank,stage,score,metric_name,val_score,test_score,val_acc,test_acc,point\n"
                )
                for rank, hist_row in enumerate(row["history"], start=1):
                    m = hist_row.get("metrics", {})
                    f.write(
                        ",".join([
                            str(rank),
                            str(hist_row.get("stage", "")),
                            f"{float(hist_row.get('score', 0.0)):.6f}",
                            str(m.get("metric_name", result["metric"])),
                            f"{float(m.get('val_score', 0.0)):.6f}",
                            f"{float(m.get('test_score', 0.0)):.6f}",
                            f"{float(m.get('val_acc', 0.0)):.6f}",
                            f"{float(m.get('test_acc', 0.0)):.6f}",
                            repr(hist_row.get("point")),
                        ])
                        + "\n"
                    )

    return report_path


# ---------------------------------------------------------------------------
# Method runners (work off a pre-built evaluator)
# ---------------------------------------------------------------------------

def _run_ucb_for_dataset(dataset_run, evaluator, *, random_state, budget, ucb_kwargs):
    from HPO_feb.experiments.sensitivity import filter_search_space_by_adjacent_sensitivity

    print(f"Running UCB search on dataset: {dataset_run['dataset_path']}")
    total_materialization_budget = int(max(ucb_kwargs["materialization_budget"], 1))
    if total_materialization_budget <= 1:
        sensitivity_budget = 1
        search_budget = 1
    else:
        sensitivity_budget = max(1, min(total_materialization_budget - 1, int(np.floor(0.35 * total_materialization_budget))))
        search_budget = max(1, total_materialization_budget - sensitivity_budget)

    print(
        f"[MaterializationBudget] total={total_materialization_budget} | "
        f"sensitivity={sensitivity_budget} | ucb_search={search_budget}"
    )
    filter_result = filter_search_space_by_adjacent_sensitivity(
        dataset_run["search_space"], evaluator,
        random_state=random_state,
        emd_threshold=0.05,
        beam_width=ucb_kwargs["beam_width"],
        materialization_budget=sensitivity_budget,
    )
    filtered_space = filter_result["search_space"]
    print(
        f"[SensitivityFilter] dataset={dataset_run['dataset_path']} | "
        f"metric={filter_result['metric_name']} | "
        f"beam_width={filter_result.get('beam_width', 'n/a')} | "
        f"sensitivity_budget={filter_result.get('sensitivity_materialization_budget', 'n/a')} | "
        f"estimated_materializations={filter_result.get('estimated_sensitivity_materializations', 'n/a')} | "
        f"search_space {filter_result['original_size']} -> {filter_result['filtered_size']}"
    )
    if filter_result.get("filter_skipped_reason"):
        print(
            "[SensitivityFilter] skipped adjacent sensitivity filtering: "
            f"{filter_result['filter_skipped_reason']}"
        )
    if filter_result["used_original_space"]:
        print("[SensitivityFilter] warning: filtered space was empty, using original search space.")
    for row in filter_result["selected_by_operator"]:
        print(
            f"[SensitivityFilter] op#{row['operator_index']} {row['operator']} | "
            f"selected {row['selected_count']}/{row['num_total_values']} values | "
            f"planned={row.get('planned_num_values', row['num_total_values'])} | "
            f"beam={row.get('beam_size_after_selection', 'n/a')} | "
            f"values: {row['selected_values']}"
        )

    return ucb_cluster_search(
        filtered_space, evaluator,
        budget=budget,
        random_state=random_state,
        materialization_budget=search_budget,
        initial_clusters=ucb_kwargs["initial_clusters"],
        initial_per_cluster=ucb_kwargs["initial_per_cluster"],
        refine_clusters=ucb_kwargs["refine_clusters"],
        refine_per_cluster=ucb_kwargs["refine_per_cluster"],
        ucb_c=ucb_kwargs["ucb_c"],
    )


def _run_guided_ucb_for_dataset(dataset_run, evaluator, *, random_state, budget, ucb_kwargs):
    from HPO_feb.experiments.sensitivity import filter_search_space_by_adjacent_sensitivity

    print(f"Running guided UCB search on dataset: {dataset_run['dataset_path']}")
    total_materialization_budget = int(max(ucb_kwargs["materialization_budget"], 1))
    if total_materialization_budget <= 1:
        sensitivity_budget = 1
        search_budget = 1
    else:
        sensitivity_budget = max(
            1,
            min(total_materialization_budget - 1, int(np.floor(0.35 * total_materialization_budget))),
        )
        search_budget = max(1, total_materialization_budget - sensitivity_budget)

    print(
        f"[MaterializationBudget] total={total_materialization_budget} | "
        f"sensitivity={sensitivity_budget} | guided_ucb_search={search_budget}"
    )
    filter_result = filter_search_space_by_adjacent_sensitivity(
        dataset_run["search_space"], evaluator,
        random_state=random_state,
        emd_threshold=ucb_kwargs["emd_threshold"],
        beam_width=ucb_kwargs["beam_width"],
        materialization_budget=sensitivity_budget,
    )
    filtered_space = filter_result["search_space"]
    print(
        f"[SensitivityFilter] dataset={dataset_run['dataset_path']} | "
        f"search_space {filter_result['original_size']} -> {filter_result['filtered_size']} | "
        f"sensitivity_budget={filter_result.get('sensitivity_materialization_budget', 'n/a')}"
    )
    if filter_result["used_original_space"]:
        print("[SensitivityFilter] warning: filtered space was empty, using original search space.")

    return guided_ucb_cluster_search(
        filtered_space, evaluator,
        budget=budget,
        random_state=random_state,
        materialization_budget=search_budget,
        initial_clusters=ucb_kwargs["initial_clusters"],
        initial_per_cluster=ucb_kwargs["initial_per_cluster"],
        refine_clusters=ucb_kwargs["refine_clusters"],
        refine_per_cluster=ucb_kwargs["refine_per_cluster"],
        ucb_c=ucb_kwargs["ucb_c"],
        acq_beta=ucb_kwargs["acq_beta"],
        rf_estimators=ucb_kwargs["rf_estimators"],
        rf_max_depth=ucb_kwargs["rf_max_depth"],
        cluster_predictor=ucb_kwargs["cluster_predictor"],
    )


def _run_guided_ucb_fullspace_for_dataset(dataset_run, evaluator, *, random_state, budget, ucb_kwargs):
    print(f"Running guided UCB full-space ablation on dataset: {dataset_run['dataset_path']}")
    total_materialization_budget = int(max(ucb_kwargs["materialization_budget"], 1))
    print(
        f"[MaterializationBudget] total={total_materialization_budget} | "
        "sensitivity=0 | guided_ucb_search="
        f"{total_materialization_budget}"
    )
    print(
        f"[SensitivityFilter] skipped for ablation | "
        f"search_space {len(dataset_run['search_space'])} -> {len(dataset_run['search_space'])}"
    )

    return guided_ucb_cluster_search(
        dataset_run["search_space"], evaluator,
        budget=budget,
        random_state=random_state,
        materialization_budget=total_materialization_budget,
        initial_clusters=ucb_kwargs["initial_clusters"],
        initial_per_cluster=ucb_kwargs["initial_per_cluster"],
        refine_clusters=ucb_kwargs["refine_clusters"],
        refine_per_cluster=ucb_kwargs["refine_per_cluster"],
        ucb_c=ucb_kwargs["ucb_c"],
        acq_beta=ucb_kwargs["acq_beta"],
        rf_estimators=ucb_kwargs["rf_estimators"],
        rf_max_depth=ucb_kwargs["rf_max_depth"],
        cluster_predictor=ucb_kwargs["cluster_predictor"],
    )


def _run_bo_for_dataset(dataset_run, evaluator, *, random_state, initial_random_state, budget, bo_kwargs):
    print(f"Running BO search on dataset: {dataset_run['dataset_path']}")
    evaluator.reset_caches()
    start = time.perf_counter()
    best_point, best_score, history = bayes_rf_search(
        dataset_run["search_space"], evaluator,
        budget=budget, random_state=random_state,
        initial_random_state=initial_random_state, **bo_kwargs,
    )
    runtime = time.perf_counter() - start
    return best_point, best_score, history, runtime


def _run_smac3_for_dataset(dataset_run, evaluator, *, random_state, budget):
    print(f"Running SMAC3 search on dataset: {dataset_run['dataset_path']}")
    evaluator.random_state = random_state
    evaluator.reset_caches()
    start = time.perf_counter()
    best_point, best_score, history = smac3_search(
        dataset_run["search_space"], evaluator,
        budget=budget, random_state=random_state,
    )
    runtime = time.perf_counter() - start
    return best_point, best_score, history, runtime


def _run_vanilla_bo_for_dataset(
    dataset_run, evaluator, *, random_state, initial_random_state,
    budget, initial_sample, xi,
):
    print(f"Running vanilla GP-BO search on dataset: {dataset_run['dataset_path']}")
    evaluator.reset_caches()
    start = time.perf_counter()
    best_point, best_score, history = vanilla_gp_bo_search(
        dataset_run["search_space"], evaluator,
        budget=budget,
        random_state=random_state,
        initial_random_state=initial_random_state,
        initial_sample=initial_sample,
        xi=xi,
    )
    runtime = time.perf_counter() - start
    return best_point, best_score, history, runtime


def _run_gpt_for_dataset(
    dataset_run, evaluator, *, random_state, budget, model, reasoning_effort,
    sample_rows, sample_once, max_input_chars, print_api, initial_history=None,
    checkpoint_callback=None, compact_mode=False,
):
    print(f"Running GPT sequential search on dataset: {dataset_run['dataset_path']}")
    evaluator.random_state = random_state
    evaluator.reset_caches()
    start = time.perf_counter()
    best_point, best_score, history = gpt_sequential_search(
        dataset_run["search_space"],
        evaluator,
        budget=budget,
        model=model,
        reasoning_effort=reasoning_effort,
        sample_rows=sample_rows,
        sample_once=sample_once,
        max_input_chars=max_input_chars,
        print_api=print_api,
        random_state=random_state,
        initial_history=initial_history,
        concise_chain=bool(initial_history) or compact_mode,
        compact_mode=compact_mode,
        checkpoint_callback=checkpoint_callback,
    )
    runtime = time.perf_counter() - start
    return best_point, best_score, history, runtime


def _run_claude_for_dataset(
    dataset_run, evaluator, *, random_state, budget, model, max_tokens,
    sample_rows, sample_once, max_input_chars, print_api
):
    print(f"Running Claude sequential search on dataset: {dataset_run['dataset_path']}")
    evaluator.random_state = random_state
    evaluator.reset_caches()
    start = time.perf_counter()
    best_point, best_score, history = claude_sequential_search(
        dataset_run["search_space"],
        evaluator,
        budget=budget,
        model=model,
        max_tokens=max_tokens,
        sample_rows=sample_rows,
        sample_once=sample_once,
        max_input_chars=max_input_chars,
        random_state=random_state,
        print_api=print_api,
    )
    runtime = time.perf_counter() - start
    return best_point, best_score, history, runtime


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------

def run_default_experiment(
    dataset_configs,
    *,
    method="ucb",
    random_state=42,
    budget=None,
    materialization_budget=None,
    retraining_experiment=False,
    emd_threshold=None,
    initial_clusters=3,
    initial_per_cluster=2,
    refine_clusters=2,
    refine_per_cluster=2,
    ucb_c=1.0,
    bo_initial_sample=20,
    bo_acq_beta=1.0,
    bo_rf_estimators=300,
    bo_rf_max_depth=None,
    cluster_predictor="rf",
    bo_runs=1,
    vanilla_bo_xi=0.01,
    gpt_model="gpt-5.6-terra",
    gpt_reasoning_effort="medium",
    gpt_sample_rows=1000,
    gpt_sample_once=False,
    gpt_max_input_chars=2_000_000,
    gpt_print_api=False,
    gpt_runs=1,
    gpt_resume_budget=None,
    gpt_compact=False,
    claude_model="claude-opus-4-8",
    claude_max_tokens=4096,
    claude_sample_rows=0,
    claude_sample_once=False,
    claude_max_input_chars=2_000_000,
    claude_print_api=False,
    claude_runs=1,
    output_dir="plots",
):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bo_kwargs = dict(
        initial_sample=bo_initial_sample,
        acq_beta=bo_acq_beta,
        rf_estimators=bo_rf_estimators,
        rf_max_depth=bo_rf_max_depth,
    )

    summary_rows = []
    for dataset_config in dataset_configs:
        dataset_run = _resolve_dataset_run(dataset_config)
        tag = dataset_run["tag"]
        uses_guided_config = method in {"guided_ucb", "guided_ucb_fullspace"}
        effective_budget = int(
            budget if budget is not None
            else (
                dataset_run["retraining_budget"]
                if uses_guided_config and dataset_run["retraining_budget"] is not None
                else 4
            )
        )
        effective_bo_initial_sample = (
            int(np.ceil(effective_budget / 3.0))
            if retraining_experiment and method in {"bo", "vanilla_bo"}
            else int(bo_initial_sample)
        )
        effective_bo_kwargs = dict(bo_kwargs)
        effective_bo_kwargs["initial_sample"] = effective_bo_initial_sample
        effective_materialization_budget = int(
            materialization_budget if materialization_budget is not None
            else (
                dataset_run["materialization_budget"]
                if uses_guided_config and dataset_run["materialization_budget"] is not None
                else 100
            )
        )
        effective_emd_threshold = float(
            emd_threshold if emd_threshold is not None
            else (
                dataset_run["emd_threshold"]
                if uses_guided_config and dataset_run["emd_threshold"] is not None
                else 0.1
            )
        )
        ucb_kwargs = dict(
            materialization_budget=effective_materialization_budget,
            emd_threshold=effective_emd_threshold,
            beam_width=10,
            initial_clusters=initial_clusters,
            initial_per_cluster=initial_per_cluster,
            refine_clusters=refine_clusters,
            refine_per_cluster=refine_per_cluster,
            ucb_c=ucb_c,
            acq_beta=bo_acq_beta,
            rf_estimators=bo_rf_estimators,
            rf_max_depth=bo_rf_max_depth,
            cluster_predictor=cluster_predictor,
        )
        if uses_guided_config:
            print(
                "[GuidedUCBConfig] "
                f"materialization_budget={effective_materialization_budget} | "
                f"retraining_budget={effective_budget} | "
                f"emd_threshold={effective_emd_threshold}"
            )

        if method == "ucb":
            if effective_materialization_budget < 2:
                raise ValueError(
                    "materialization_budget must be >= 2 for UCB, got "
                    f"{effective_materialization_budget}"
                )
            evaluator = _build_evaluator(dataset_run, random_state=random_state)
            best_point, best_score, history = _run_ucb_for_dataset(
                dataset_run, evaluator,
                random_state=random_state, budget=effective_budget, ucb_kwargs=ucb_kwargs,
            )
            best = _best_history_metrics(history)
            print(
                f"Best val {best['metric_name']}: {best['val_score']:.4f} | "
                f"best test {best['metric_name']}: {best['test_score']:.4f} | "
                f"val acc: {best['val_acc']:.4f} | test acc: {best['test_acc']:.4f} | "
                f"evals: {len(history)}"
            )

            _write_history_csv(history, out_dir / f"{method}_history_{tag}.csv")
            summary_rows.append({
                "dataset": dataset_run["dataset_path"],
                "tag": tag,
                "metric_name": best["metric_name"],
                "best_val_score": best["val_score"],
                "best_test_score": best["test_score"],
                "best_val_acc": best["val_acc"],
                "best_test_acc": best["test_acc"],
                "best_score": float(best_score),
                "best_point": repr(best_point),
                "evaluations": len(history),
            })

        elif method in {"guided_ucb", "guided_ucb_fullspace"}:
            if effective_materialization_budget < 2:
                raise ValueError(
                    f"materialization_budget must be >= 2 for {method}, "
                    f"got {effective_materialization_budget}"
                )
            metric_results = []
            for metric in dataset_run["metrics"]:
                metric_run = dict(dataset_run)
                metric_run["metric"] = metric
                log_label = "GuidedUCBFullSpace" if method == "guided_ucb_fullspace" else "GuidedUCB"
                print(f"[{log_label}] Starting metric: {metric}")
                evaluator = _build_evaluator(metric_run, random_state=random_state)
                metric_start = time.perf_counter()
                if method == "guided_ucb_fullspace":
                    best_point, best_score, history, comparison_rows = _run_guided_ucb_fullspace_for_dataset(
                        metric_run, evaluator,
                        random_state=random_state, budget=effective_budget, ucb_kwargs=ucb_kwargs,
                    )
                else:
                    best_point, best_score, history, comparison_rows = _run_guided_ucb_for_dataset(
                        metric_run, evaluator,
                        random_state=random_state, budget=effective_budget, ucb_kwargs=ucb_kwargs,
                    )
                runtime = time.perf_counter() - metric_start
                best = _best_history_metrics(history)

                method_hits = {}
                method_totals = {}
                for row in comparison_rows:
                    method_name = str(row.get("method", ""))
                    method_hits[method_name] = method_hits.get(method_name, 0) + int(row.get("is_good_hit", 0))
                    method_totals[method_name] = method_totals.get(method_name, 0) + 1

                predictor_name = ucb_kwargs["cluster_predictor"]
                predictor_hits = method_hits.get(predictor_name, 0)
                predictor_total = method_totals.get(predictor_name, 0)
                predictor_hit_rate = (
                    float(predictor_hits / predictor_total) if predictor_total else 0.0
                )

                print(
                    f"[{log_label}] metric={metric} | "
                    f"best val {best['metric_name']}: {best['val_score']:.4f} | "
                    f"best test {best['metric_name']}: {best['test_score']:.4f} | "
                    f"{predictor_name} hit-rate: {predictor_hits}/{predictor_total} "
                    f"({predictor_hit_rate:.3f}) | "
                    f"runtime: {runtime:.2f}s"
                )

                metric_results.append({
                    "metric": metric,
                    "best": best,
                    "best_point": best_point,
                    "best_score": float(best_score),
                    "history": history,
                    "comparison_rows": comparison_rows,
                    "cluster_predictor": predictor_name,
                    "predictor_hit_rate": predictor_hit_rate,
                    "predictor_hits": predictor_hits,
                    "predictor_suggestions": predictor_total,
                    "runtime_seconds": runtime,
                })

            report_method = "guided_ucb_fullspace" if method == "guided_ucb_fullspace" else "guided_ucb"
            report_suffix = "guideducb_fullspace" if method == "guided_ucb_fullspace" else "guideducb"
            if cluster_predictor != "rf":
                report_suffix += f"_{cluster_predictor}"
            report_path = _write_guided_dataset_report(
                dataset_run,
                metric_results,
                output_dir="results",
                method=report_method,
                file_suffix=report_suffix,
                materialization_budget=effective_materialization_budget,
                retraining_budget=effective_budget,
                retraining_experiment=retraining_experiment,
            )
            print(f"[{log_label}] Saved combined dataset report: {report_path}")

        elif method in {"bo", "smac3", "vanilla_bo", "gpt", "claude"}:
            if method == "gpt":
                method_runs = int(gpt_runs)
            elif method == "claude":
                method_runs = int(claude_runs)
            else:
                method_runs = int(bo_runs)
            if method_runs < 1:
                raise ValueError(f"runs must be >= 1 for {method}, got {method_runs}")
            if method_runs == 1:
                run_seeds = [int(random_state)]
            else:
                rng = np.random.default_rng(int(random_state))
                run_seeds = [int(s) for s in rng.integers(0, 2_147_483_647, size=method_runs)]

            metric_results = []
            for metric in dataset_run["metrics"]:
                metric_run = dict(dataset_run)
                metric_run["metric"] = metric
                log_label = method.upper()
                print(f"[{log_label}] Starting metric: {metric}")

                # Build evaluator once per metric with a fixed split_random_state so train/val/test are stable.
                evaluator = _build_evaluator(
                    metric_run, random_state=int(random_state),
                    split_random_state=int(random_state),
                )

                run_result_rows = []
                run_best_rows = []
                all_history_sizes = []
                all_runtime_seconds = []
                for run_idx, run_seed in enumerate(run_seeds, start=1):
                    seed_label = "initial-point seed" if method in {"bo", "vanilla_bo"} else "seed"
                    print(
                        f"[{log_label}] metric={metric} | run {run_idx}/{len(run_seeds)} "
                        f"{seed_label}={run_seed}"
                    )
                    if method == "bo":
                        best_point, best_score, history, runtime = _run_bo_for_dataset(
                            metric_run, evaluator,
                            random_state=int(random_state),
                            initial_random_state=run_seed,
                            budget=effective_budget,
                            bo_kwargs=effective_bo_kwargs,
                        )
                    elif method == "smac3":
                        best_point, best_score, history, runtime = _run_smac3_for_dataset(
                            metric_run, evaluator,
                            random_state=run_seed, budget=effective_budget,
                        )
                    elif method == "vanilla_bo":
                        best_point, best_score, history, runtime = _run_vanilla_bo_for_dataset(
                            metric_run, evaluator,
                            random_state=int(random_state),
                            initial_random_state=run_seed,
                            budget=effective_budget,
                            initial_sample=effective_bo_initial_sample,
                            xi=vanilla_bo_xi,
                        )
                    elif method == "gpt":
                        initial_history = None
                        checkpoint_path = None
                        effective_gpt_sample_rows = int(gpt_sample_rows)
                        if gpt_resume_budget is not None:
                            resume_budget = int(gpt_resume_budget)
                            if resume_budget >= effective_budget:
                                raise ValueError(
                                    "--gpt-resume-budget must be smaller than the target budget"
                                )
                            model_tag = _model_file_tag(dataset_run)
                            run_suffix = "" if len(run_seeds) == 1 else f"_run{run_idx}"
                            source_path = out_dir / (
                                f"gpt_history_{tag}_{metric}_r{resume_budget}_{model_tag}"
                                f"{run_suffix}.csv"
                            )
                            checkpoint_path = out_dir / (
                                f"gpt_history_{tag}_{metric}_r{effective_budget}_{model_tag}"
                                f"{run_suffix}.csv"
                            )
                            load_path = checkpoint_path if checkpoint_path.is_file() else source_path
                            if not load_path.is_file():
                                raise FileNotFoundError(
                                    f"GPT resume history not found: {source_path}"
                                )
                            initial_history = _read_gpt_history_csv(load_path)
                            if len(initial_history) < resume_budget:
                                raise ValueError(
                                    f"GPT resume history {load_path} has only "
                                    f"{len(initial_history)} evaluations; expected at least {resume_budget}"
                                )
                            if len(initial_history) > effective_budget:
                                raise ValueError(
                                    f"GPT checkpoint {load_path} exceeds target budget {effective_budget}"
                                )
                            print(
                                f"[GPT Resume] loaded {len(initial_history)} evaluations "
                                f"from {load_path}"
                            )
                            source_sample_rows = int(
                                initial_history[0].get("requested_sample_rows", 0)
                            )
                            if source_sample_rows > 0:
                                effective_gpt_sample_rows = source_sample_rows
                            print(
                                "[GPT Resume] reproducing the source run's training "
                                f"sample with {effective_gpt_sample_rows} rows"
                            )
                        best_point, best_score, history, runtime = _run_gpt_for_dataset(
                            metric_run,
                            evaluator,
                            random_state=run_seed,
                            budget=effective_budget,
                            model=gpt_model,
                            reasoning_effort=gpt_reasoning_effort,
                            sample_rows=effective_gpt_sample_rows,
                            sample_once=gpt_sample_once,
                            max_input_chars=gpt_max_input_chars,
                            print_api=gpt_print_api,
                            initial_history=initial_history,
                            checkpoint_callback=(
                                (lambda rows, path=checkpoint_path: _write_history_csv(rows, path))
                                if checkpoint_path is not None else None
                            ),
                            compact_mode=gpt_compact,
                        )
                    else:
                        best_point, best_score, history, runtime = _run_claude_for_dataset(
                            metric_run,
                            evaluator,
                            random_state=run_seed,
                            budget=effective_budget,
                            model=claude_model,
                            max_tokens=claude_max_tokens,
                            sample_rows=claude_sample_rows,
                            sample_once=claude_sample_once,
                            max_input_chars=claude_max_input_chars,
                            print_api=claude_print_api,
                        )
                    best = _best_history_metrics(history)
                    run_best_rows.append(best)
                    all_history_sizes.append(len(history))
                    all_runtime_seconds.append(float(runtime))
                    run_result_rows.append({
                        "run": run_idx,
                        "seed": run_seed,
                        "best": best,
                        "best_point": best_point,
                        "best_score": float(best_score),
                        "history": history,
                        "evaluations": len(history),
                        "runtime_seconds": float(runtime),
                    })
                    print(f"[{log_label}] metric={metric} | run {run_idx} runtime after data load: {runtime:.2f} seconds")

                    summary_rows.append({
                        "dataset": dataset_run["dataset_path"],
                        "tag": tag,
                        "model": dataset_run["model_spec"]["name"],
                        "row_type": "run",
                        "run": run_idx,
                        "seed": run_seed,
                        "metric_name": best["metric_name"],
                        "best_val_score": best["val_score"],
                        "best_test_score": best["test_score"],
                        "best_test_acc": best["test_acc"],
                        "best_point": repr(best_point),
                        "evaluations": len(history),
                        "runs": len(run_seeds),
                        "seeds": repr(run_seeds),
                        "runtime_seconds": float(runtime),
                        "avg_runtime_seconds": "",
                    })

                    model_tag = _model_file_tag(dataset_run)
                    history_budget_suffix = (
                        f"_r{effective_budget}" if retraining_experiment else ""
                    )
                    hist_name = (
                        f"{method}_history_{tag}_{metric}{history_budget_suffix}_{model_tag}.csv"
                        if len(run_seeds) == 1
                        else f"{method}_history_{tag}_{metric}{history_budget_suffix}_{model_tag}_run{run_idx}.csv"
                    )
                    _write_history_csv(history, out_dir / hist_name)

                metric_name = str(run_best_rows[0]["metric_name"]) if run_best_rows else metric
                avg = lambda key: float(np.mean([r[key] for r in run_best_rows])) if run_best_rows else 0.0
                avg_evals = float(np.mean(all_history_sizes)) if all_history_sizes else 0.0
                avg_runtime = float(np.mean(all_runtime_seconds)) if all_runtime_seconds else 0.0

                print(
                    f"[{log_label}] metric={metric} | avg over {len(run_seeds)} runs | "
                    f"best val {metric_name}: {avg('val_score'):.4f} | "
                    f"best test {metric_name}: {avg('test_score'):.4f} | "
                    f"avg runtime after data load: {avg_runtime:.2f}s"
                )

                summary_rows.append({
                    "dataset": dataset_run["dataset_path"],
                    "tag": tag,
                    "model": dataset_run["model_spec"]["name"],
                    "row_type": "average",
                    "run": "average",
                    "seed": "",
                    "metric_name": metric_name,
                    "best_val_score": avg("val_score"),
                    "best_test_score": avg("test_score"),
                    "best_test_acc": avg("test_acc"),
                    "best_point": "",
                    "evaluations": int(avg_evals),
                    "runs": len(run_seeds),
                    "seeds": repr(run_seeds),
                    "runtime_seconds": "",
                    "avg_runtime_seconds": avg_runtime,
                })

                metric_results.append({
                    "metric": metric,
                    "seeds": run_seeds,
                    "runs": run_result_rows,
                    "average": {
                        "metric_name": metric_name,
                        "val_score": avg("val_score"),
                        "test_score": avg("test_score"),
                        "val_acc": avg("val_acc"),
                        "test_acc": avg("test_acc"),
                        "evaluations": avg_evals,
                        "runtime_seconds": avg_runtime,
                    },
                })

            report_path = _write_bo_dataset_report(
                dataset_run,
                metric_results,
                output_dir="results",
                method=method,
                retraining_budget=effective_budget,
                retraining_experiment=retraining_experiment,
            )
            print(f"[{method.upper()}] Saved combined dataset report: {report_path}")
        else:
            raise ValueError(f"Unsupported method: {method}")

    if method in {"guided_ucb", "guided_ucb_fullspace"}:
        return

    budget_suffix = f"_r{int(budget)}" if retraining_experiment else ""
    summary_csv = out_dir / f"{method}_summary{budget_suffix}.csv"
    if method in {"bo", "smac3", "vanilla_bo", "gpt", "claude"}:
        fieldnames = [
            "dataset", "tag", "model", "row_type", "run", "seed", "metric_name",
            "best_val_score", "best_test_score", "best_test_acc",
            "evaluations", "best_point", "runs", "seeds",
            "runtime_seconds", "avg_runtime_seconds",
        ]
    elif method in {"guided_ucb", "guided_ucb_fullspace"}:
        fieldnames = [
            "dataset", "tag", "metric_name",
            "best_val_score", "best_test_score", "best_val_acc", "best_test_acc",
            "best_score", "evaluations", "best_point", "runs", "seeds",
            "rf_hit_rate", "rf_hits", "rf_suggestions",
            "runtime_seconds", "avg_runtime_seconds",
        ]
    else:
        fieldnames = [
            "dataset", "tag", "metric_name",
            "best_val_score", "best_test_score", "best_val_acc", "best_test_acc",
            "best_score", "evaluations", "best_point", "runs", "seeds", "best_test_acc_std",
            "runtime_seconds", "avg_runtime_seconds",
        ]
    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            row.setdefault("runs", 1)
            row.setdefault("seeds", repr([int(random_state)]))
            row.setdefault("runtime_seconds", "")
            row.setdefault("avg_runtime_seconds", "")
            if "best_test_acc_std" in fieldnames:
                row.setdefault("best_test_acc_std", 0.0)
            writer.writerow(row)
    print(f"Saved summary CSV: {summary_csv}")


# ---------------------------------------------------------------------------
# Sensitivity analysis (separate from HPO search)
# ---------------------------------------------------------------------------

def _run_sensitivity(args, dataset_run):
    from HPO_feb.experiments.sensitivity import (
        run_operator_sensitivity,
        sample_top_points_from_adjacent_sensitivity,
    )

    print(f"Running operator sensitivity on dataset: {dataset_run['dataset_path']}")
    evaluator = _build_evaluator(dataset_run, random_state=args.seed)
    run_operator_sensitivity(
        dataset_run["dataset_path"],
        dataset_run["search_space"],
        evaluator,
        random_state=args.seed,
        output_dir=args.sensitivity_output_dir,
        distance_mode=args.sensitivity_distance_mode,
    )

    if args.sensitivity_sample_top_k > 0:
        sensitivity_dir = Path(args.sensitivity_output_dir) / f"sensitivity_{dataset_run['tag']}"
        sample_top_points_from_adjacent_sensitivity(sensitivity_dir, top_k=args.sensitivity_sample_top_k)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run HPO_feb search experiments (UCB or BO). "
                    "Model, metric, and split settings are read from the dataset JSON config."
    )
    parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        help=(
            "Dataset name or dataset-config path (repeatable), e.g. 'secom' or '/path/info.json'. "
            "If omitted, DEFAULT_DATASET_NAMES in runner.py is used. Raw dataset paths are also "
            "accepted and will use the code-level defaults in runner.py."
        ),
    )
    parser.add_argument(
        "--method",
        choices=["ucb", "guided_ucb", "guided_ucb_fullspace", "bo", "smac3", "vanilla_bo", "gpt", "claude"],
        default="ucb",
        help="Search baseline to run.",
    )
    parser.add_argument(
        "--budget", "--retraining-budget",
        dest="budget",
        type=int,
        default=4,
        help=(
            "Total evaluations/retraining budget. For Guided UCB, overrides "
            "'retraining_budget' in info.json; otherwise the config value or 4 is used."
        ),
    )
    parser.add_argument(
        "--materialization-budget", type=int, default=None,
        help=(
            "Total UCB materialization budget. For Guided UCB, overrides "
            "'materialization_budget' in info.json; otherwise the config value or "
            "100 is used."
        ),
    )
    parser.add_argument(
        "--retraining-experiment",
        action="store_true",
        help=(
            "Mark this as a retraining-budget study. Report, history, and summary "
            "filenames include an '_r<retraining-budget>' suffix when enabled; "
            "BO initial samples are ceil(retraining_budget / 3)."
        ),
    )
    parser.add_argument(
        "--emd-threshold",
        type=float,
        default=None,
        help=(
            "Guided UCB sensitivity-filter EMD threshold. Overrides "
            "'emd_threshold' in info.json; otherwise the config value or 0.1 is used."
        ),
    )
    parser.add_argument("--initial-clusters", type=int, default=2)
    parser.add_argument("--initial-per-cluster", type=int, default=2)
    parser.add_argument("--refine-clusters", type=int, default=2)
    parser.add_argument("--refine-per-cluster", type=int, default=2)
    parser.add_argument("--ucb-c", type=float, default=1.0)
    parser.add_argument(
        "--bo-initial-sample", type=int, default=2,
        help="BO-only override for initial sampled points.",
    )
    parser.add_argument("--bo-acq-beta", type=float, default=1.0)
    parser.add_argument("--bo-rf-estimators", type=int, default=300)
    parser.add_argument("--bo-rf-max-depth", type=int, default=None)
    parser.add_argument(
        "--cluster-predictor",
        choices=["rf", "catboost"],
        default="rf",
        help=(
            "Classifier used by Guided UCB to predict good-cluster membership. "
            "The default 'rf' preserves existing behavior; 'catboost' models "
            "numeric and categorical pipeline parameters separately."
        ),
    )
    parser.add_argument(
        "--bo-runs", type=int, default=10,
        help="Number of BO runs with different initial-point seeds; model and split seeds stay fixed.",
    )
    parser.add_argument(
        "--vanilla-bo-xi",
        type=float,
        default=0.01,
        help="Expected-improvement exploration offset for --method vanilla_bo.",
    )
    parser.add_argument("--gpt-model", default="gpt-5.6-terra")
    parser.add_argument(
        "--gpt-reasoning-effort",
        choices=["none", "low", "medium", "high", "xhigh", "max"],
        default="medium",
    )
    parser.add_argument(
        "--gpt-sample-rows",
        type=int,
        default=1000,
        help="Number of training rows sent to GPT; use 0 for metadata only.",
    )
    parser.add_argument(
        "--gpt-sample-once",
        action="store_true",
        help=(
            "Send sampled training rows only on trial 1, then use GPT's "
            "compact dataset-insights summary on later trials."
        ),
    )
    parser.add_argument(
        "--gpt-max-input-chars",
        type=int,
        default=2_000_000,
        help=(
            "Approximate serialized-input safety limit. The training-row sample "
            "is reduced deterministically when needed; use 0 to disable."
        ),
    )
    parser.add_argument(
        "--gpt-print-api",
        action="store_true",
        help="Print each GPT request and response (never prints the API key).",
    )
    parser.add_argument("--gpt-runs", type=int, default=1)
    parser.add_argument(
        "--gpt-resume-budget",
        type=int,
        default=None,
        help=(
            "Resume each GPT run from its saved history CSV at this budget. "
            "Only the additional evaluations needed to reach --retraining-budget are run."
        ),
    )
    parser.add_argument(
        "--gpt-compact",
        action="store_true",
        help=(
            "Minimize GPT tokens using coded candidates, compact dataset metadata, "
            "JSON-ID-only responses, and previous-response chaining."
        ),
    )
    parser.add_argument("--claude-model", default="claude-opus-4-8")
    parser.add_argument("--claude-max-tokens", type=int, default=4096)
    parser.add_argument(
        "--claude-sample-rows",
        type=int,
        default=0,
        help="Number of training rows sent to Claude; use 0 for metadata only.",
    )
    parser.add_argument(
        "--claude-sample-once",
        action="store_true",
        help=(
            "Send sampled training rows only on trial 1, then use Claude's "
            "compact dataset-insights summary on later trials."
        ),
    )
    parser.add_argument("--claude-max-input-chars", type=int, default=2_000_000)
    parser.add_argument(
        "--claude-print-api",
        action="store_true",
        help="Print each Claude request and response (never prints the API key).",
    )
    parser.add_argument("--claude-runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="plots")
    parser.add_argument("--sensitivity-analysis", action="store_true",
                        help="Run operator sensitivity analysis instead of HPO search.")
    parser.add_argument("--sensitivity-output-dir", default="plots/sensitivity")
    parser.add_argument("--sensitivity-distance-mode", choices=["base", "adjacent"], default="adjacent")
    parser.add_argument("--sensitivity-sample-top-k", type=int, default=0,
                        help="Select top-K parameter values from existing adjacent-distance CSVs.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    dataset_configs = load_dataset_configs(args)
    start_time = time.perf_counter()

    if args.sensitivity_analysis:
        print("Running sensitivity analysis instead of HPO search.")
        for cfg in dataset_configs:
            _run_sensitivity(args, _resolve_dataset_run(cfg))
        return

    if args.sensitivity_sample_top_k > 0:
        from HPO_feb.experiments.sensitivity import sample_top_points_from_adjacent_sensitivity

        for cfg in dataset_configs:
            dataset_run = _resolve_dataset_run(cfg)
            sensitivity_dir = Path(args.sensitivity_output_dir) / f"sensitivity_{dataset_run['tag']}"
            sample_top_points_from_adjacent_sensitivity(sensitivity_dir, top_k=args.sensitivity_sample_top_k)
        return

    run_default_experiment(
        dataset_configs,
        method=args.method,
        random_state=args.seed,
        budget=args.budget,
        materialization_budget=args.materialization_budget,
        retraining_experiment=args.retraining_experiment,
        emd_threshold=args.emd_threshold,
        initial_clusters=args.initial_clusters,
        initial_per_cluster=args.initial_per_cluster,
        refine_clusters=args.refine_clusters,
        refine_per_cluster=args.refine_per_cluster,
        ucb_c=args.ucb_c,
        bo_initial_sample=args.bo_initial_sample,
        bo_acq_beta=args.bo_acq_beta,
        bo_rf_estimators=args.bo_rf_estimators,
        bo_rf_max_depth=args.bo_rf_max_depth,
        cluster_predictor=args.cluster_predictor,
        bo_runs=args.bo_runs,
        vanilla_bo_xi=args.vanilla_bo_xi,
        gpt_model=args.gpt_model,
        gpt_reasoning_effort=args.gpt_reasoning_effort,
        gpt_sample_rows=args.gpt_sample_rows,
        gpt_sample_once=args.gpt_sample_once,
        gpt_max_input_chars=args.gpt_max_input_chars,
        gpt_print_api=args.gpt_print_api,
        gpt_runs=args.gpt_runs,
        gpt_resume_budget=args.gpt_resume_budget,
        gpt_compact=args.gpt_compact,
        claude_model=args.claude_model,
        claude_max_tokens=args.claude_max_tokens,
        claude_sample_rows=args.claude_sample_rows,
        claude_sample_once=args.claude_sample_once,
        claude_max_input_chars=args.claude_max_input_chars,
        claude_print_api=args.claude_print_api,
        claude_runs=args.claude_runs,
        output_dir=args.output_dir,
    )

    elapsed = time.perf_counter() - start_time
    print(f"Total experiment runtime: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()
