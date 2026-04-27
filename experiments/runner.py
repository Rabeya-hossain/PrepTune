"""Experiment runner: loads dataset configs and runs UCB/Bayes HPO search."""
from __future__ import annotations

import argparse
import csv
import json
import sys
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

from HPO_feb.data import load_and_prepare
from HPO_feb.experiments.dataset_config import load_dataset_config_from_json
from HPO_feb.pipeline import build_pipeline
from HPO_feb.search import run_bayes_search, run_ucb_search


REPO_ROOT = Path(__file__).resolve().parents[2]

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
            "n_estimators": 300, "max_depth": None,
            "min_samples_split": 2, "min_samples_leaf": 1, "n_jobs": -1,
            "class_weight": "balanced",
        },
    },
    "logreg": {
        "name": "logreg",
        "params": {"max_iter": 1000},
    },
    "mlp2_relu100": {
        "name": "mlp2_relu100",
        "params": {"hidden_layer_sizes": (100,), "activation": "relu", "max_iter": 300},
    },
}
def _resolve_model_spec(model: str):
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
        (REPO_ROOT / "data" / name / "info.json").resolve(),
    ])

    for candidate in candidates:
        if candidate.exists():
            return candidate

    attempted = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not find dataset config for '{dataset_name}'. Tried: {attempted}"
    )


def _load_pipeline_spec(spec):
    if isinstance(spec, (list, tuple)):
        return list(spec)
    path = Path(spec)
    if not path.exists():
        raise FileNotFoundError(f"Pipeline spec file not found: {path}")
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text())
    if path.suffix.lower() in {".yml", ".yaml"}:
        try:
            import yaml
        except Exception as exc:
            raise RuntimeError("YAML spec requested but PyYAML is not installed.") from exc
        return yaml.safe_load(path.read_text())
    raise ValueError(f"Unsupported spec format: {path.suffix}")


# ---------------------------------------------------------------------------
# Public utility: run one pipeline on a dataset (no search)
# ---------------------------------------------------------------------------

def run_pipeline_on_dataset(
    dataset,
    pipeline_spec,
    *,
    test_size=0.2,
    val_size=0.2,
    random_state=42,
    cat_imputation="mode",
    cat_encoding="onehot",
):
    spec = _load_pipeline_spec(pipeline_spec)
    dataset = _resolve_dataset_path(dataset)

    Xtr, Xval, Xte, ytr, yval, yte = load_and_prepare(
        dataset,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
        return_feature_parts=False,
        cat_imputation=cat_imputation,
        cat_encoding=cat_encoding,
    )

    pipe = build_pipeline(spec, random_state=random_state)
    out = pipe.fit_transform(np.asarray(Xtr), ytr)
    if out is None:
        return None

    Xtr_t, ytr_t = out
    Xval_t = pipe.transform(np.asarray(Xval))
    Xte_t = pipe.transform(np.asarray(Xte))

    return (
        Xtr_t,
        Xval_t,
        Xte_t,
        ytr_t, yval, yte,
    )


# ---------------------------------------------------------------------------
# Search space / config loading
# ---------------------------------------------------------------------------

# Optional code-level defaults for running alternate baselines without changing
# your existing dataset JSON configs or CLI workflow.
DEFAULT_DATASET_NAMES = [
    # "../baselines/DiffPrep/data/obesity/data.csv",
    "../baselines/DiffPrep/data/wall-robot-navigation/data.csv",
    # "../baselines/DiffPrep/data/ada_prior/data.csv",
    "../baselines/DiffPrep/data/abalone/data.csv",
    "../baselines/DiffPrep/data/pbcseq/data.csv",
    # "../baselines/DiffPrep/data/eeg/data.csv",
    # "../baselines/DiffPrep/data/google/data.csv",
    "../baselines/DiffPrep/data/house_prices/data.csv",
    # "../baselines/DiffPrep/data/page-blocks/data.csv",
    # "../baselines/DiffPrep/data/mozilla4/data.csv",
    # "../baselines/DiffPrep/data/microaggregation2/data.csv",
    # "../baselines/DiffPrep/data/pol/data.csv",
    # "../baselines/DiffPrep/data/avila/data.csv",

]
DEFAULT_MODEL = "logreg"
DEFAULT_METRIC = "accuracy"
DEFAULT_TEST_SIZE = 0.2
DEFAULT_VAL_SIZE = 0.2
DEFAULT_CAT_IMPUTATION = "mode"
DEFAULT_CAT_ENCODING = "onehot"


def build_default_search_space():
    imputation_vals = ["median"]
    normalization_vals = ["standard"]
    return [
        [("imputation", "mean"),("polynomialfeatures", 2),("feature_selection", 40)
        #  ,("polynomialfeatures", 2),
        #  ,("kbins", {"n_bins": 15, "strategy": "quantile"})
        #  ,("feature_selection", fs), ("scaler", "standard"),("kbins", {"n_bins": kb, "strategy": "uniform"})
         ]
        # for im in imputation_vals
        # for fs in range(5, 500, 10)
        # for kb in range(5, 30, 5)
        # for nr in normalization_vals
    ]


DEFAULT_SEARCH_SPACE = build_default_search_space()


def _build_default_dataset_config(dataset_entry: str):
    dataset_path = _resolve_dataset_path(dataset_entry)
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
    return [_load_dataset_config_entry(name) for name in datasets]


def _resolve_dataset_run(dataset_config):
    """Build a normalized run-config from a dataset config dict."""
    dataset_path = _resolve_dataset_path(dataset_config["dataset"])
    search_space = dataset_config.get("search_space")
    if search_space is None:
        search_space = DEFAULT_SEARCH_SPACE
    if search_space is None:
        raise KeyError(
            "Dataset config is missing 'search_space'. Set it in the dataset JSON or "
            "set DEFAULT_SEARCH_SPACE in runner.py."
        )
    return {
        "dataset_path": dataset_path,
        "tag": _dataset_tag(dataset_path),
        "search_space": search_space,
        "model_spec": _resolve_model_spec(str(dataset_config["model"]).strip()),
        "metric": str(dataset_config["metric"]).strip().lower(),
        "test_size": float(dataset_config["test_size"]),
        "val_size": float(dataset_config["val_size"]),
        "cat_imputation": str(dataset_config["cat_imputation"]),
        "cat_encoding": str(dataset_config.get("cat_encoding", DEFAULT_CAT_ENCODING)),
    }


# ---------------------------------------------------------------------------
# Search dispatch
# ---------------------------------------------------------------------------

def _run_ucb(dataset_run, *, random_state, budget, ucb_kwargs):
    print(f"Running UCB search on dataset: {dataset_run['dataset_path']}")
    return run_ucb_search(
        dataset_run["dataset_path"], dataset_run["search_space"], dataset_run["model_spec"],
        test_size=dataset_run["test_size"],
        val_size=dataset_run["val_size"],
        random_state=random_state,
        budget=budget,
        cat_imputation=dataset_run["cat_imputation"],
        cat_encoding=dataset_run["cat_encoding"],
        metric=dataset_run["metric"],
        **ucb_kwargs,
    )


def _run_bo(dataset_run, *, random_state, split_random_state, budget, bo_kwargs):
    print(f"Running BO search on dataset: {dataset_run['dataset_path']}")
    return run_bayes_search(
        dataset_run["dataset_path"], dataset_run["search_space"], dataset_run["model_spec"],
        test_size=dataset_run["test_size"],
        val_size=dataset_run["val_size"],
        random_state=random_state,
        split_random_state=split_random_state,
        budget=budget,
        cat_imputation=dataset_run["cat_imputation"],
        cat_encoding=dataset_run["cat_encoding"],
        metric=dataset_run["metric"],
        **bo_kwargs,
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
        writer.writerow(["stage", "score", "metric_name", "val_score", "test_score", "val_acc", "test_acc", "point"])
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
            ])


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------

def run_default_experiment(
    dataset_configs,
    *,
    method="ucb",
    random_state=42,
    budget=30,
    initial_sample=120,
    initial_clusters=3,
    initial_per_cluster=2,
    refine_clusters=2,
    refine_per_cluster=2,
    ucb_c=1.0,
    bo_initial_sample=20,
    bo_acq_beta=1.0,
    bo_rf_estimators=300,
    bo_rf_max_depth=None,
    bo_runs=1,
    output_dir="plots",
):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ucb_kwargs = dict(
        initial_sample=initial_sample,
        initial_clusters=initial_clusters,
        initial_per_cluster=initial_per_cluster,
        refine_clusters=refine_clusters,
        refine_per_cluster=refine_per_cluster,
        ucb_c=ucb_c,
    )
    bo_kwargs = dict(
        initial_sample=bo_initial_sample,
        acq_beta=bo_acq_beta,
        rf_estimators=bo_rf_estimators,
        rf_max_depth=bo_rf_max_depth,
    )
    bo_split_random_state = int(random_state)

    summary_rows = []
    for dataset_config in dataset_configs:
        dataset_run = _resolve_dataset_run(dataset_config)
        tag = dataset_run["tag"]
        if method == "ucb":
            from HPO_feb.experiments.sensitivity import filter_search_space_by_adjacent_sensitivity

            filter_result = filter_search_space_by_adjacent_sensitivity(
                dataset_run["dataset_path"],
                dataset_run["search_space"],
                model_spec=dataset_run["model_spec"],
                test_size=dataset_run["test_size"],
                val_size=dataset_run["val_size"],
                random_state=random_state,
                cat_imputation=dataset_run["cat_imputation"],
                cat_encoding=dataset_run["cat_encoding"],
                metric=dataset_run["metric"],
                emd_threshold=0.5,
                random_extra_min=2,
                random_extra_max=3,
            )
            dataset_run["search_space"] = filter_result["search_space"]
            print(
                f"[SensitivityFilter] dataset={dataset_run['dataset_path']} | "
                f"metric={filter_result['metric_name']} | "
                f"base_point_index={filter_result['base_point_index']} | "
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
                    f"selected {row['selected_count']}/{row['num_total_values']} values: {row['selected_values']}"
                )

            best_point, best_score, history = _run_ucb(
                dataset_run,
                random_state=random_state,
                budget=budget,
                ucb_kwargs=ucb_kwargs,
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
        elif method == "bo":
            if int(bo_runs) < 1:
                raise ValueError(f"bo_runs must be >= 1, got {bo_runs}")
            if int(bo_runs) == 1:
                run_seeds = [int(random_state)]
            else:
                rng = np.random.default_rng(int(random_state))
                run_seeds = [int(s) for s in rng.integers(0, 2_147_483_647, size=int(bo_runs))]

            run_best_rows = []
            all_best_points = []
            all_best_scores = []
            all_history_sizes = []
            for run_idx, run_seed in enumerate(run_seeds, start=1):
                print(f"[BO] run {run_idx}/{len(run_seeds)} seed={run_seed}")
                best_point, best_score, history = _run_bo(
                    dataset_run,
                    random_state=run_seed,
                    split_random_state=bo_split_random_state,
                    budget=budget,
                    bo_kwargs=bo_kwargs,
                )
                best = _best_history_metrics(history)
                run_best_rows.append(best)
                all_best_points.append(best_point)
                all_best_scores.append(float(best_score))
                all_history_sizes.append(len(history))

                hist_name = f"{method}_history_{tag}.csv" if len(run_seeds) == 1 else f"{method}_history_{tag}_run{run_idx}.csv"
                _write_history_csv(history, out_dir / hist_name)

            metric_name = str(run_best_rows[0]["metric_name"]) if run_best_rows else "accuracy"
            avg_best_val_score = float(np.mean([r["val_score"] for r in run_best_rows])) if run_best_rows else 0.0
            avg_best_test_score = float(np.mean([r["test_score"] for r in run_best_rows])) if run_best_rows else 0.0
            avg_best_val_acc = float(np.mean([r["val_acc"] for r in run_best_rows])) if run_best_rows else 0.0
            avg_best_test_acc = float(np.mean([r["test_acc"] for r in run_best_rows])) if run_best_rows else 0.0

            print(
                f"[BO] avg over {len(run_seeds)} runs | "
                f"best val {metric_name}: {avg_best_val_score:.4f} | "
                f"best test {metric_name}: {avg_best_test_score:.4f} | "
                f"avg best val acc: {avg_best_val_acc:.4f} | avg best test acc: {avg_best_test_acc:.4f}"
            )

            summary_rows.append({
                "dataset": dataset_run["dataset_path"],
                "tag": tag,
                "metric_name": metric_name,
                "best_val_score": avg_best_val_score,
                "best_test_score": avg_best_test_score,
                "best_val_acc": avg_best_val_acc,
                "best_test_acc": avg_best_test_acc,
                "best_score": float(np.mean(all_best_scores)) if all_best_scores else 0.0,
                "best_point": repr(all_best_points[0]) if all_best_points else "None",
                "evaluations": int(np.mean(all_history_sizes)) if all_history_sizes else 0,
                "runs": len(run_seeds),
                "seeds": repr(run_seeds),
                "best_test_acc_std": float(np.std([r["test_acc"] for r in run_best_rows])) if run_best_rows else 0.0,
            })
        else:
            raise ValueError(f"Unsupported method: {method}")

    summary_csv = out_dir / f"{method}_summary.csv"
    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "dataset", "tag", "metric_name",
            "best_val_score", "best_test_score", "best_val_acc", "best_test_acc",
            "best_score", "evaluations", "best_point", "runs", "seeds", "best_test_acc_std",
        ])
        writer.writeheader()
        for row in summary_rows:
            if "runs" not in row:
                row["runs"] = 1
            if "seeds" not in row:
                row["seeds"] = repr([int(random_state)])
            if "best_test_acc_std" not in row:
                row["best_test_acc_std"] = 0.0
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
    run_operator_sensitivity(
        dataset_run["dataset_path"],
        dataset_run["search_space"],
        model_spec=dataset_run["model_spec"],
        test_size=dataset_run["test_size"],
        val_size=dataset_run["val_size"],
        random_state=args.seed,
        cat_imputation=dataset_run["cat_imputation"],
        cat_encoding=dataset_run["cat_encoding"],
        output_dir=args.sensitivity_output_dir,
        distance_mode=args.sensitivity_distance_mode,
        metric=dataset_run["metric"],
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
    parser.add_argument("--method", choices=["ucb", "bo"], default="ucb", help="Search baseline to run.")
    # Shared/UCB search hyper-parameters
    parser.add_argument("--budget", type=int, default=10, help="Total evaluations for the selected method.")
    parser.add_argument(
        "--initial-sample",
        type=int,
        default=50,
        help="Initial sampled points. Used by UCB and also by BO unless --bo-initial-sample is set.",
    )
    parser.add_argument("--initial-clusters", type=int, default=2)
    parser.add_argument("--initial-per-cluster", type=int, default=3)
    parser.add_argument("--refine-clusters", type=int, default=2)
    parser.add_argument("--refine-per-cluster", type=int, default=2)
    parser.add_argument("--ucb-c", type=float, default=1.0)
    # BO hyper-parameters
    parser.add_argument(
        "--bo-initial-sample",
        type=int,
        default=4,
        help="BO-only override for initial sampled points. Defaults to --initial-sample when omitted.",
    )
    parser.add_argument("--bo-acq-beta", type=float, default=1.0)
    parser.add_argument("--bo-rf-estimators", type=int, default=300)
    parser.add_argument("--bo-rf-max-depth", type=int, default=None)
    parser.add_argument("--bo-runs", type=int, default=10, help="Number of BO runs with different seeds.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="plots")
    # Sensitivity analysis flags
    parser.add_argument("--sensitivity-analysis", action="store_true",
                        help="Run operator sensitivity analysis instead of HPO search.")
    parser.add_argument("--sensitivity-output-dir", default="plots/sensitivity")
    parser.add_argument("--sensitivity-distance-mode", choices=["base", "adjacent"], default="adjacent")
    parser.add_argument("--sensitivity-op-indices", nargs=2, type=int, default=None,
                        metavar=("OP_I", "OP_J"))
    parser.add_argument("--sensitivity-max-values-per-operator", type=int, default=None)
    parser.add_argument("--sensitivity-sample-top-k", type=int, default=0,
                        help="Select top-K parameter values from existing adjacent-distance CSVs.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    dataset_configs = load_dataset_configs(args)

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

    bo_initial_sample = args.bo_initial_sample if args.bo_initial_sample is not None else args.initial_sample

    run_default_experiment(
        dataset_configs,
        method=args.method,
        random_state=args.seed,
        budget=args.budget,
        initial_sample=args.initial_sample,
        initial_clusters=args.initial_clusters,
        initial_per_cluster=args.initial_per_cluster,
        refine_clusters=args.refine_clusters,
        refine_per_cluster=args.refine_per_cluster,
        ucb_c=args.ucb_c,
        bo_initial_sample=bo_initial_sample,
        bo_acq_beta=args.bo_acq_beta,
        bo_rf_estimators=args.bo_rf_estimators,
        bo_rf_max_depth=args.bo_rf_max_depth,
        bo_runs=args.bo_runs,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
