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

try:
    from HPO_feb.data import load_and_prepare
    from HPO_feb.pipeline import build_pipeline
    from HPO_feb.search import run_bayes_search, run_ucb_search
except ModuleNotFoundError:
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    from HPO_feb.data import load_and_prepare  # type: ignore
    from HPO_feb.pipeline import build_pipeline  # type: ignore
    from HPO_feb.search import run_bayes_search, run_ucb_search  # type: ignore


REPO_ROOT = Path(__file__).resolve().parents[2]


DEFAULT_MODEL_SPEC = {
    "name": "torch_nn2_relu100",
    "params": {
        "hidden_dim": 100,
        "dropout": 0.1,
        "epochs": 200,
        "patience": 10,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "batch_size": 64,
        "device": "cpu",
    },
}

MODEL_SPECS = {
    "torch_nn2_relu100": DEFAULT_MODEL_SPEC,
    "rf": {
        "name": "rf",
        "params": {
            "n_estimators": 300,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "n_jobs": -1,
        },
    },
    "logreg": {
        "name": "logreg",
        "params": {
            "max_iter": 1000,
        },
    },
    "mlp2_relu100": {
        "name": "mlp2_relu100",
        "params": {
            "hidden_layer_sizes": (100,),
            "activation": "relu",
            "max_iter": 300,
        },
    },
}


def _resolve_model_spec(model: str):
    if model not in MODEL_SPECS:
        raise ValueError(f"Unsupported model: {model}. Choose from: {sorted(MODEL_SPECS)}")
    return MODEL_SPECS[model]


def _load_pipeline_spec(spec):
    if isinstance(spec, (list, tuple)):
        return list(spec)

    path = Path(spec)
    if not path.exists():
        raise FileNotFoundError(f"Pipeline spec file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        return json.loads(path.read_text())
    if suffix in {".yml", ".yaml"}:
        try:
            import yaml
        except Exception as exc:
            raise RuntimeError("YAML spec requested but PyYAML is not installed.") from exc
        return yaml.safe_load(path.read_text())

    raise ValueError(f"Unsupported spec format: {suffix}")


def _resolve_dataset_path(path_str: str) -> str:
    path = Path(path_str)
    if path.exists():
        return str(path)
    candidate = (REPO_ROOT / path_str).resolve()
    if candidate.exists():
        return str(candidate)
    return path_str


def run_pipeline_on_dataset(
    dataset,
    pipeline_spec,
    *,
    test_size=0.2,
    val_size=0.2,
    random_state=42,
    cat_imputation="mode",
):
    spec = _load_pipeline_spec(pipeline_spec)
    dataset = _resolve_dataset_path(dataset)

    Xtr, Xval, Xte, ytr, yval, yte = load_and_prepare(
        dataset,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
        return_feature_parts=True,
        cat_imputation=cat_imputation,
    )

    pipe = build_pipeline(spec, random_state=random_state)

    Xtr_num = np.asarray(Xtr["num"])
    Xval_num = np.asarray(Xval["num"])
    Xte_num = np.asarray(Xte["num"])
    Xtr_cat = np.asarray(Xtr["cat"])
    Xval_cat = np.asarray(Xval["cat"])
    Xte_cat = np.asarray(Xte["cat"])

    out = pipe.fit_transform(Xtr_num, ytr)
    if out is None:
        return None

    Xtr_num_t, ytr_t = out
    Xval_num_t = pipe.transform(Xval_num)
    Xte_num_t = pipe.transform(Xte_num)

    if (
        Xtr_num_t.shape[0] != Xtr_cat.shape[0]
        or Xval_num_t.shape[0] != Xval_cat.shape[0]
        or Xte_num_t.shape[0] != Xte_cat.shape[0]
    ):
        return None

    Xtr_t = np.concatenate([Xtr_num_t, Xtr_cat], axis=1)
    Xval_t = np.concatenate([Xval_num_t, Xval_cat], axis=1)
    Xte_t = np.concatenate([Xte_num_t, Xte_cat], axis=1)

    return Xtr_t, Xval_t, Xte_t, ytr_t, yval, yte


def build_default_search_space():
    imputation_vals = ["mean", "mode", "median"]
    normalization_vals = ["standard", "minmax", "robust", "maxabs"]
    return [
        [
            # ("imputation", im),
            # ("smote", sm),
            # ("zscore", zs),
            # ("polynomialfeatures", 2),
            # ("varianceThreshold", 0.0),
            # ("feature_selection", fs),
            ("discretizer", kb),
            
            ("scaler", nr),
        ]
        # for im in imputation_vals
        # for sm in range(2, 30, 3)
        # for fs in range(5, 200, 10)
        # for zs in np.linspace(1.5, 7.0, 50)
        for kb in range(2, 20, 2)

        for nr in normalization_vals
    ]


def _dataset_tag(path):
    p = Path(path)
    return p.parent.name if p.parent.name else p.stem


def _best_history_metrics(history):
    if not history:
        return {
            "metric_name": "accuracy",
            "val_score": 0.0,
            "test_score": 0.0,
            "val_acc": 0.0,
            "test_acc": 0.0,
        }
    best = max(history, key=lambda h: h["score"])
    metrics = best.get("metrics", {})
    return {
        "metric_name": str(metrics.get("metric_name", "accuracy")),
        "val_score": float(metrics.get("val_score", best["score"])),
        "test_score": float(metrics.get("test_score", 0.0)),
        "val_acc": float(metrics.get("val_acc", 0.0)),
        "test_acc": float(metrics.get("test_acc", 0.0)),
    }


def run_default_experiment(
    datasets,
    *,
    model_spec=None,
    test_size=0.2,
    val_size=0.2,
    random_state=42,
    cat_imputation="mode",
    budget=30,
    initial_sample=120,
    initial_clusters=3,
    initial_per_cluster=2,
    refine_clusters=2,
    refine_per_cluster=2,
    ucb_c=1.0,
    search_method="ucb",
    bo_initial_sample=12,
    bo_xi=0.01,
    bo_n_estimators=200,
    metric="accuracy",
    output_dir="plots",
):
    model_spec = model_spec or DEFAULT_MODEL_SPEC
    search_space = build_default_search_space()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for dataset in datasets:
        dataset_path = _resolve_dataset_path(dataset)
        tag = _dataset_tag(dataset_path)

        method = str(search_method).strip().lower()
        if method == "ucb":
            print(f"Running UCB search on dataset: {dataset_path}")
            best_point, best_score, history = run_ucb_search(
                dataset_path,
                search_space,
                model_spec,
                test_size=test_size,
                val_size=val_size,
                random_state=random_state,
                budget=budget,
                initial_sample=initial_sample,
                initial_clusters=initial_clusters,
                initial_per_cluster=initial_per_cluster,
                refine_clusters=refine_clusters,
                refine_per_cluster=refine_per_cluster,
                ucb_c=ucb_c,
                cat_imputation=cat_imputation,
                metric=metric,
            )
        elif method == "bayes":
            print(f"Running Bayesian optimization on dataset: {dataset_path}")
            best_point, best_score, history = run_bayes_search(
                dataset_path,
                search_space,
                model_spec,
                test_size=test_size,
                val_size=val_size,
                random_state=random_state,
                budget=budget,
                initial_sample=bo_initial_sample,
                xi=bo_xi,
                n_estimators=bo_n_estimators,
                cat_imputation=cat_imputation,
                metric=metric,
            )
        else:
            raise ValueError("search_method must be one of: ucb, bayes")

        best_metrics = _best_history_metrics(history)
        summary_rows.append(
            {
                "dataset": dataset_path,
                "tag": tag,
                "metric_name": best_metrics["metric_name"],
                "best_val_score": best_metrics["val_score"],
                "best_test_score": best_metrics["test_score"],
                "best_val_acc": best_metrics["val_acc"],
                "best_test_acc": best_metrics["test_acc"],
                "best_score": float(best_score),
                "best_point": repr(best_point),
                "evaluations": len(history),
            }
        )

        print(
            f"Best val {best_metrics['metric_name']}: {best_metrics['val_score']:.4f} | "
            f"best test {best_metrics['metric_name']}: {best_metrics['test_score']:.4f} | "
            f"val acc: {best_metrics['val_acc']:.4f} | test acc: {best_metrics['test_acc']:.4f} | "
            f"evals: {len(history)}"
        )

        history_csv = out_dir / f"{method}_history_{tag}.csv"
        with history_csv.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "stage",
                    "score",
                    "metric_name",
                    "val_score",
                    "test_score",
                    "val_acc",
                    "test_acc",
                    "point",
                ]
            )
            for row in history:
                m = row.get("metrics", {})
                writer.writerow(
                    [
                        row.get("stage", ""),
                        f"{float(row.get('score', 0.0)):.6f}",
                        str(m.get("metric_name", "accuracy")),
                        f"{float(m.get('val_score', 0.0)):.6f}",
                        f"{float(m.get('test_score', 0.0)):.6f}",
                        f"{float(m.get('val_acc', 0.0)):.6f}",
                        f"{float(m.get('test_acc', 0.0)):.6f}",
                        repr(row.get("point")),
                    ]
                )

    summary_csv = out_dir / f"{str(search_method).strip().lower()}_summary.csv"
    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "tag",
                "metric_name",
                "best_val_score",
                "best_test_score",
                "best_val_acc",
                "best_test_acc",
                "best_score",
                "evaluations",
                "best_point",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Saved summary CSV: {summary_csv}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run HPO_feb search experiments")
    parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        default=None,
        help="Dataset path/name (repeatable)",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cat-imputation", choices=["mode", "dummy"], default="mode")
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--initial-sample", type=int, default=100)
    parser.add_argument("--initial-clusters", type=int, default=2)
    parser.add_argument("--initial-per-cluster", type=int, default=3)
    parser.add_argument("--refine-clusters", type=int, default=2)
    parser.add_argument("--refine-per-cluster", type=int, default=2)
    parser.add_argument("--ucb-c", type=float, default=1.0)
    parser.add_argument("--search-method", choices=["ucb", "bayes"], default="ucb")
    parser.add_argument("--bo-initial-sample", type=int, default=4)
    parser.add_argument("--bo-xi", type=float, default=0.01)
    parser.add_argument("--bo-n-estimators", type=int, default=100)
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_SPECS.keys()),
        default="rf",
        help="Model used to score each pipeline candidate",
    )
    parser.add_argument(
        "--metric",
        choices=["accuracy", "f1_macro", "f1_weighted", "f1_micro", "f1"],
        default="accuracy",
        help="Optimization metric used by UCB",
    )
    parser.add_argument("--output-dir", default="plots")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    datasets = args.datasets or ["../baselines/DiffPrep/data/sonar/data.csv"]
    model_spec = _resolve_model_spec(args.model)

    run_default_experiment(
        datasets,
        model_spec=model_spec,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.seed,
        cat_imputation=args.cat_imputation,
        budget=args.budget,
        initial_sample=args.initial_sample,
        initial_clusters=args.initial_clusters,
        initial_per_cluster=args.initial_per_cluster,
        refine_clusters=args.refine_clusters,
        refine_per_cluster=args.refine_per_cluster,
        ucb_c=args.ucb_c,
        search_method=args.search_method,
        bo_initial_sample=args.bo_initial_sample,
        bo_xi=args.bo_xi,
        bo_n_estimators=args.bo_n_estimators,
        metric=args.metric,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
