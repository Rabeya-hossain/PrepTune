"""Generate a SAVAGE adversarial missing-value version of the Christine dataset."""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO_ROOT = Path(__file__).resolve().parents[2]
SAVAGE_ROOT = REPO_ROOT / "savage" / "savage"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SAVAGE_ROOT))

from HPO_feb.TFs.feature_selector import FeatureSelectionTF
from HPO_feb.TFs.normalizer import StandardScalerTF
from HPO_feb.TFs.outlier_cleaner import OutlierCleanerTF
from savage import run_beam_search


DEFAULT_INFO_PATH = REPO_ROOT / "data" / "christine" / "info.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "christine" / "christine_missing_savage.csv"


def _load_christine(info_path: Path):
    info = json.loads(info_path.read_text())
    dataset_path = Path(info["dataset"])
    if not dataset_path.is_absolute():
        dataset_path = REPO_ROOT / dataset_path

    df = pd.read_csv(dataset_path)
    label_col = info.get("label", df.columns[-1])
    if label_col not in df.columns:
        raise KeyError(f"Label column '{label_col}' was not found in {dataset_path}.")

    X = df.drop(columns=[label_col]).reset_index(drop=True)
    y = df[label_col].reset_index(drop=True)
    return info, X, y, label_col


def _make_christine_pipeline(random_state: int):
    """Return pipeline(X_train, y_train, X_test) -> predicted labels.

    The requested pipeline is feature_selection(k=160), outlier_cleaner(IQR=4.0),
    standard scaler, logistic regression. The outlier cleaner matches runner.py:
    it clips values to learned bounds rather than removing rows. Mean imputation
    is inserted before feature selection so the model can train on injected NaNs.
    """
    def pipeline(X_train, y_train, X_test):
        X_train = pd.DataFrame(X_train).reset_index(drop=True)
        X_test = pd.DataFrame(X_test).reset_index(drop=True)
        y_train = pd.Series(y_train).reset_index(drop=True)

        imputer = SimpleImputer(strategy="mean")
        selector = FeatureSelectionTF(k=160)
        outlier_cleaner = OutlierCleanerTF(method="IQR", param=4.0)
        scaler = StandardScalerTF(method="standard")
        model = LogisticRegression(max_iter=1000, random_state=random_state)

        X_imputed = imputer.fit_transform(X_train)
        X_selected, y_selected = selector.fit_transform(X_imputed, y_train)

        X_clean, y_clean = outlier_cleaner.fit_transform(X_selected, y_selected)
        y_clean = pd.Series(y_clean).reset_index(drop=True)
        if y_clean.nunique() < 2:
            return np.repeat(y_train.mode().iloc[0], len(X_test))

        X_scaled, y_clean = scaler.fit_transform(X_clean, y_clean)

        X_test_transformed = imputer.transform(X_test)
        X_test_transformed = selector.transform(X_test_transformed)
        X_test_transformed = outlier_cleaner.transform(X_test_transformed)
        X_test_transformed = scaler.transform(X_test_transformed)

        model.fit(X_scaled, y_clean)
        return model.predict(X_test_transformed)

    return pipeline


def _accuracy_metric(_X_test, y_test, y_pred):
    return float(accuracy_score(y_test, y_pred))


def _resolve_budget(raw_budget, n_train_rows: int) -> int:
    budget = float(raw_budget)
    if budget <= 0:
        raise ValueError("--budget must be positive.")
    if budget <= 1:
        return max(1, int(round(budget * n_train_rows)))
    return int(round(budget))


def generate_missing_dataset(args):
    info, X, y, label_col = _load_christine(args.info_path)

    stratify = y if y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=stratify,
    )
    # Preserve original row locations so the saved dataset matches SAVAGE's
    # dirty-training/clean-test evaluation protocol.
    train_indices = X_train.index.to_numpy()
    test_indices = X_test.index.to_numpy()

    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    resolved_budget = _resolve_budget(args.budget, len(X_train))
    pipeline = _make_christine_pipeline(args.random_state)
    results = run_beam_search(
        X_train,
        X_test,
        y_train,
        y_test,
        pipeline,
        _accuracy_metric,
        budget=resolved_budget,
        error_type="MNAR",
        num_rounds=args.num_rounds,
        random_state=args.random_state,
        top_k=1,
        verbose=not args.quiet,
        n_trials=args.n_trials,
        return_details=True,
    )
    if not results:
        raise RuntimeError("SAVAGE did not find a valid missing-value injection pattern.")

    best = results[0]
    injector = best["injector"]
    if injector is None:
        raise RuntimeError("Best SAVAGE result did not include an injector.")

    dirty_X_train, dirty_y_train, _, _ = injector.inject(
        X_train.copy(),
        y_train.copy(),
        X_train.copy(),
        y_train.copy(),
        seed=args.random_state,
    )

    dirty_X = X.copy()
    dirty_y = y.copy()
    dirty_X.loc[train_indices, :] = dirty_X_train.to_numpy()
    dirty_y.loc[train_indices] = dirty_y_train.to_numpy()

    if not np.array_equal(
        dirty_X.loc[test_indices].to_numpy(),
        X.loc[test_indices].to_numpy(),
        equal_nan=True,
    ):
        raise RuntimeError("Held-out test features changed during dataset reconstruction.")
    if not dirty_y.loc[test_indices].equals(y.loc[test_indices]):
        raise RuntimeError("Held-out test labels changed during dataset reconstruction.")

    dirty_df = dirty_X.copy()
    dirty_df[label_col] = dirty_y
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    dirty_df.to_csv(args.output_path, index=False)

    missing_cells = int(dirty_X.isna().sum().sum())
    metadata = {
        "source_info": str(args.info_path),
        "source_dataset": info["dataset"],
        "output_dataset": str(args.output_path),
        "label": label_col,
        "pipeline": [
            {"name": "imputation", "strategy": "mean", "reason": "model compatibility with injected NaNs"},
            {"name": "feature_selection", "method": "select_k_best", "k": 160},
            {"name": "outlier_cleaner", "method": "IQR", "param": 4.0},
            {"name": "outlier_policy", "policy": "clip_to_bounds", "reason": "matches HPO_feb runner"},
            {"name": "scaler", "method": "standard"},
        ],
        "model": "logistic_regression",
        "metric": "accuracy",
        "budget": args.budget,
        "resolved_budget": int(resolved_budget),
        "random_state": int(args.random_state),
        "num_rounds": int(args.num_rounds),
        "n_trials": int(args.n_trials),
        "best_score": float(best["score"]),
        "best_pattern": list(best["pattern"]),
        "target_col": best["target_col"],
        "target_col_id": int(best["target_col_id"]),
        "lb_list": [float(v) for v in best["lb_list"]],
        "ub_list": [float(v) for v in best["ub_list"]],
        "num_errs_train_search": int(best["num_errs"]),
        "missing_cells_saved": missing_cells,
    }
    metadata_path = args.output_path.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"Saved missing dataset: {args.output_path}")
    print(f"Saved metadata: {metadata_path}")
    print(f"Missing feature cells in saved CSV: {missing_cells}")
    print(f"Best SAVAGE pattern: {best['pattern']} | score={best['score']:.6f}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inject SAVAGE MNAR missing values into data/christine/data.csv."
    )
    parser.add_argument("--info-path", type=Path, default=DEFAULT_INFO_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--budget",
        type=float,
        default=0.1,
        help="Missing-value budget. Use an integer count, or a ratio in (0, 1], e.g. 0.1.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--num-rounds", type=int, default=1)
    parser.add_argument("--n-trials", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    generate_missing_dataset(parse_args())
