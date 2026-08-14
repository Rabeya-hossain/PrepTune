"""Shared implementation for model-specific SAVAGE missing-value generation."""
from __future__ import annotations

import argparse
import ast
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder


REPO_ROOT = Path(__file__).resolve().parents[2]
SAVAGE_ROOT = REPO_ROOT / "savage" / "savage"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SAVAGE_ROOT))

from HPO_feb.pipeline import build_pipeline
from HPO_feb.search.models import set_seeds
from savage import run_beam_search


@dataclass(frozen=True)
class GeneratorConfig:
    dataset: str
    model: str
    info_path: Path
    result_path: Path
    output_path: Path
    budget: float


MODEL_METADATA = {
    "logreg": {
        "name": "logistic_regression",
        "params": {"max_iter": 1000},
    },
    "rf": {
        "name": "random_forest",
        "params": {
            "n_estimators": 50,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "n_jobs": -1,
            "class_weight": "balanced",
        },
    },
    "nn": {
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
    },
}


def parse_best_point(result_path: Path):
    """Read the first `Best point:` pipeline from a runner summary."""
    for line in result_path.read_text().splitlines():
        if line.startswith("Best point:"):
            point = ast.literal_eval(line.split(":", 1)[1].strip())
            if not isinstance(point, list) or not point:
                raise ValueError(f"Invalid Best point in {result_path}: {point!r}")
            return point
    raise ValueError(f"No 'Best point:' line found in {result_path}.")


def _effective_pipeline(best_point):
    """Insert mean imputation without changing the clean-data best pipeline.

    HPO best points were learned on complete data and therefore omit an imputer.
    SAVAGE creates NaNs, so mean imputation is inserted immediately after the
    outlier cleaner (which is NaN-aware) and before selectors that require
    finite values.
    """
    if any(str(name).strip().lower() == "imputation" for name, _ in best_point):
        return list(best_point)

    effective = []
    inserted = False
    for name, value in best_point:
        effective.append((name, value))
        if str(name).strip().lower() in {"outlier_cleaner", "cleaning_outliers", "zscore"}:
            effective.append(("imputation", "mean"))
            inserted = True
    if not inserted:
        effective.insert(0, ("imputation", "mean"))
    return effective


def _load_dataset(info_path: Path):
    info = json.loads(info_path.read_text())
    dataset_path = Path(info["dataset"])
    if not dataset_path.is_absolute():
        dataset_path = REPO_ROOT / dataset_path

    df = pd.read_csv(dataset_path)
    label_col = info.get("label", df.columns[-1])
    if label_col not in df.columns:
        raise KeyError(f"Label column {label_col!r} was not found in {dataset_path}.")

    original_X = df.drop(columns=[label_col]).reset_index(drop=True)
    X = original_X.copy()
    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    # SAVAGE defines interval-valued subpopulations and therefore requires
    # numeric columns. Category codes are used only during its search; the
    # saved CSV is reconstructed from original_X below.
    for column in categorical_columns:
        categories = sorted(X[column].dropna().unique().tolist(), key=str)
        mapping = {value: index for index, value in enumerate(categories)}
        X[column] = X[column].map(mapping).astype(float)

    original_y = df[label_col].reset_index(drop=True)
    encoder = LabelEncoder()
    y = pd.Series(encoder.fit_transform(original_y), name=label_col)
    return (
        info,
        dataset_path,
        X,
        original_X,
        categorical_columns,
        y,
        original_y,
        label_col,
        encoder.classes_.tolist(),
    )


def _fit_predict_sklearn(model_name, X_train, y_train, X_test, random_state):
    if model_name == "logreg":
        model = LogisticRegression(max_iter=1000, random_state=random_state)
    elif model_name == "rf":
        model = RandomForestClassifier(
            n_estimators=50,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            n_jobs=-1,
            class_weight="balanced",
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unsupported sklearn model: {model_name}")
    model.fit(X_train, y_train)
    return model.predict(X_test)


def _fit_predict_nn(
    X_train,
    y_train,
    X_test,
    *,
    random_state,
    monitor_indices,
):
    """Fit the same torch NN used by runner.py and return test predictions."""
    import torch
    import torch.nn as nn

    params = MODEL_METADATA["nn"]["params"]
    set_seeds(random_state)
    device = params["device"]

    X_train = np.asarray(X_train, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    Xtr = torch.tensor(X_train, dtype=torch.float32, device=device)
    ytr = torch.tensor(y_train, dtype=torch.long, device=device)
    Xte = torch.tensor(X_test, dtype=torch.float32, device=device)
    monitor_idx = torch.tensor(monitor_indices, dtype=torch.long, device=device)

    model = nn.Sequential(
        nn.Linear(Xtr.shape[1], params["hidden_dim"]),
        nn.ReLU(),
        nn.Dropout(params["dropout"]),
        nn.Linear(params["hidden_dim"], int(np.max(y_train)) + 1),
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"],
    )

    row_idx = torch.arange(Xtr.shape[0], device=device)
    best_state = None
    best_monitor_loss = float("inf")
    wait = 0
    for _ in range(params["epochs"]):
        model.train()
        permutation = row_idx[torch.randperm(Xtr.shape[0], device=device)]
        for start in range(0, Xtr.shape[0], params["batch_size"]):
            batch = permutation[start : start + params["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            criterion(model(Xtr[batch]), ytr[batch]).backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            monitor_loss = float(
                criterion(model(Xtr[monitor_idx]), ytr[monitor_idx]).item()
            )
        if monitor_loss < best_monitor_loss:
            best_monitor_loss = monitor_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            wait = 0
        else:
            wait += 1
            if wait >= params["patience"]:
                break

    if best_state is not None:
        model.load_state_dict({key: value.to(device) for key, value in best_state.items()})
    model.eval()
    with torch.no_grad():
        return torch.argmax(model(Xte), dim=1).detach().cpu().numpy()


def make_pipeline(
    best_point,
    model_name,
    random_state,
    validation_fraction,
    categorical_columns=(),
):
    effective_point = _effective_pipeline(best_point)
    categorical_columns = list(categorical_columns)

    def pipeline(X_train, y_train, X_test):
        y_train = np.asarray(y_train)

        # Recreate runner.py's final refit order: its 80% development split is
        # divided into train/validation, then refitted as concat(train, val).
        # Row order affects RF bootstrapping and NN minibatches under a fixed
        # random seed, so this is required for exact model reproduction.
        row_indices = np.arange(len(y_train))
        stratify = y_train if len(np.unique(y_train)) > 1 else None
        fit_indices, val_indices = train_test_split(
            row_indices,
            test_size=validation_fraction,
            random_state=random_state,
            stratify=stratify,
        )
        refit_order = np.concatenate([fit_indices, val_indices])
        monitor_indices = np.arange(len(fit_indices), len(refit_order))

        if isinstance(X_train, pd.DataFrame):
            X_train_frame = X_train.reset_index(drop=True)
            X_test_frame = pd.DataFrame(X_test).reset_index(drop=True)
            present_categorical = [
                column for column in categorical_columns
                if column in X_train_frame.columns
            ]
            numeric_columns = sorted(
                column for column in X_train_frame.columns
                if column not in present_categorical
            )

            X_train_num = X_train_frame.iloc[refit_order][numeric_columns].to_numpy(
                dtype=float
            )
            X_test_num = X_test_frame[numeric_columns].to_numpy(dtype=float)

            if present_categorical:
                # Match load_and_prepare(): learn mode imputation and one-hot
                # categories on the inner training split, then transform the
                # full train+validation refit partition and held-out test set.
                category_imputer = SimpleImputer(strategy="most_frequent")
                fit_categories = category_imputer.fit_transform(
                    X_train_frame.iloc[fit_indices][present_categorical]
                )
                refit_categories = category_imputer.transform(
                    X_train_frame.iloc[refit_order][present_categorical]
                )
                test_categories = category_imputer.transform(
                    X_test_frame[present_categorical]
                )
                try:
                    category_encoder = OneHotEncoder(
                        handle_unknown="ignore", sparse_output=False
                    )
                except TypeError:
                    category_encoder = OneHotEncoder(
                        handle_unknown="ignore", sparse=False
                    )
                category_encoder.fit(fit_categories)
                X_train_cat = category_encoder.transform(refit_categories)
                X_test_cat = category_encoder.transform(test_categories)
                X_train = np.concatenate([X_train_num, X_train_cat], axis=1)
                X_test = np.concatenate([X_test_num, X_test_cat], axis=1)
            else:
                X_train = X_train_num
                X_test = X_test_num
        else:
            X_train = np.asarray(X_train)[refit_order]
            X_test = np.asarray(X_test)
        y_train = y_train[refit_order]
        if len(np.unique(y_train)) < 2:
            return np.repeat(np.bincount(y_train).argmax(), len(X_test))

        preprocessing = build_pipeline(effective_point, random_state=random_state)
        transformed = preprocessing.fit_transform(X_train, y_train)
        if transformed is None:
            raise RuntimeError(f"Pipeline produced no training features: {effective_point!r}")
        X_train_t, y_train_t = transformed
        X_test_t = preprocessing.transform(X_test)

        if model_name == "nn":
            return _fit_predict_nn(
                X_train_t,
                y_train_t,
                X_test_t,
                random_state=random_state,
                monitor_indices=monitor_indices,
            )
        return _fit_predict_sklearn(
            model_name, X_train_t, y_train_t, X_test_t, random_state
        )

    return pipeline, effective_point


def _accuracy_metric(_X_test, y_test, y_pred):
    return float(accuracy_score(y_test, y_pred))


def _resolve_budget(raw_budget, n_train_rows):
    budget = float(raw_budget)
    if budget <= 0:
        raise ValueError("--budget must be positive.")
    if budget <= 1:
        return max(1, int(round(budget * n_train_rows)))
    return int(round(budget))


def generate(config: GeneratorConfig, args):
    (
        info,
        dataset_path,
        X,
        original_X,
        categorical_columns,
        y,
        original_y,
        label_col,
        label_classes,
    ) = _load_dataset(args.info_path)
    best_point = parse_best_point(args.result_path)

    stratify = y if y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=stratify,
    )
    train_indices = X_train.index.to_numpy()
    test_indices = X_test.index.to_numpy()
    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    validation_fraction = args.val_size / (1.0 - args.test_size)
    pipeline, effective_point = make_pipeline(
        best_point,
        config.model,
        args.random_state,
        validation_fraction,
        categorical_columns,
    )
    clean_prediction = pipeline(X_train, y_train, X_test)
    clean_accuracy = _accuracy_metric(X_test, y_test, clean_prediction)

    resolved_budget = _resolve_budget(args.budget, len(X_train))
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
    injector = best.get("injector")
    if injector is None:
        raise RuntimeError("Best SAVAGE result did not include an injector.")
    dirty_accuracy = float(best["score"])
    accuracy_drop = clean_accuracy - dirty_accuracy
    relative_drop = accuracy_drop / clean_accuracy if clean_accuracy else None

    dirty_X_train, _, _, _ = injector.inject(
        X_train.copy(),
        y_train.copy(),
        X_train.copy(),
        y_train.copy(),
        seed=args.random_state,
    )
    dirty_X = X.copy()
    dirty_X.loc[train_indices, :] = dirty_X_train.to_numpy()

    if not np.array_equal(
        dirty_X.loc[test_indices].to_numpy(),
        X.loc[test_indices].to_numpy(),
        equal_nan=True,
    ):
        raise RuntimeError("Held-out test features changed during reconstruction.")

    # Translate SAVAGE's missing mask back onto the untouched source values.
    # This prevents internal category codes from leaking into the output CSV.
    dirty_df = original_X.mask(dirty_X.isna())
    dirty_df[label_col] = original_y
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    dirty_df.to_csv(args.output_path, index=False)

    injected_train_cells = int(
        dirty_X.loc[train_indices].isna().sum().sum()
        - X.loc[train_indices].isna().sum().sum()
    )
    test_missing_before = int(X.loc[test_indices].isna().sum().sum())
    test_missing_after = int(dirty_X.loc[test_indices].isna().sum().sum())
    metadata = {
        "dataset": config.dataset,
        "source_info": str(args.info_path),
        "source_dataset": str(dataset_path),
        "source_result": str(args.result_path),
        "output_dataset": str(args.output_path),
        "label": label_col,
        "label_classes": label_classes,
        "categorical_columns": categorical_columns,
        "categorical_search_encoding": (
            "Stable integer codes used internally; original values retained in output."
        ),
        "model": MODEL_METADATA[config.model],
        "best_point": best_point,
        "effective_pipeline": effective_point,
        "imputation_note": (
            "Used imputation from the selected best pipeline."
            if any(
                str(name).strip().lower() == "imputation"
                for name, _ in best_point
            )
            else "Mean imputation inserted after outlier cleaning for SAVAGE NaNs."
        ),
        "metric": "accuracy",
        "clean_accuracy": float(clean_accuracy),
        "dirty_accuracy": dirty_accuracy,
        "accuracy_drop": float(accuracy_drop),
        "relative_accuracy_drop": float(relative_drop) if relative_drop is not None else None,
        "budget": args.budget,
        "resolved_budget": int(resolved_budget),
        "test_size": float(args.test_size),
        "val_size": float(args.val_size),
        "random_state": int(args.random_state),
        "num_rounds": int(args.num_rounds),
        "n_trials": int(args.n_trials),
        "best_score": dirty_accuracy,
        "best_pattern": list(best["pattern"]),
        "target_col": best["target_col"],
        "target_col_id": int(best["target_col_id"]),
        "lb_list": [float(value) for value in best["lb_list"]],
        "ub_list": [float(value) for value in best["ub_list"]],
        "num_errs_train_search": int(best["num_errs"]),
        "injected_training_cells_saved": injected_train_cells,
        "test_missing_cells_before": test_missing_before,
        "test_missing_cells_after": test_missing_after,
        "test_partition_unchanged": True,
    }
    metadata_path = args.output_path.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"Saved missing dataset: {args.output_path}")
    print(f"Saved metadata: {metadata_path}")
    print(f"Injected training cells saved: {injected_train_cells}")
    print(f"Clean accuracy: {clean_accuracy:.6f}")
    print(f"Dirty-train/clean-test accuracy: {dirty_accuracy:.6f}")
    print(f"Absolute accuracy drop: {accuracy_drop:.6f}")
    if relative_drop is not None:
        print(f"Relative accuracy drop: {relative_drop:.2%}")
    print(f"Best SAVAGE pattern: {best['pattern']}")


def build_parser(config: GeneratorConfig):
    parser = argparse.ArgumentParser(
        description=(
            f"Generate {config.dataset} SAVAGE missing values for {config.model}; "
            "corrupt training rows and preserve the clean test partition."
        )
    )
    parser.add_argument("--info-path", type=Path, default=config.info_path)
    parser.add_argument("--result-path", type=Path, default=config.result_path)
    parser.add_argument("--output-path", type=Path, default=config.output_path)
    parser.add_argument("--budget", type=float, default=config.budget)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--num-rounds", type=int, default=1)
    parser.add_argument("--n-trials", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(config: GeneratorConfig):
    args = build_parser(config).parse_args()
    generate(config, args)
