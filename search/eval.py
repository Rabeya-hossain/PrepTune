"""Pipeline evaluator: applies a pipeline point and scores a model on it."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np

from HPO_feb.data import load_and_prepare
from HPO_feb.pipeline import build_pipeline
from HPO_feb.search.models import (
    SKLEARN_MODELS,
    TORCH_MODELS,
    evaluate_sklearn_model,
    evaluate_torch_model,
    normalize_metric_name,
)


def _to_feature_matrix(X):
    if isinstance(X, dict) and "num" in X and "cat" in X:
        X_num = np.asarray(X["num"])
        X_cat = np.asarray(X["cat"])
        if X_cat.shape[1] == 0:
            return X_num
        if X_num.shape[1] == 0:
            return X_cat
        return np.concatenate([X_num, X_cat], axis=1)
    return np.asarray(X)


def _point_key(point):
    return tuple((op, repr(param)) for op, param in point)


@dataclass
class SearchEvaluator:
    """Transforms pipeline points into features and evaluates a classifier on them."""

    model_spec: Dict
    random_state: int = 42
    metric: str = "accuracy"
    _transform_cache: Dict = field(default_factory=dict, repr=False, init=False)
    _refit_transform_cache: Dict = field(default_factory=dict, repr=False, init=False)
    _metric_cache: Dict = field(default_factory=dict, repr=False, init=False)

    def __post_init__(self):
        self.metric = normalize_metric_name(self.metric)

    @classmethod
    def from_dataset(
        cls,
        dataset,
        model_spec,
        *,
        test_size=0.2,
        val_size=0.2,
        random_state=42,
        split_random_state=None,
        cat_imputation="mode",
        cat_encoding="onehot",
        metric="accuracy",
    ):
        if split_random_state is None:
            split_random_state = random_state

        Xtr, Xval, Xte, ytr, yval, yte = load_and_prepare(
            dataset,
            test_size=test_size,
            val_size=val_size,
            random_state=split_random_state,
            return_feature_parts=True,
            cat_imputation=cat_imputation,
            cat_encoding=cat_encoding,
        )
        evaluator = cls(model_spec=model_spec, random_state=random_state, metric=metric)
        evaluator.set_data(Xtr, Xval, Xte, ytr, yval, yte)
        return evaluator

    def set_data(self, Xtr_raw, Xval_raw, Xte_raw, ytr_raw, yval_raw, yte_raw):
        self._transform_cache.clear()
        self._refit_transform_cache.clear()
        self._metric_cache.clear()
        self.Xtr_raw = _to_feature_matrix(Xtr_raw)
        self.Xval_raw = _to_feature_matrix(Xval_raw)
        self.Xte_raw = _to_feature_matrix(Xte_raw)
        self.ytr_raw = ytr_raw
        self.yval_raw = yval_raw
        self.yte_raw = yte_raw

    def reset_caches(self):
        self._transform_cache.clear()
        self._refit_transform_cache.clear()
        self._metric_cache.clear()

    def transform(self, point):
        """Apply pipeline point to the raw data splits. Returns a ctx dict or None."""
        key = _point_key(point)
        if key in self._transform_cache:
            return self._transform_cache[key]

        pipe = build_pipeline(point, random_state=self.random_state)
        out = pipe.fit_transform(self.Xtr_raw, self.ytr_raw)
        if out is None:
            self._transform_cache[key] = None
            return None

        Xtr_t, ytr_t = out
        if ytr_t is None or len(ytr_t) != Xtr_t.shape[0]:
            self._transform_cache[key] = None
            return None

        ctx = {
            "Xtr": Xtr_t,
            "Xval": pipe.transform(self.Xval_raw),
            "Xte": pipe.transform(self.Xte_raw),
            "ytr": ytr_t,
            "yval": self.yval_raw,
            "yte": self.yte_raw,
        }
        self._transform_cache[key] = ctx
        return ctx

    def transform_train_val(self, point):
        """Fit preprocessing on train+validation for final held-out test scoring."""
        key = _point_key(point)
        if key in self._refit_transform_cache:
            return self._refit_transform_cache[key]

        pipe = build_pipeline(point, random_state=self.random_state)
        X_train_val_raw = np.concatenate([self.Xtr_raw, self.Xval_raw], axis=0)
        y_train_val_raw = np.concatenate([np.asarray(self.ytr_raw), np.asarray(self.yval_raw)], axis=0)
        out = pipe.fit_transform(X_train_val_raw, y_train_val_raw)
        if out is None:
            self._refit_transform_cache[key] = None
            return None

        X_train_val_t, y_train_val_t = out
        if y_train_val_t is None or len(y_train_val_t) != X_train_val_t.shape[0]:
            self._refit_transform_cache[key] = None
            return None

        ctx = {
            "Xtr": X_train_val_t,
            "Xval": pipe.transform(self.Xval_raw),
            "Xte": pipe.transform(self.Xte_raw),
            "ytr": y_train_val_t,
            "yval": self.yval_raw,
            "yte": self.yte_raw,
        }
        self._refit_transform_cache[key] = ctx
        return ctx

    def evaluate(self, point):
        """Return metric dict for the given pipeline point."""
        key = _point_key(point)
        if key in self._metric_cache:
            return self._metric_cache[key]

        ctx = self.transform(point)
        if ctx is None:
            metrics = {
                "metric_name": self.metric, "valid": False,
                "train_acc": 0.0, "val_acc": 0.0, "test_acc": 0.0,
                "train_score": 0.0, "val_score": 0.0, "test_score": 0.0,
            }
            self._metric_cache[key] = metrics
            return metrics

        name = self.model_spec["name"]
        kwargs = dict(model_spec=self.model_spec, random_state=self.random_state, metric_name=self.metric)
        if name in SKLEARN_MODELS:
            metrics = evaluate_sklearn_model(ctx, **kwargs)
        elif name in TORCH_MODELS:
            metrics = evaluate_torch_model(ctx, **kwargs)
        else:
            raise ValueError(f"Unknown model: {name}")

        refit_ctx = self.transform_train_val(point)
        if refit_ctx is not None:
            if name in SKLEARN_MODELS:
                refit_metrics = evaluate_sklearn_model(refit_ctx, **kwargs)
            elif name in TORCH_MODELS:
                refit_metrics = evaluate_torch_model(refit_ctx, **kwargs)
            else:
                raise ValueError(f"Unknown model: {name}")
            metrics["test_acc_train_val_refit"] = float(refit_metrics["test_acc"])
            metrics["test_score_train_val_refit"] = float(refit_metrics["test_score"])
            metrics["test_acc_train_only"] = float(metrics["test_acc"])
            metrics["test_score_train_only"] = float(metrics["test_score"])
            metrics["test_acc"] = metrics["test_acc_train_val_refit"]
            metrics["test_score"] = metrics["test_score_train_val_refit"]
            metrics["test_refit_on_train_val"] = True

        metrics["valid"] = True
        self._metric_cache[key] = metrics
        return metrics
