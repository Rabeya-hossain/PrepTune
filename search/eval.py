"""Pipeline evaluator and search entry-points."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable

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
from HPO_feb.search.bayes import bayes_rf_search
from HPO_feb.search.ucb import ucb_cluster_search


# ---------------------------------------------------------------------------
# Feature helpers
# ---------------------------------------------------------------------------

def _split_parts(X):
    """Return (X_num, X_cat) from a dict or plain array."""
    if isinstance(X, dict) and "num" in X and "cat" in X:
        return np.asarray(X["num"]), np.asarray(X["cat"])
    X_arr = np.asarray(X)
    return X_arr, np.empty((len(X_arr), 0))


def _join_features(X_num, X_cat):
    """Concatenate numeric and categorical columns."""
    X_num, X_cat = np.asarray(X_num), np.asarray(X_cat)
    if X_cat.shape[1] == 0:
        return X_num
    if X_num.shape[1] == 0:
        return X_cat
    return np.concatenate([X_num, X_cat], axis=1)


def _point_key(point):
    return tuple((op, repr(param)) for op, param in point)


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

@dataclass
class SearchEvaluator:
    """Transforms pipeline points into features and evaluates a classifier on them."""

    model_spec: Dict
    random_state: int = 42
    metric: str = "accuracy"
    _transform_cache: Dict = field(default_factory=dict, repr=False, init=False)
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
        )
        evaluator = cls(model_spec=model_spec, random_state=random_state, metric=metric)
        evaluator.set_data(Xtr, Xval, Xte, ytr, yval, yte)
        return evaluator

    def set_data(self, Xtr_raw, Xval_raw, Xte_raw, ytr_raw, yval_raw, yte_raw):
        self._transform_cache.clear()
        self._metric_cache.clear()
        self.Xtr_num_raw, self.Xtr_cat_raw = _split_parts(Xtr_raw)
        self.Xval_num_raw, self.Xval_cat_raw = _split_parts(Xval_raw)
        self.Xte_num_raw, self.Xte_cat_raw = _split_parts(Xte_raw)
        self.ytr_raw = ytr_raw
        self.yval_raw = yval_raw
        self.yte_raw = yte_raw

    def _align_cat(self, X_num_t, X_cat_raw):
        """Return the categorical block aligned to X_num_t, or None if row counts differ."""
        if X_cat_raw.shape[1] == 0:
            return np.empty((X_num_t.shape[0], 0))
        if X_num_t.shape[0] == X_cat_raw.shape[0]:
            return X_cat_raw
        return None  # row-changing transform with mixed data → invalid

    def transform(self, point):
        """Apply pipeline point to the raw data splits. Returns a ctx dict or None."""
        key = _point_key(point)
        if key in self._transform_cache:
            return self._transform_cache[key]

        pipe = build_pipeline(point, random_state=self.random_state)
        out = pipe.fit_transform(self.Xtr_num_raw, self.ytr_raw)
        if out is None:
            self._transform_cache[key] = None
            return None

        Xtr_num_t, ytr_t = out
        Xval_num_t = pipe.transform(self.Xval_num_raw)
        Xte_num_t = pipe.transform(self.Xte_num_raw)

        Xtr_cat_t = self._align_cat(Xtr_num_t, self.Xtr_cat_raw)
        Xval_cat_t = self._align_cat(Xval_num_t, self.Xval_cat_raw)
        Xte_cat_t = self._align_cat(Xte_num_t, self.Xte_cat_raw)

        if any(c is None for c in (Xtr_cat_t, Xval_cat_t, Xte_cat_t)):
            self._transform_cache[key] = None
            return None

        if ytr_t is None or len(ytr_t) != Xtr_num_t.shape[0]:
            self._transform_cache[key] = None
            return None

        ctx = {
            "Xtr": _join_features(Xtr_num_t, Xtr_cat_t),
            "Xval": _join_features(Xval_num_t, Xval_cat_t),
            "Xte": _join_features(Xte_num_t, Xte_cat_t),
            "ytr": ytr_t,
            "yval": self.yval_raw,
            "yte": self.yte_raw,
        }
        self._transform_cache[key] = ctx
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

        model_name = self.model_spec["name"]
        kwargs = dict(model_spec=self.model_spec, random_state=self.random_state, metric_name=self.metric)
        if model_name in SKLEARN_MODELS:
            metrics = evaluate_sklearn_model(ctx, **kwargs)
        elif model_name in TORCH_MODELS:
            metrics = evaluate_torch_model(ctx, **kwargs)
        else:
            raise ValueError(f"Unknown model: {model_name}")

        metrics["valid"] = True
        self._metric_cache[key] = metrics
        return metrics


# ---------------------------------------------------------------------------
# Search entry-points
# ---------------------------------------------------------------------------

def run_ucb_search(
    dataset,
    search_space: Iterable,
    model_spec,
    *,
    test_size=0.2,
    val_size=0.2,
    random_state=42,
    split_random_state=None,
    budget=10,
    initial_sample=100,
    initial_clusters=2,
    initial_per_cluster=3,
    refine_clusters=2,
    refine_per_cluster=2,
    refine_additional_ratio=0.3,
    ucb_c=1.0,
    cat_imputation="mode",
    metric="accuracy",
):
    evaluator = SearchEvaluator.from_dataset(
        dataset, model_spec,
        test_size=test_size, val_size=val_size,
        random_state=random_state, split_random_state=split_random_state,
        cat_imputation=cat_imputation, metric=metric,
    )
    return ucb_cluster_search(
        search_space, evaluator,
        budget=budget, random_state=random_state,
        initial_sample=initial_sample,
        initial_clusters=initial_clusters, initial_per_cluster=initial_per_cluster,
        refine_clusters=refine_clusters, refine_per_cluster=refine_per_cluster,
        refine_additional_ratio=refine_additional_ratio, ucb_c=ucb_c,
    )


def run_bayes_search(
    dataset,
    search_space: Iterable,
    model_spec,
    *,
    test_size=0.2,
    val_size=0.2,
    random_state=42,
    split_random_state=None,
    budget=10,
    initial_sample=20,
    acq_beta=1.0,
    rf_estimators=300,
    rf_max_depth=None,
    cat_imputation="mode",
    metric="accuracy",
):
    evaluator = SearchEvaluator.from_dataset(
        dataset, model_spec,
        test_size=test_size, val_size=val_size,
        random_state=random_state, split_random_state=split_random_state,
        cat_imputation=cat_imputation, metric=metric,
    )
    return bayes_rf_search(
        search_space, evaluator,
        budget=budget, random_state=random_state,
        initial_sample=initial_sample, acq_beta=acq_beta,
        rf_estimators=rf_estimators, rf_max_depth=rf_max_depth,
    )
