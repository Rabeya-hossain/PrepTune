from __future__ import annotations

from typing import Callable, Dict

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from HPO_feb.data import load_and_prepare
from HPO_feb.pipeline import build_pipeline
from HPO_feb.search.ucb import ucb_cluster_search


def make_transform_fn(Xtr_raw, Xte_raw, ytr_raw, yte_raw):
    cache = {}

    def point_key(point):
        return tuple((op, repr(param)) for op, param in point)

    def transform_fn(point):
        key = point_key(point)
        if key in cache:
            return cache[key]

        pipe = build_pipeline(point, random_state=42)
        out = pipe.apply(Xtr_raw, Xte_raw, ytr_raw, yte_raw)
        if out is None:
            cache[key] = None
            return None

        Xtr_t, Xte_t, ytr_t, yte_t = out
        ctx = {"Xtr": Xtr_t, "Xte": Xte_t, "ytr": ytr_t, "yte": yte_t}
        cache[key] = ctx
        return ctx

    return transform_fn


def make_eval_fn(transform_fn: Callable, model_spec: Dict):
    def make_model():
        if model_spec["name"] == "logreg":
            return LogisticRegression(**model_spec.get("params", {}))
        if model_spec["name"] == "rf":
            return RandomForestClassifier(**model_spec.get("params", {}))
        raise ValueError(f"Unknown model: {model_spec['name']}")

    def eval_fn(point):
        ctx = transform_fn(point)
        if ctx is None:
            return 0.0
        model = make_model()
        model.fit(ctx["Xtr"], ctx["ytr"])
        preds = model.predict(ctx["Xte"])
        return accuracy_score(ctx["yte"], preds)

    return eval_fn


def run_ucb_search(
    dataset,
    search_space,
    model_spec,
    *,
    test_size=0.2,
    random_state=42,
    budget=10,
    initial_sample=100,
    initial_clusters=2,
    initial_per_cluster=2,
    refine_clusters=2,
    refine_per_cluster=2,
    refine_additional_ratio=0.3,
    ucb_c=1.0,
):
    Xtr, Xte, ytr, yte = load_and_prepare(
        dataset, test_size=test_size, random_state=random_state
    )
    transform_fn = make_transform_fn(Xtr, Xte, ytr, yte)
    eval_fn = make_eval_fn(transform_fn, model_spec)

    return ucb_cluster_search(
        search_space,
        eval_fn,
        transform_fn=transform_fn,
        budget=budget,
        random_state=random_state,
        initial_sample=initial_sample,
        initial_clusters=initial_clusters,
        initial_per_cluster=initial_per_cluster,
        refine_clusters=refine_clusters,
        refine_per_cluster=refine_per_cluster,
        refine_additional_ratio=refine_additional_ratio,
        ucb_c=ucb_c,
    )
