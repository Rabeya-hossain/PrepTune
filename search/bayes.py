from __future__ import annotations

from math import erf, exp, pi, sqrt

import numpy as np
from sklearn.ensemble import RandomForestRegressor


def _point_key(point):
    return tuple((op, repr(param)) for op, param in point)


def _canon(v):
    if isinstance(v, dict):
        return tuple(sorted((k, _canon(val)) for k, val in v.items()))
    if isinstance(v, (list, tuple)):
        return tuple(_canon(x) for x in v)
    return v


def _build_encoder(points):
    stage_vals = {}
    for stage_idx in range(len(points[0])):
        vals = []
        seen = set()
        for p in points:
            key = _canon(p[stage_idx][1])
            if key in seen:
                continue
            seen.add(key)
            vals.append(key)
        stage_vals[stage_idx] = {val: idx for idx, val in enumerate(vals)}

    def encode(point):
        return np.array(
            [
                float(stage_vals[i][_canon(point[i][1])])
                for i in range(len(point))
            ],
            dtype=float,
        )

    return encode


def _normal_pdf(z):
    return exp(-0.5 * z * z) / sqrt(2.0 * pi)


def _normal_cdf(z):
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


def _expected_improvement(mu, sigma, best, xi):
    sigma = max(float(sigma), 1e-12)
    imp = float(mu) - float(best) - float(xi)
    z = imp / sigma
    return imp * _normal_cdf(z) + sigma * _normal_pdf(z)


def bayes_search(
    search_space,
    evaluator,
    *,
    budget: int,
    random_state: int = 42,
    initial_sample: int = 12,
    xi: float = 0.01,
    n_estimators: int = 200,
):
    rng = np.random.default_rng(random_state)
    points = list(search_space)
    if not points or budget <= 0:
        return None, 0.0, []

    # Deduplicate while preserving order.
    point_map = {}
    unique_points = []
    for p in points:
        k = _point_key(p)
        if k in point_map:
            continue
        point_map[k] = p
        unique_points.append(p)
    points = unique_points

    encode = _build_encoder(points)
    X_all = np.vstack([encode(p) for p in points])

    n_points = len(points)
    n_init = min(max(1, int(initial_sample)), n_points, budget)

    all_idx = np.arange(n_points)
    rng.shuffle(all_idx)
    eval_idx = list(all_idx[:n_init])

    y = np.full(n_points, np.nan, dtype=float)
    history = []

    def evaluate_index(idx, stage):
        point = points[idx]
        metrics = evaluator.evaluate(point)
        score = float(metrics.get("val_score", metrics.get("val_acc", 0.0)))
        y[idx] = score
        history.append({"stage": stage, "point": point, "score": score, "metrics": metrics})

    for idx in eval_idx:
        evaluate_index(idx, "init")

    remaining_budget = budget - n_init

    while remaining_budget > 0:
        observed_mask = ~np.isnan(y)
        unobserved_idx = np.where(~observed_mask)[0]
        if unobserved_idx.size == 0:
            break

        if observed_mask.sum() < 2:
            next_idx = int(rng.choice(unobserved_idx))
        else:
            model = RandomForestRegressor(
                n_estimators=int(n_estimators),
                random_state=random_state,
                n_jobs=-1,
            )
            model.fit(X_all[observed_mask], y[observed_mask])

            X_cand = X_all[unobserved_idx]
            tree_preds = np.vstack([tree.predict(X_cand) for tree in model.estimators_])
            mu = np.mean(tree_preds, axis=0)
            sigma = np.std(tree_preds, axis=0)
            best = float(np.nanmax(y))
            ei = np.array([
                _expected_improvement(m, s, best, xi)
                for m, s in zip(mu, sigma)
            ])
            next_idx = int(unobserved_idx[int(np.argmax(ei))])

        evaluate_index(next_idx, "bo")
        remaining_budget -= 1

    if np.all(np.isnan(y)):
        return None, 0.0, history

    best_idx = int(np.nanargmax(y))
    return points[best_idx], float(y[best_idx]), history
