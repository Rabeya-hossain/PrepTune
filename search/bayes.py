from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from HPO_feb.search.sampling import lhs_like_sample


def bayes_rf_search(
    search_space: Iterable,
    evaluator,
    *,
    budget: int,
    random_state: int = 42,
    initial_sample: int = 20,
    acq_beta: float = 1.0,
    rf_estimators: int = 300,
    rf_max_depth=None,
):
    points = list(search_space)
    if budget <= 0 or not points:
        return None, 0.0, []

    rng = np.random.default_rng(random_state)

    def _point_key(point):
        return tuple((op, repr(param)) for op, param in point)

    unique_ops = [op for op, _ in points[0]]
    value_maps: Dict[str, Dict[str, int]] = {}
    for stage_idx, op in enumerate(unique_ops):
        seen = {}
        for point in points:
            token = repr(point[stage_idx][1])
            if token not in seen:
                seen[token] = len(seen)
        value_maps[op] = seen

    def _encode_point(point) -> np.ndarray:
        feats = []
        for op, value in point:
            feats.append(float(value_maps[op][repr(value)]))
        return np.asarray(feats, dtype=float)

    X_all = np.vstack([_encode_point(p) for p in points])
    point_to_idx = {_point_key(p): i for i, p in enumerate(points)}
    idx_to_point = {i: p for i, p in enumerate(points)}
    key_to_point = {_point_key(p): p for p in points}

    history: List[Dict] = []
    y_obs: List[float] = []
    x_obs_idx: List[int] = []
    score_cache: Dict[Tuple, float] = {}

    n_init = min(max(int(initial_sample), 1), len(points), int(budget))
    init_points = lhs_like_sample(points, n_init, rng)
    for point in init_points:
        key = _point_key(point)
        if key in score_cache:
            continue
        metrics = evaluator.evaluate(point)
        score = float(metrics.get("val_score", metrics.get("val_acc", 0.0)))
        score_cache[key] = score
        y_obs.append(score)
        x_obs_idx.append(point_to_idx[key])
        history.append({"stage": "init", "point": point, "score": score, "metrics": metrics})
        if len(history) >= budget:
            break

    while len(history) < budget:
        evaluated = set(x_obs_idx)
        remaining_idx = [i for i in range(len(points)) if i not in evaluated]
        if not remaining_idx:
            break

        if len(x_obs_idx) <= 1:
            pick_idx = int(rng.choice(remaining_idx))
        else:
            rf = RandomForestRegressor(
                n_estimators=int(rf_estimators),
                max_depth=rf_max_depth,
                random_state=random_state,
                n_jobs=-1,
            )
            rf.fit(X_all[np.asarray(x_obs_idx)], np.asarray(y_obs, dtype=float))

            X_cand = X_all[np.asarray(remaining_idx)]
            tree_preds = np.vstack([tree.predict(X_cand) for tree in rf.estimators_])
            mu = np.mean(tree_preds, axis=0)
            sigma = np.std(tree_preds, axis=0)
            acquisition = mu + float(acq_beta) * sigma
            pick_rel = int(np.argmax(acquisition))
            pick_idx = int(remaining_idx[pick_rel])

        point = idx_to_point[pick_idx]
        key = _point_key(point)
        metrics = evaluator.evaluate(point)
        score = float(metrics.get("val_score", metrics.get("val_acc", 0.0)))
        score_cache[key] = score
        y_obs.append(score)
        x_obs_idx.append(pick_idx)
        history.append({"stage": "bo", "point": point, "score": score, "metrics": metrics})

    if not score_cache:
        return None, 0.0, history

    best_key = max(score_cache, key=lambda k: score_cache[k])
    return key_to_point[best_key], float(score_cache[best_key]), history
