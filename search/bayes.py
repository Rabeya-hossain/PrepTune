from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from HPO_feb.search.sampling import lhs_like_sample


def bayes_rf_search(
    search_space: Iterable,
    evaluator,
    *,
    budget: int,
    random_state: int = 42,
    initial_random_state: int | None = None,
    initial_sample: int = 20,
    acq_beta: float = 1.0,
    rf_estimators: int = 100,
    rf_max_depth=None,
):
    points = list(search_space)
    if budget <= 0 or not points:
        return None, 0.0, []

    if initial_random_state is None:
        initial_random_state = random_state
    initial_rng = np.random.default_rng(initial_random_state)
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
    init_points = lhs_like_sample(points, n_init, initial_rng)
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


def _standard_normal_pdf(x):
    return np.exp(-0.5 * np.square(x)) / np.sqrt(2.0 * np.pi)


def _standard_normal_cdf(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / np.sqrt(2.0)))


def vanilla_gp_bo_search(
    search_space: Iterable,
    evaluator,
    *,
    budget: int,
    random_state: int = 42,
    initial_random_state: int | None = None,
    initial_sample: int = 5,
    xi: float = 0.01,
):
    """Vanilla Bayesian optimization with GP surrogate and Expected Improvement."""
    points = list(search_space)
    if budget <= 0 or not points:
        return None, 0.0, []

    if initial_random_state is None:
        initial_random_state = random_state
    initial_rng = np.random.default_rng(initial_random_state)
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
        encoded = []
        for op, value in point:
            mapping = value_maps[op]
            denom = max(1, len(mapping) - 1)
            encoded.append(float(mapping[repr(value)]) / float(denom))
        return np.asarray(encoded, dtype=float)

    X_all = np.vstack([_encode_point(point) for point in points])
    point_to_idx = {_point_key(point): i for i, point in enumerate(points)}
    idx_to_point = {i: point for i, point in enumerate(points)}
    key_to_point = {_point_key(point): point for point in points}

    history: List[Dict] = []
    y_obs: List[float] = []
    x_obs_idx: List[int] = []
    score_cache: Dict[Tuple, float] = {}

    def evaluate_point(point, stage):
        key = _point_key(point)
        if key in score_cache:
            return
        metrics = evaluator.evaluate(point)
        score = float(metrics.get("val_score", metrics.get("val_acc", 0.0)))
        score_cache[key] = score
        y_obs.append(score)
        x_obs_idx.append(point_to_idx[key])
        history.append({"stage": stage, "point": point, "score": score, "metrics": metrics})

    n_init = min(max(int(initial_sample), 1), len(points), int(budget))
    for point in lhs_like_sample(points, n_init, initial_rng):
        evaluate_point(point, "init")
        if len(history) >= budget:
            break

    while len(history) < budget:
        evaluated = set(x_obs_idx)
        remaining_idx = [i for i in range(len(points)) if i not in evaluated]
        if not remaining_idx:
            break

        if len(x_obs_idx) < 2:
            pick_idx = int(rng.choice(remaining_idx))
        else:
            kernel = (
                ConstantKernel(1.0, constant_value_bounds="fixed")
                * Matern(length_scale=np.ones(X_all.shape[1]), nu=2.5)
                + WhiteKernel(noise_level=1e-6, noise_level_bounds="fixed")
            )
            gp = GaussianProcessRegressor(
                kernel=kernel,
                normalize_y=True,
                random_state=random_state,
                n_restarts_optimizer=2,
            )
            gp.fit(X_all[np.asarray(x_obs_idx)], np.asarray(y_obs, dtype=float))

            X_cand = X_all[np.asarray(remaining_idx)]
            mu, sigma = gp.predict(X_cand, return_std=True)
            sigma = np.maximum(sigma, 1e-12)
            incumbent = float(np.max(y_obs))
            improvement = mu - incumbent - float(xi)
            z = improvement / sigma
            expected_improvement = (
                improvement * _standard_normal_cdf(z)
                + sigma * _standard_normal_pdf(z)
            )
            pick_rel = int(np.argmax(expected_improvement))
            pick_idx = int(remaining_idx[pick_rel])

        evaluate_point(idx_to_point[pick_idx], "vanilla_bo")

    if not score_cache:
        return None, 0.0, history

    best_key = max(score_cache, key=lambda k: score_cache[k])
    return key_to_point[best_key], float(score_cache[best_key]), history


def smac3_search(
    search_space: Iterable,
    evaluator,
    *,
    budget: int,
    random_state: int = 42,
):
    """Run SMAC3 over the existing discrete pipeline search space.

    SMAC minimizes cost, so the objective returns 1 - validation score.
    The public history still stores the original validation score for
    consistency with bayes_rf_search and the runner reports.
    """
    points = list(search_space)
    if budget <= 0 or not points:
        return None, 0.0, []

    try:
        from ConfigSpace import Categorical, ConfigurationSpace
        from smac import Scenario
        from smac.facade.hyperparameter_optimization_facade import (
            HyperparameterOptimizationFacade as HPOFacade,
        )
    except Exception as exc:
        raise ModuleNotFoundError(
            "SMAC3 is required for --method smac3. Install it with: pip install smac"
        ) from exc

    def _point_key(point):
        return tuple((op, repr(param)) for op, param in point)

    ops = [op for op, _ in points[0]]
    param_names = [f"x{i}_{op}" for i, op in enumerate(ops)]
    token_to_value_by_stage: List[Dict[str, Any]] = []

    cs = ConfigurationSpace(seed=int(random_state))
    for stage_idx, param_name in enumerate(param_names):
        values: Dict[str, Any] = {}
        for point in points:
            value = point[stage_idx][1]
            token = repr(value)
            if token not in values:
                values[token] = value
        token_to_value_by_stage.append(values)
        tokens = list(values.keys())
        cs.add(Categorical(param_name, tokens, default=tokens[0]))

    valid_keys = {_point_key(point) for point in points}
    point_by_key = {_point_key(point): point for point in points}
    history: List[Dict] = []
    score_cache: Dict[Tuple, float] = {}

    def _config_to_point(config):
        point = []
        for stage_idx, (op, param_name) in enumerate(zip(ops, param_names)):
            token = str(config[param_name])
            value = token_to_value_by_stage[stage_idx][token]
            point.append((op, value))
        return point

    def objective(config, seed: int = 0):
        del seed
        point = _config_to_point(config)
        key = _point_key(point)
        if key not in valid_keys:
            return 1.0
        if key in score_cache:
            return 1.0 - float(score_cache[key])

        metrics = evaluator.evaluate(point)
        score = float(metrics.get("val_score", metrics.get("val_acc", 0.0)))
        score_cache[key] = score
        history.append({"stage": "smac3", "point": point, "score": score, "metrics": metrics})
        return 1.0 - score

    seed = int(random_state)
    scenario = Scenario(
        cs,
        name=f"hpo_feb_smac3_{seed}",
        output_directory=Path("smac3_output"),
        deterministic=True,
        n_trials=min(int(budget), len(points)),
        seed=seed,
    )
    smac = HPOFacade(scenario, objective, overwrite=True)
    smac.optimize()

    if not score_cache:
        return None, 0.0, history

    best_key = max(score_cache, key=lambda k: score_cache[k])
    return point_by_key[best_key], float(score_cache[best_key]), history
