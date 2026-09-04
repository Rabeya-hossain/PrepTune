from __future__ import annotations

import warnings
from collections import defaultdict
from time import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from HPO_feb.metrics.emd import max_feature_emd
from HPO_feb.search.sampling import lhs_like_sample


def _print_cluster_members(prefix, clusters):
    """Print every point assigned to each newly created cluster."""
    print(f"[{prefix}] Cluster membership:", flush=True)
    for cluster_id in sorted(clusters):
        points = clusters[cluster_id]
        print(
            f"[{prefix}]   Cluster {cluster_id} ({len(points)} points)",
            flush=True,
        )
        for point_index, point in enumerate(points, start=1):
            print(
                f"[{prefix}]     {point_index:>3}: {point!r}",
                flush=True,
            )


def _print_representative_distances(
    prefix, points, distance_matrix, selected_indices, anchor_idx=None,
):
    """Print distances from each selected representative to every cluster point."""
    selected_set = set(selected_indices)
    if anchor_idx is not None:
        anchor_status = "Selected random anchor" if anchor_idx in selected_set else "Discarded random anchor"
        print(
            f"[{prefix}] {anchor_status}: point {anchor_idx + 1} "
            f"{points[anchor_idx]!r}",
            flush=True,
        )
    print(
        f"[{prefix}] Representative selection: "
        f"{len(selected_indices)} of {len(points)} points",
        flush=True,
    )
    for selection_rank, selected_idx in enumerate(selected_indices, start=1):
        print(
            f"[{prefix}]   Selected {selection_rank}: point {selected_idx + 1} "
            f"{points[selected_idx]!r}",
            flush=True,
        )
        for candidate_idx, distance in enumerate(distance_matrix[selected_idx]):
            marker = " [SELECTED]" if candidate_idx in selected_set else ""
            print(
                f"[{prefix}]     distance -> point {candidate_idx + 1}: "
                f"{float(distance):.10f}{marker} | {points[candidate_idx]!r}",
                flush=True,
            )


def _kmedoids_labels(distance_matrix, k, rng, max_iter=100):
    """Cluster a precomputed distance matrix using farthest-first K-medoids."""
    distances = np.asarray(distance_matrix, dtype=float)
    n_points = len(distances)
    n_clusters = min(max(int(k), 1), n_points)

    # Every medoid is an actual point. Start randomly, then repeatedly choose
    # the point farthest from its nearest existing medoid.
    medoid_indices = [int(rng.integers(n_points))]
    while len(medoid_indices) < n_clusters:
        nearest_medoid_distance = np.min(distances[:, medoid_indices], axis=1)
        nearest_medoid_distance[medoid_indices] = -np.inf
        medoid_indices.append(int(np.argmax(nearest_medoid_distance)))

    # PAM-style refinement: assign points, then make the most central actual
    # point in each cluster its new medoid.
    for _ in range(max_iter):
        labels = np.argmin(distances[:, medoid_indices], axis=1)
        for cluster_id, medoid_idx in enumerate(medoid_indices):
            labels[medoid_idx] = cluster_id

        updated_medoids = []
        for cluster_id, current_medoid in enumerate(medoid_indices):
            members = np.flatnonzero(labels == cluster_id)
            if len(members) == 0:
                updated_medoids.append(current_medoid)
                continue
            within_cluster_cost = distances[np.ix_(members, members)].sum(axis=1)
            updated_medoids.append(int(members[int(np.argmin(within_cluster_cost))]))

        if updated_medoids == medoid_indices:
            break
        medoid_indices = updated_medoids

    labels = np.argmin(distances[:, medoid_indices], axis=1)
    for cluster_id, medoid_idx in enumerate(medoid_indices):
        labels[medoid_idx] = cluster_id
    return labels, medoid_indices


def ucb_cluster_search(
    search_space,
    evaluator,
    *,
    budget: int,
    random_state: int = 42,
    materialization_budget: int = 100,
    initial_clusters: int = 2,
    initial_per_cluster: int = 2,
    refine_clusters: int = 2,
    refine_per_cluster: int = 2,
    ucb_c: float = 2.0,
):
    warnings.filterwarnings("ignore")

    rng = np.random.default_rng(random_state)
    all_points = list(search_space)

    def point_key(point):
        return tuple((op, repr(param)) for op, param in point)

    score_cache = {}
    point_map = {}
    history = []
    repr_cache = {}
    distance_cache = {}

    def _get_or_build_rep(point):
        p_key = point_key(point)
        if p_key in repr_cache:
            return repr_cache[p_key], p_key

        ctx = evaluator.transform(point)
        if ctx is None:
            repr_cache[p_key] = None
            return None, p_key

        rep = (
            np.asarray(ctx.get("Xtr_numeric", ctx["Xtr"]), dtype=float),
            np.asarray(ctx["ytr"]),
            list(ctx.get("numeric_feature_names") or [f"x_{i}" for i in range(np.asarray(ctx.get("Xtr_numeric", ctx["Xtr"])).shape[1])]),
        )
        repr_cache[p_key] = rep
        return rep, p_key

    def _pair_key(k1, k2):
        return (k1, k2) if k1 <= k2 else (k2, k1)

    def _distance_matrix(point_keys, datasets):
        n = len(datasets)
        D = np.zeros((n, n), dtype=float)
        for i in range(n):
            Xi, yi, names_i = datasets[i]
            for j in range(i + 1, n):
                key = _pair_key(point_keys[i], point_keys[j])
                if key in distance_cache:
                    d = distance_cache[key]
                else:
                    Xj, yj, names_j = datasets[j]
                    d = float(max_feature_emd(Xi, Xj, y1=yi, y2=yj, feature_names1=names_i, feature_names2=names_j))
                    distance_cache[key] = d
                D[i, j] = D[j, i] = d
        return D

    # ------------------------------------------------------------------
    # Diverse point selection (farthest-point) within a cluster.
    # ------------------------------------------------------------------
    def select_cluster_points(points, n_select):
        n_select = int(max(n_select, 0))
        if n_select == 0:
            return []

        unevaluated_points = [
            point for point in points
            if point_key(point) not in score_cache
        ]
        skipped = len(points) - len(unevaluated_points)
        if skipped:
            print(
                f"[UCB] Skipping {skipped} previously evaluated point(s) "
                "during representative selection",
                flush=True,
            )
        n_select = min(n_select, len(unevaluated_points))
        if n_select == 0:
            return []

        valid_points, point_keys, datasets = [], [], []
        for point in unevaluated_points:
            rep, p_key = _get_or_build_rep(point)
            if rep is None:
                continue
            valid_points.append(point)
            point_keys.append(p_key)
            datasets.append(rep)

        if not valid_points:
            return []
        n_select = min(n_select, len(valid_points))
        if n_select == len(valid_points):
            return list(valid_points)

        D = _distance_matrix(point_keys, datasets)
        anchor_idx = int(rng.integers(len(valid_points)))
        first_candidates = [i for i in range(len(valid_points)) if i != anchor_idx]
        first_idx = max(first_candidates, key=lambda i: float(D[anchor_idx, i]))
        selected_idx = [first_idx]
        selected_set = {first_idx}

        if n_select >= 2:
            # Complete the double sweep: after finding the point farthest from
            # the random anchor, find the point farthest from that first point.
            # The random anchor is a valid candidate and may be selected again.
            second_candidates = [
                i for i in range(len(valid_points))
                if i not in selected_set
            ]
            second_idx = max(
                second_candidates,
                key=lambda i: float(D[first_idx, i]),
            )
            selected_idx.append(second_idx)
            selected_set.add(second_idx)

        while len(selected_idx) < n_select:
            best_idx, best_min_dist = None, -np.inf
            for idx in range(len(valid_points)):
                if idx in selected_set:
                    continue
                min_dist = float(np.min(D[idx, selected_idx]))
                if min_dist > best_min_dist:
                    best_min_dist = min_dist
                    best_idx = idx
            if best_idx is None:
                break
            selected_idx.append(best_idx)
            selected_set.add(best_idx)

        _print_representative_distances(
            "UCB", valid_points, D, selected_idx, anchor_idx,
        )
        return [valid_points[i] for i in selected_idx]

    # ------------------------------------------------------------------
    # Cluster points directly from the EMD distance matrix with K-medoids.
    # ------------------------------------------------------------------
    def cluster_points(points, k):
        valid_points, valid_keys, datasets = [], [], []
        t0 = time()
        for point in points:
            rep, p_key = _get_or_build_rep(point)
            if rep is None:
                continue
            valid_points.append(point)
            valid_keys.append(p_key)
            datasets.append(rep)
        print(f"[UCB] Prepared {len(valid_points)} valid points in {time() - t0:.2f}s")
        if len(valid_points) <= 1:
            clusters = {0: valid_points}
            _print_cluster_members("UCB", clusters)
            return clusters

        t0 = time()
        D = _distance_matrix(valid_keys, datasets)
        print(f"[UCB] Distance matrix ({len(valid_points)}x{len(valid_points)}) in {time() - t0:.2f}s")

        t0 = time()
        labels, medoid_indices = _kmedoids_labels(D, k, rng)
        print(f"[UCB] K-medoids in {time() - t0:.2f}s")
        for cluster_id, medoid_idx in enumerate(medoid_indices):
            print(
                f"[UCB]   Cluster {cluster_id} medoid: "
                f"point {medoid_idx + 1} {valid_points[medoid_idx]!r}",
                flush=True,
            )

        clusters = defaultdict(list)
        for point, label in zip(valid_points, labels):
            clusters[int(label)].append(point)
        _print_cluster_members("UCB", clusters)
        return clusters

    def cluster_stats(points):
        scores = [score_cache[point_key(p)] for p in points if point_key(p) in score_cache]
        if not scores:
            return 0.0, 0
        return float(np.mean(scores)), len(scores)

    def ucb(mean, n, total):
        if n == 0:
            return float("inf")
        return mean + ucb_c * np.sqrt(np.log(total + 1) / n)

    def _evaluate_and_record(point, stage):
        nonlocal budget, total_evals
        metrics = evaluator.evaluate(point)
        score = float(metrics.get("val_score", metrics.get("val_acc", 0.0)))
        key = point_key(point)
        score_cache[key] = score
        point_map[key] = point
        history.append({"stage": stage, "point": point, "score": score, "metrics": metrics})
        budget -= 1
        total_evals += 1

    # ------------------------------------------------------------------
    # Main search loop
    # ------------------------------------------------------------------
    print(f"[UCB] Sampling initial points: {min(materialization_budget, len(all_points))}")
    init_points = lhs_like_sample(all_points, min(materialization_budget, len(all_points)), rng)

    print(f"[UCB] Clustering initial points into {initial_clusters} clusters")
    initial_clusters_map = cluster_points(init_points, initial_clusters)

    clusters = []
    total_evals = 0

    for points in initial_clusters_map.values():
        for point in select_cluster_points(points, initial_per_cluster):
            if budget <= 0:
                break
            _evaluate_and_record(point, "init")

        mean, n = cluster_stats(points)
        clusters.append({"points": points, "mean": mean, "n": n})

    while budget > 0 and clusters:
        print(f"[UCB] Budget remaining: {budget} | total evals: {total_evals}")
        best_cluster = max(clusters, key=lambda c: ucb(c["mean"], c["n"], total_evals))
        if len(best_cluster["points"]) <= 1:
            break

        print(f"[UCB] Refining best cluster into {refine_clusters} sub-clusters")
        children = cluster_points(best_cluster["points"], refine_clusters)
        clusters.remove(best_cluster)

        for points in children.values():
            print(f"[UCB] Evaluating up to {refine_per_cluster} points in a sub-cluster")
            for point in select_cluster_points(points, refine_per_cluster):
                if budget <= 0:
                    break
                _evaluate_and_record(point, "refine")

            mean, n = cluster_stats(points)
            clusters.append({"points": points, "mean": mean, "n": n})

    if not score_cache:
        return None, 0.0, history

    best_key = max(score_cache, key=lambda k: score_cache[k])
    return point_map[best_key], score_cache[best_key], history


def guided_ucb_cluster_search(
    search_space,
    evaluator,
    *,
    budget: int,
    random_state: int = 42,
    materialization_budget: int = 100,
    initial_clusters: int = 2,
    initial_per_cluster: int = 2,
    refine_clusters: int = 2,
    refine_per_cluster: int = 2,
    ucb_c: float = 2.0,
    acq_beta: float = 1.0,
    rf_estimators: int = 300,
    rf_max_depth=None,
    cluster_predictor: str = "rf",
):
    ucb_c = 0.4
    warnings.filterwarnings("ignore")

    rng = np.random.default_rng(random_state)
    all_points = list(search_space)
    if budget <= 0 or not all_points:
        return None, 0.0, [], []

    if int(initial_clusters) != 2 or int(refine_clusters) != 2:
        raise ValueError(
            "guided_ucb_cluster_search currently requires exactly 2 clusters per split."
        )
    cluster_predictor = str(cluster_predictor).strip().lower()
    if cluster_predictor not in {"rf", "catboost"}:
        raise ValueError(
            "cluster_predictor must be one of: 'rf', 'catboost'."
        )
    def point_key(point):
        return tuple((op, repr(param)) for op, param in point)

    def point_score(metrics):
        return float(metrics.get("val_score", metrics.get("val_acc", 0.0)))

    score_cache = {}
    point_map = {}
    history = []
    comparison_rows = []
    repr_cache = {}
    distance_cache = {}
    transform_cache = {}
    materialized_keys = set()

    ops = [op for op, _ in all_points[0]]
    value_maps = {}
    for stage_idx, op in enumerate(ops):
        seen = {}
        for point in all_points:
            token = repr(point[stage_idx][1])
            if token not in seen:
                seen[token] = len(seen)
        value_maps[op] = seen

    def encode_point(point):
        feats = []
        for op, value in point:
            feats.append(float(value_maps[op][repr(value)]))
        return np.asarray(feats, dtype=float)

    def encode_point_mixed(point):
        """Preserve numeric ordering while treating strings/bools as categorical."""
        features = {}

        def add_value(name, value):
            if isinstance(value, dict):
                for child_name, child_value in sorted(value.items()):
                    add_value(f"{name}.{child_name}", child_value)
            elif isinstance(value, (bool, np.bool_)):
                features[name] = str(bool(value))
            elif isinstance(value, (int, float, np.integer, np.floating)):
                features[name] = float(value)
            else:
                features[name] = str(value)

        for stage_idx, (op, value) in enumerate(point):
            add_value(f"stage_{stage_idx}.{op}", value)
        return features

    def _get_or_build_rep(point):
        p_key = point_key(point)
        if p_key in repr_cache:
            return repr_cache[p_key], p_key

        ctx = evaluator.transform(point)
        transform_cache[p_key] = ctx
        if ctx is None:
            repr_cache[p_key] = None
            return None, p_key

        rep = (
            np.asarray(ctx.get("Xtr_numeric", ctx["Xtr"]), dtype=float),
            np.asarray(ctx["ytr"]),
            list(ctx.get("numeric_feature_names") or [f"x_{i}" for i in range(np.asarray(ctx.get("Xtr_numeric", ctx["Xtr"])).shape[1])]),
        )
        repr_cache[p_key] = rep
        materialized_keys.add(p_key)
        return rep, p_key

    def _pair_key(k1, k2):
        return (k1, k2) if k1 <= k2 else (k2, k1)

    def _point_distance(point_a, point_b):
        rep_a, key_a = _get_or_build_rep(point_a)
        rep_b, key_b = _get_or_build_rep(point_b)
        if rep_a is None or rep_b is None:
            return float("inf")
        key = _pair_key(key_a, key_b)
        if key in distance_cache:
            return float(distance_cache[key])
        Xa, ya, names_a = rep_a
        Xb, yb, names_b = rep_b
        d = float(max_feature_emd(Xa, Xb, y1=ya, y2=yb, feature_names1=names_a, feature_names2=names_b))
        distance_cache[key] = d
        return d

    def _distance_matrix(point_keys, datasets):
        n = len(datasets)
        D = np.zeros((n, n), dtype=float)
        for i in range(n):
            Xi, yi, names_i = datasets[i]
            for j in range(i + 1, n):
                key = _pair_key(point_keys[i], point_keys[j])
                if key in distance_cache:
                    d = distance_cache[key]
                else:
                    Xj, yj, names_j = datasets[j]
                    d = float(max_feature_emd(Xi, Xj, y1=yi, y2=yj, feature_names1=names_i, feature_names2=names_j))
                    distance_cache[key] = d
                D[i, j] = D[j, i] = d
        return D

    def select_cluster_points(points, n_select):
        n_select = int(max(n_select, 0))
        if n_select == 0:
            return []

        unevaluated_points = [
            point for point in points
            if point_key(point) not in score_cache
        ]
        skipped = len(points) - len(unevaluated_points)
        if skipped:
            print(
                f"[GuidedUCB] Skipping {skipped} previously evaluated point(s) "
                "during representative selection",
                flush=True,
            )
        n_select = min(n_select, len(unevaluated_points))
        if n_select == 0:
            return []

        valid_points, point_keys, datasets = [], [], []
        for point in unevaluated_points:
            rep, p_key = _get_or_build_rep(point)
            if rep is None:
                continue
            valid_points.append(point)
            point_keys.append(p_key)
            datasets.append(rep)

        if not valid_points:
            return []
        n_select = min(n_select, len(valid_points))
        if n_select == len(valid_points):
            return list(valid_points)

        D = _distance_matrix(point_keys, datasets)
        anchor_idx = int(rng.integers(len(valid_points)))
        first_candidates = [i for i in range(len(valid_points)) if i != anchor_idx]
        first_idx = max(first_candidates, key=lambda i: float(D[anchor_idx, i]))
        selected_idx = [first_idx]
        selected_set = {first_idx}

        if n_select >= 2:
            # Complete the double sweep: after finding the point farthest from
            # the random anchor, find the point farthest from that first point.
            # The random anchor is a valid candidate and may be selected again.
            second_candidates = [
                i for i in range(len(valid_points))
                if i not in selected_set
            ]
            second_idx = max(
                second_candidates,
                key=lambda i: float(D[first_idx, i]),
            )
            selected_idx.append(second_idx)
            selected_set.add(second_idx)

        while len(selected_idx) < n_select:
            best_idx, best_min_dist = None, -np.inf
            for idx in range(len(valid_points)):
                if idx in selected_set:
                    continue
                min_dist = float(np.min(D[idx, selected_idx]))
                if min_dist > best_min_dist:
                    best_min_dist = min_dist
                    best_idx = idx
            if best_idx is None:
                break
            selected_idx.append(best_idx)
            selected_set.add(best_idx)

        _print_representative_distances(
            "GuidedUCB", valid_points, D, selected_idx, anchor_idx,
        )
        return [valid_points[i] for i in selected_idx]

    def cluster_points(points, k):
        valid_points, valid_keys, datasets = [], [], []
        t0 = time()
        for point in points:
            rep, p_key = _get_or_build_rep(point)
            if rep is None:
                continue
            valid_points.append(point)
            valid_keys.append(p_key)
            datasets.append(rep)
        print(f"[GuidedUCB] Prepared {len(valid_points)} valid points in {time() - t0:.2f}s")
        if len(valid_points) <= 1:
            clusters = {0: valid_points}
            _print_cluster_members("GuidedUCB", clusters)
            return clusters

        t0 = time()
        D = _distance_matrix(valid_keys, datasets)
        print(
            f"[GuidedUCB] Distance matrix ({len(valid_points)}x{len(valid_points)}) "
            f"in {time() - t0:.2f}s"
        )

        t0 = time()
        labels, medoid_indices = _kmedoids_labels(D, k, rng)
        print(f"[GuidedUCB] K-medoids in {time() - t0:.2f}s")
        for cluster_id, medoid_idx in enumerate(medoid_indices):
            print(
                f"[GuidedUCB]   Cluster {cluster_id} medoid: "
                f"point {medoid_idx + 1} {valid_points[medoid_idx]!r}",
                flush=True,
            )

        clusters = defaultdict(list)
        for point, label in zip(valid_points, labels):
            clusters[int(label)].append(point)
        _print_cluster_members("GuidedUCB", clusters)
        return clusters

    def cluster_stats(points):
        scores = [score_cache[point_key(p)] for p in points if point_key(p) in score_cache]
        if not scores:
            return 0.0, 0
        return float(np.mean(scores)), len(scores)

    def ucb(mean, n, total):
        if n == 0:
            return float("inf")
        # print("ucb_c:",ucb_c,"mean:",mean,"n:",n,"total:",total)
        return mean + ucb_c * np.sqrt(np.log(total + 1) / n)

    total_evals = 0

    def _ensure_evaluated(point, stage):
        nonlocal budget, total_evals
        key = point_key(point)
        if key in score_cache:
            return score_cache[key], evaluator.evaluate(point), False
        if budget <= 0:
            return None, None, False
        metrics = evaluator.evaluate(point)
        score = point_score(metrics)
        score_cache[key] = score
        point_map[key] = point
        history.append({"stage": stage, "point": point, "score": score, "metrics": metrics})
        budget -= 1
        total_evals += 1
        return score, metrics, True

    def _ensure_materialized(point):
        rep, key = _get_or_build_rep(point)
        return rep is not None, key

    def _label_best_vs_others(best_cluster, clusters):
        """Label materialized parameter vectors immediately before RF selection."""
        rows = []
        best_keys = {
            point_key(point)
            for point in best_cluster["materialized_points"]
        }
        seen = set()
        for cluster in clusters:
            cluster_value = float(cluster["mean"])
            for point in cluster["materialized_points"]:
                key = point_key(point)
                if key in seen:
                    continue
                seen.add(key)
                rows.append({
                    "point": point,
                    "is_good": int(key in best_keys),
                    "cluster_value": cluster_value,
                })
        return rows

    def _cluster_centroid_point(cluster):
        anchors = cluster["materialized_points"] or cluster["points"]
        if not anchors:
            return None
        if len(anchors) == 1:
            return anchors[0]

        best_point = None
        best_total_dist = float("inf")
        for candidate in anchors:
            total_dist = 0.0
            for other in anchors:
                if point_key(candidate) == point_key(other):
                    continue
                total_dist += _point_distance(candidate, other)
            if total_dist < best_total_dist:
                best_total_dist = total_dist
                best_point = candidate
        return best_point if best_point is not None else anchors[0]

    def _assign_point_to_cluster(point, split_clusters):
        best_idx = None
        best_dist = float("inf")
        for cluster_idx, cluster in enumerate(split_clusters):
            centroid = _cluster_centroid_point(cluster)
            if centroid is None:
                dist = float("inf")
            elif point_key(centroid) == point_key(point):
                dist = 0.0
            else:
                dist = float(_point_distance(point, centroid))
            if dist < best_dist:
                best_dist = dist
                best_idx = cluster_idx
        return int(best_idx if best_idx is not None else 0), float(best_dist)

    def _evaluate_representatives(cluster, stage, n_points):
        for point in select_cluster_points(cluster["materialized_points"], n_points):
            if budget <= 0:
                break
            _ensure_evaluated(point, stage)
        cluster["mean"], cluster["n"] = cluster_stats(cluster["materialized_points"])

    def _split_leaf(parent_leaf, split_count, stage_prefix, sample_size, eval_reps):
        seed_source = parent_leaf["candidate_pool"]
        if parent_leaf["path"] != "root" and parent_leaf["materialized_points"]:
            seed_source = parent_leaf["materialized_points"]
        sample_size = min(len(seed_source), max(int(sample_size), int(split_count)))
        seed_points = lhs_like_sample(seed_source, sample_size, rng)
        seed_clusters_map = cluster_points(seed_points, split_count)

        split_clusters = []
        for points in seed_clusters_map.values():
            split_clusters.append({
                "points": list(points),
                "candidate_pool": list(points),
                "materialized_points": list(points),
                "mean": 0.0,
                "n": 0,
                "depth": parent_leaf["depth"] + 1,
                "path": "",
            })
        split_clusters.sort(key=lambda c: min((point_key(p) for p in c["materialized_points"]), default=()))

        for idx, cluster in enumerate(split_clusters):
            cluster["path"] = f"{parent_leaf['path']}.{idx}"
            _evaluate_representatives(cluster, stage_prefix, eval_reps)

        split_clusters.sort(key=lambda c: (c["mean"], c["n"]), reverse=True)
        return split_clusters

    def _classifier_suggest(training_rows, candidate_points, n_suggest):
        if not training_rows or not candidate_points:
            return []
        y_train = np.asarray([row["is_good"] for row in training_rows], dtype=int)

        if len(np.unique(y_train)) < 2:
            cand_idx = list(range(len(candidate_points)))
            rng.shuffle(cand_idx)
            return [candidate_points[i] for i in cand_idx[:n_suggest]]

        if cluster_predictor == "rf":
            # Keep the original RF representation unchanged for reproducibility.
            X_train = np.vstack([encode_point(row["point"]) for row in training_rows])
            X_cand = np.vstack([encode_point(point) for point in candidate_points])
            clf = RandomForestClassifier(
                n_estimators=int(rf_estimators),
                max_depth=rf_max_depth,
                random_state=random_state,
                n_jobs=-1,
                class_weight="balanced",
            )
        else:
            try:
                from catboost import CatBoostClassifier
            except ImportError as exc:
                raise ImportError(
                    "The CatBoost cluster predictor requires the optional "
                    "'catboost' package. Install it with: pip install catboost"
                ) from exc

            train_dicts = [encode_point_mixed(row["point"]) for row in training_rows]
            candidate_dicts = [encode_point_mixed(point) for point in candidate_points]
            feature_names = sorted({key for row in train_dicts + candidate_dicts for key in row})
            categorical_indices = []
            for feature_idx, name in enumerate(feature_names):
                values = [row.get(name) for row in train_dicts + candidate_dicts]
                if any(isinstance(value, str) for value in values if value is not None):
                    categorical_indices.append(feature_idx)

            def as_rows(encoded_points):
                rows = []
                for encoded in encoded_points:
                    rows.append([
                        encoded.get(name, "__missing__" if idx in categorical_indices else np.nan)
                        for idx, name in enumerate(feature_names)
                    ])
                return rows

            X_train = as_rows(train_dicts)
            X_cand = as_rows(candidate_dicts)
            clf = CatBoostClassifier(
                iterations=int(rf_estimators),
                depth=int(rf_max_depth) if rf_max_depth is not None else 4,
                learning_rate=0.03,
                loss_function="Logloss",
                auto_class_weights="Balanced",
                random_seed=random_state,
                verbose=False,
                allow_writing_files=False,
                thread_count=-1,
            )
        print(
            f"[GuidedUCB] {cluster_predictor} model refit before selection | "
            f"rows={len(training_rows)} "
            f"| trees={int(rf_estimators)}"
        )
        if cluster_predictor == "catboost":
            clf.fit(X_train, y_train, cat_features=categorical_indices)
        else:
            clf.fit(X_train, y_train)
        proba = clf.predict_proba(X_cand)
        good_col = int(np.where(clf.classes_ == 1)[0][0])
        ranked = np.argsort(proba[:, good_col])[::-1][:n_suggest]
        return [candidate_points[int(i)] for i in ranked]

    root_leaf = {
        "points": list(all_points),
        "candidate_pool": list(all_points),
        "materialized_points": [],
        "mean": float("inf"),
        "n": 0,
        "depth": -1,
        "path": "root",
    }
    active_clusters = [root_leaf]

    total_materialization_budget = max(int(materialization_budget), 1)
    materialization_remaining = total_materialization_budget
    initial_materialization = min(
        len(all_points),
        max(int(initial_clusters), int(np.ceil(0.30 * total_materialization_budget))),
    )
    materialization_remaining -= initial_materialization
    print(
        f"[GuidedUCB] Initial partial materialization: {initial_materialization}/"
        f"{len(all_points)} candidate points | "
        f"materialization remaining={materialization_remaining}/{total_materialization_budget}"
    )

    round_idx = 0
    while budget > 0 and materialization_remaining > 0 and active_clusters:
        round_idx += 1
        best_cluster = max(active_clusters, key=lambda c: ucb(c["mean"], c["n"], total_evals))
        print(
            f"[GuidedUCB] Round {round_idx} | eval_budget={budget} | "
            f"materialization_budget={materialization_remaining} | "
            f"cluster={best_cluster['path']} | candidates={len(best_cluster['candidate_pool'])}"
        )
        if len(best_cluster["candidate_pool"]) <= 1:
            for point in best_cluster["candidate_pool"]:
                _ensure_evaluated(point, "single")
            print("[GuidedUCB] Stopping: selected cluster has <= 1 candidate left.")
            break

        sample_target = (
            initial_materialization
            if best_cluster["path"] == "root"
            else max(len(best_cluster["materialized_points"]), refine_per_cluster)
        )
        split_count = initial_clusters if best_cluster["path"] == "root" else refine_clusters
        eval_reps = initial_per_cluster if best_cluster["path"] == "root" else refine_per_cluster
        split_clusters = _split_leaf(
            best_cluster,
            split_count,
            "init" if best_cluster["path"] == "root" else "refine",
            sample_target,
            eval_reps,
        )
        if len(split_clusters) < 2:
            print(f"[GuidedUCB] Round {round_idx} | split produced < 2 clusters, stopping.")
            break

        good_cluster = split_clusters[0]
        if best_cluster in active_clusters:
            active_clusters.remove(best_cluster)

        # Retrain only at the point-selection boundary.  The positive class is
        # the currently best child; every other active/materialized cluster is
        # the negative class.  Unmaterialized candidates remain unassigned and
        # are represented only by their cheap pipeline-parameter encoding.
        classification_clusters = list(active_clusters) + list(split_clusters)
        training_rows = _label_best_vs_others(good_cluster, classification_clusters)
        print(
            f"[GuidedUCB] Round {round_idx} | good cluster path={good_cluster['path']} "
            f"| good materialized={len(good_cluster['materialized_points'])} "
            f"| RF training rows={len(training_rows)} "
            f"(best cluster vs all others)"
        )

        unknown_candidates = [
            point for point in all_points
            if point_key(point) not in materialized_keys
        ]
        good_materialized_keys = {point_key(p) for p in good_cluster["materialized_points"]}
        print(
            f"[GuidedUCB] Round {round_idx} | unknown candidates remaining after split: "
            f"{len(unknown_candidates)}"
        )
        if not unknown_candidates or budget <= 0:
            for cluster in split_clusters:
                if cluster is good_cluster:
                    unique_points = {}
                    for point in cluster["points"]:
                        key = point_key(point)
                        if key in good_materialized_keys:
                            unique_points[key] = point
                    cluster["points"] = list(unique_points.values())
                active_clusters.append(cluster)
            continue

        n_suggest = min(
            max(int(np.floor(materialization_remaining / 4.0)), 1),
            len(unknown_candidates),
        )
        print(
            f"[GuidedUCB] Round {round_idx} | {cluster_predictor} suggesting "
            f"{n_suggest} points from "
            f"{len(unknown_candidates)} candidates"
        )
        suggested_points = _classifier_suggest(training_rows, unknown_candidates, n_suggest)
        planned_new_keys = []
        seen_planned = set()
        for point in suggested_points:
            key = point_key(point)
            if key in score_cache or key in seen_planned:
                continue
            seen_planned.add(key)
            planned_new_keys.append(key)
        print(
            f"[GuidedUCB] Round {round_idx} | {cluster_predictor} "
            f"suggestions={len(suggested_points)} | "
            f"new materializations planned={len(planned_new_keys)}"
        )
        if len(planned_new_keys) > materialization_remaining:
            for cluster in split_clusters:
                active_clusters.append(cluster)
            break
        round_materialized_keys = set()

        adopted_predictor_keys = set()
        for rank, point in enumerate(suggested_points, start=1):
            key = point_key(point)
            was_materialized = key in materialized_keys
            valid_rep, _ = _ensure_materialized(point)
            if not valid_rep:
                continue
            assigned_cluster_idx, assigned_distance = _assign_point_to_cluster(point, split_clusters)
            is_good = assigned_cluster_idx == 0
            if not was_materialized:
                round_materialized_keys.add(key)
            comparison_rows.append({
                "round_path": best_cluster["path"],
                "round_depth": split_clusters[0]["depth"],
                "method": cluster_predictor,
                "rank": rank,
                "point": point,
                "assigned_cluster": assigned_cluster_idx,
                "assigned_distance": assigned_distance,
                "is_good_hit": int(is_good),
                "score": float(score_cache.get(key, float("nan"))) if key in score_cache else float("nan"),
                "was_new_evaluation": 0,
            })

            target_cluster = split_clusters[assigned_cluster_idx]
            if key not in {point_key(p) for p in target_cluster["candidate_pool"]}:
                target_cluster["candidate_pool"].append(point)
            if key not in {point_key(p) for p in target_cluster["materialized_points"]}:
                target_cluster["materialized_points"].append(point)
            if is_good and key not in {point_key(p) for p in target_cluster["points"]}:
                target_cluster["points"].append(point)
            target_cluster["mean"], target_cluster["n"] = cluster_stats(target_cluster["materialized_points"])
            if is_good:
                adopted_predictor_keys.add(key)

        materialization_spent = len(round_materialized_keys)
        materialization_remaining = max(materialization_remaining - materialization_spent, 0)
        for cluster in split_clusters:
            if cluster is good_cluster:
                unique_points = {}
                for point in cluster["points"]:
                    key = point_key(point)
                    if key in adopted_predictor_keys or key in good_materialized_keys:
                        unique_points[key] = point
                cluster["points"] = list(unique_points.values())
            active_clusters.append(cluster)

    if not score_cache:
        return None, 0.0, history, comparison_rows

    best_key = max(score_cache, key=lambda k: score_cache[k])
    return point_map[best_key], score_cache[best_key], history, comparison_rows
