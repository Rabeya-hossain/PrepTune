from __future__ import annotations

from collections import defaultdict
from time import time

import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import MDS

from HPO_feb.metrics.emd import max_feature_emd
from HPO_feb.search.sampling import lhs_like_sample


def ucb_cluster_search(
    search_space,
    evaluator,
    *,
    budget: int,
    random_state: int = 42,
    initial_sample: int = 100,
    initial_clusters: int = 2,
    initial_per_cluster: int = 2,
    refine_clusters: int = 2,
    refine_per_cluster: int = 2,
    refine_additional_ratio: float = 0.3,
    ucb_c: float = 2.0,
    cluster_repr_k: int | None = 500,
):
    del refine_additional_ratio

    import warnings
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

    def sample(points, n):
        return lhs_like_sample(points, n, rng)

    # ------------------------------------------------------------------
    # Compression: reduce a large Xtr to cluster_repr_k centroids
    # ------------------------------------------------------------------

    def _compress_distribution(X, point_hash):
        X = np.asarray(X, dtype=float)
        n_rows = X.shape[0]
        if cluster_repr_k is None or cluster_repr_k <= 0 or n_rows <= cluster_repr_k:
            weights = np.full(n_rows, 1.0 / max(n_rows, 1), dtype=float)
            return X, weights

        # Deterministic per-point seed so the representation is stable.
        seed = int((random_state * 1000003 + point_hash) % (2**32 - 1))
        kmeans = KMeans(n_clusters=int(cluster_repr_k), random_state=seed, n_init=10)
        labels = kmeans.fit_predict(X)
        counts = np.bincount(labels, minlength=int(cluster_repr_k)).astype(float)
        weights = counts / max(float(counts.sum()), 1.0)
        return kmeans.cluster_centers_, weights

    def _get_or_build_rep(point):
        p_key = point_key(point)
        if p_key in repr_cache:
            return repr_cache[p_key], p_key

        ctx = evaluator.transform(point)
        if ctx is None:
            repr_cache[p_key] = None
            return None, p_key

        p_hash = hash(p_key)
        # return ctx, p_key
        rep = _compress_distribution(ctx["Xtr"], p_hash)
        repr_cache[p_key] = rep
        return rep, p_key

    # ------------------------------------------------------------------
    # Distance matrix with caching
    # ------------------------------------------------------------------

    def _pair_key(k1, k2):
        return (k1, k2) if k1 <= k2 else (k2, k1)

    def _distance_matrix(point_keys, datasets):
        n = len(datasets)
        D = np.zeros((n, n), dtype=float)
        for i in range(n):
            Xi, wi = datasets[i]
            for j in range(i + 1, n):
                key = _pair_key(point_keys[i], point_keys[j])
                if key in distance_cache:
                    d = distance_cache[key]
                else:
                    Xj, wj = datasets[j]
                    d = float(max_feature_emd(Xi, Xj, w1=wi, w2=wj))
                    distance_cache[key] = d
                D[i, j] = D[j, i] = d
        return D

    # ------------------------------------------------------------------
    # Diverse point selection (farthest-point)
    # ------------------------------------------------------------------

    def select_cluster_points(points, n_select):
        n_select = int(min(max(n_select, 0), len(points)))
        if n_select == 0:
            return []
        if n_select == len(points):
            return list(points)

        valid_points, point_keys, datasets = [], [], []
        for point in points:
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
        seed_idx = int(rng.integers(len(valid_points)))
        selected_idx = [seed_idx]
        selected_set = {seed_idx}

        if n_select >= 2 and len(valid_points) > 1:
            farthest_idx = int(np.argmax(D[seed_idx]))
            if farthest_idx not in selected_set:
                selected_idx.append(farthest_idx)
                selected_set.add(farthest_idx)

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

        return [valid_points[i] for i in selected_idx]

    # ------------------------------------------------------------------
    # Clustering via EMD distance matrix + MDS + KMeans
    # ------------------------------------------------------------------

    def cluster_points(points, k):
        valid_points, valid_keys, datasets = [], [], []

        t0 = time()
        for point in points:
            p_key = point_key(point)
            if p_key in repr_cache:
                rep = repr_cache[p_key]
                if rep is None:
                    continue
            else:
                ctx = evaluator.transform(point)
                if ctx is None:
                    repr_cache[p_key] = None
                    continue
                rep = _compress_distribution(ctx["Xtr"], hash(p_key))
                repr_cache[p_key] = rep

            valid_points.append(point)
            valid_keys.append(p_key)
            datasets.append(rep)

        print(f"[UCB] Prepared {len(valid_points)} valid points in {time() - t0:.2f}s")
        if len(valid_points) <= 1:
            return {0: valid_points}

        t0 = time()
        D = _distance_matrix(valid_keys, datasets)
        print(f"[UCB] Distance matrix ({len(valid_points)}x{len(valid_points)}) in {time() - t0:.2f}s")

        t0 = time()
        embedded = MDS(
            n_components=min(5, len(valid_points) - 1),
            dissimilarity="precomputed",
            random_state=random_state,
        ).fit_transform(D)
        print(f"[UCB] MDS embedding in {time() - t0:.2f}s")

        t0 = time()
        labels = KMeans(
            n_clusters=min(k, len(valid_points)),
            random_state=random_state,
        ).fit_predict(embedded)
        print(f"[UCB] KMeans in {time() - t0:.2f}s")

        clusters = defaultdict(list)
        for point, label in zip(valid_points, labels):
            clusters[label].append(point)
        return clusters

    # ------------------------------------------------------------------
    # UCB helpers
    # ------------------------------------------------------------------

    def cluster_stats(points):
        scores = [score_cache[point_key(p)] for p in points if point_key(p) in score_cache]
        if not scores:
            return 0.0, 0
        return float(np.mean(scores)), len(scores)

    def ucb(mean, n, total):
        if n == 0:
            return float("inf")
        return mean + ucb_c * np.sqrt(np.log(total + 1) / n)

    # ------------------------------------------------------------------
    # Main search loop
    # ------------------------------------------------------------------

    print(f"[UCB] Sampling initial points: {min(initial_sample, len(all_points))}")
    init_points = sample(all_points, min(initial_sample, len(all_points)))

    print(f"[UCB] Clustering initial points into {initial_clusters} clusters")
    initial_clusters_map = cluster_points(init_points, initial_clusters)

    clusters = []
    total_evals = 0

    for points in initial_clusters_map.values():
        for point in select_cluster_points(points, initial_per_cluster):
            if budget <= 0:
                break

            metrics = evaluator.evaluate(point)
            score = float(metrics.get("val_score", metrics.get("val_acc", 0.0)))
            key = point_key(point)
            score_cache[key] = score
            point_map[key] = point
            history.append({"stage": "init", "point": point, "score": score, "metrics": metrics})
            budget -= 1
            total_evals += 1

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

                metrics = evaluator.evaluate(point)
                score = float(metrics.get("val_score", metrics.get("val_acc", 0.0)))
                key = point_key(point)
                score_cache[key] = score
                point_map[key] = point
                history.append({"stage": "refine", "point": point, "score": score, "metrics": metrics})
                budget -= 1
                total_evals += 1

            mean, n = cluster_stats(points)
            clusters.append({"points": points, "mean": mean, "n": n})

    if not score_cache:
        return None, 0.0, history

    best_key = max(score_cache, key=lambda k: score_cache[k])
    return point_map[best_key], score_cache[best_key], history
