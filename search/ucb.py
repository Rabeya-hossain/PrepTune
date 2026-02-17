from __future__ import annotations

from collections import defaultdict
from typing import Callable, List, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import MDS

from HPO_feb.metrics.emd import compute_emd_distance_matrix
from HPO_feb.search.sampling import lhs_like_sample


def ucb_cluster_search(
    search_space,
    eval_fn: Callable,
    *,
    transform_fn: Callable,
    budget: int,
    random_state: int = 42,
    initial_sample: int = 100,
    initial_clusters: int = 2,
    initial_per_cluster: int = 2,
    refine_clusters: int = 2,
    refine_per_cluster: int = 2,
    refine_additional_ratio: float = 0.3,
    ucb_c: float = 2.0,
):
    import warnings
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(random_state)
    all_points = list(search_space)

    def point_key(point):
        return tuple((op, repr(param)) for op, param in point)

    eval_cache = {}
    point_map = {}
    history = []

    def sample(points, n):
        return lhs_like_sample(points, n, rng)

    def cluster_points(points, k):
        valid = []
        datasets = []

        for pt in points:
            ctx = transform_fn(pt)
            # print(f"Transformed point: {pt} | dataset : {ctx['Xtr'][0:5]}")
            if ctx is not None:
                valid.append(pt)
                datasets.append(ctx["Xtr"])

        if len(valid) <= 1:
            return {0: valid}

        D = compute_emd_distance_matrix(datasets)

        mds = MDS(
            n_components=min(5, len(valid) - 1),
            dissimilarity="precomputed",
            random_state=random_state,
        )
        X_embed = mds.fit_transform(D)

        labels = KMeans(
            n_clusters=min(k, len(valid)),
            random_state=random_state,
        ).fit_predict(X_embed)

        clusters = defaultdict(list)
        for pt, lab in zip(valid, labels):
            clusters[lab].append(pt)

        return clusters

    def cluster_stats(points):
        scores = [
            eval_cache[point_key(pt)]
            for pt in points
            if point_key(pt) in eval_cache
        ]
        if not scores:
            return 0.0, 0
        return float(np.mean(scores)), len(scores)

    def ucb(mean, n, total):
        if n == 0:
            return float("inf")
        return mean + ucb_c * np.sqrt(np.log(total + 1) / n)

    print(f"[UCB] Sampling initial points: {min(initial_sample, len(all_points))}")
    init_pts = sample(all_points, min(initial_sample, len(all_points)))
    print(f"[UCB] Clustering initial points into {initial_clusters} clusters")
    init_clusters_map = cluster_points(init_pts, initial_clusters)

    clusters = []
    total_evals = 0

    for pts in init_clusters_map.values():
        for pt in sample(pts, initial_per_cluster):
            if budget <= 0:
                break
            acc = eval_fn(pt)
            key = point_key(pt)
            eval_cache[key] = acc
            point_map[key] = pt
            history.append({"stage": "init", "point": pt, "acc": acc})
            budget -= 1
            total_evals += 1

        mean, n = cluster_stats(pts)
        clusters.append({"points": pts, "mean": mean, "n": n})

    while budget > 0:
        print(f"[UCB] Budget remaining: {budget} | total evals: {total_evals}")
        best_cluster = max(
            clusters,
            key=lambda c: ucb(c["mean"], c["n"], total_evals),
        )

        if len(best_cluster["points"]) <= 1:
            break

        print(f"[UCB] Refining best cluster into {refine_clusters} sub-clusters")
        children = cluster_points(
            best_cluster["points"],
            refine_clusters,
        )

        clusters.remove(best_cluster)

        for pts in children.values():
            print(f"[UCB] Evaluating up to {refine_per_cluster} points in a sub-cluster")
            for pt in sample(pts, refine_per_cluster):
                if budget <= 0:
                    break
                acc = eval_fn(pt)
                key = point_key(pt)
                eval_cache[key] = acc
                point_map[key] = pt
                history.append({"stage": "refine", "point": pt, "acc": acc})
                budget -= 1
                total_evals += 1

            mean, n = cluster_stats(pts)
            clusters.append({"points": pts, "mean": mean, "n": n})

    best_key = max(eval_cache, key=lambda k: eval_cache[k])
    return point_map[best_key], eval_cache[best_key], history
