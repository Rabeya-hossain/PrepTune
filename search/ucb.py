from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import MDS

from HPO_feb.metrics.emd import compute_emd_distance_matrix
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

    def sample(points, n):
        return lhs_like_sample(points, n, rng)

    def cluster_points(points, k):
        valid_points = []
        datasets = []

        for point in points:
            ctx = evaluator.transform(point)
            if ctx is None:
                continue
            valid_points.append(point)
            datasets.append(ctx["Xtr"])

        if len(valid_points) <= 1:
            return {0: valid_points}

        distance_matrix = compute_emd_distance_matrix(datasets)
        embedded = MDS(
            n_components=min(5, len(valid_points) - 1),
            dissimilarity="precomputed",
            random_state=random_state,
        ).fit_transform(distance_matrix)

        labels = KMeans(
            n_clusters=min(k, len(valid_points)),
            random_state=random_state,
        ).fit_predict(embedded)

        clusters = defaultdict(list)
        for point, label in zip(valid_points, labels):
            clusters[label].append(point)
        return clusters

    def cluster_stats(points):
        scores = [score_cache[point_key(point)] for point in points if point_key(point) in score_cache]
        if not scores:
            return 0.0, 0
        return float(np.mean(scores)), len(scores)

    def ucb(mean, n, total):
        if n == 0:
            return float("inf")
        return mean + ucb_c * np.sqrt(np.log(total + 1) / n)

    print(f"[UCB] Sampling initial points: {min(initial_sample, len(all_points))}")
    init_points = sample(all_points, min(initial_sample, len(all_points)))

    print(f"[UCB] Clustering initial points into {initial_clusters} clusters")
    initial_clusters_map = cluster_points(init_points, initial_clusters)

    clusters = []
    total_evals = 0

    for points in initial_clusters_map.values():
        for point in sample(points, initial_per_cluster):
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
            for point in sample(points, refine_per_cluster):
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
