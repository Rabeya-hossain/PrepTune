from __future__ import annotations

from typing import Iterable, List

import numpy as np


def lhs_like_sample(points: List, n: int, rng: np.random.Generator):
    if len(points) <= n:
        return list(points)

    ops = [op for op, _ in points[0]]
    def _key(v):
        if isinstance(v, dict):
            return tuple(sorted((k, _key(val)) for k, val in v.items()))
        if isinstance(v, (list, tuple)):
            return tuple(_key(x) for x in v)
        return v

    values = {
        i: list(dict.fromkeys(_key(p[i][1]) for p in points))
        for i in range(len(points[0]))
    }
    value_to_idx = {
        i: {v: idx for idx, v in enumerate(vals)}
        for i, vals in values.items()
    }

    lhs = {}
    for stage_idx in range(len(points[0])):
        vals = list(values[stage_idx])
        k = len(vals)
        bins = np.linspace(0, k, n + 1, dtype=int)
        picks = []
        for j in range(n):
            lo = bins[j]
            hi = max(bins[j + 1], lo + 1)
            hi = min(hi, k)
            idx = rng.integers(lo, hi)
            picks.append(vals[idx])
        rng.shuffle(picks)
        lhs[stage_idx] = picks

    scores = []
    for idx, p in enumerate(points):
        score = 0
        for stage_idx, (_, val) in enumerate(p):
            val_idx = value_to_idx[stage_idx][_key(val)]
            lhs_idx = value_to_idx[stage_idx][lhs[stage_idx][idx % n]]
            score += abs(
                val_idx - lhs_idx
            )
        scores.append((score, idx))

    scores.sort(key=lambda x: x[0])
    selected_idx = [idx for _, idx in scores[:n]]
    # print("sampled points:", [points[i] for i in selected_idx])
    return [points[i] for i in selected_idx]
