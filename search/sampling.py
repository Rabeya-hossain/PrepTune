from __future__ import annotations

from typing import Iterable, List

import numpy as np


def lhs_like_sample(points: List, n: int, rng: np.random.Generator):
    if len(points) <= n:
        return list(points)

    ops = [op for op, _ in points[0]]
    values = {op: list(dict.fromkeys(p[i][1] for p in points)) for i, op in enumerate(ops)}

    lhs = {}
    for op in ops:
        vals = np.array(values[op])
        k = len(vals)
        bins = np.linspace(0, k, n + 1, dtype=int)
        picks = []
        for i in range(n):
            lo = bins[i]
            hi = max(bins[i + 1], lo + 1)
            hi = min(hi, k)
            idx = rng.integers(lo, hi)
            picks.append(vals[idx])
        rng.shuffle(picks)
        lhs[op] = picks

    scores = []
    for idx, p in enumerate(points):
        score = 0
        for i, (op, val) in enumerate(p):
            score += abs(values[op].index(val) - values[op].index(lhs[op][idx % n]))
        scores.append((score, idx))

    scores.sort(key=lambda x: x[0])
    selected_idx = [idx for _, idx in scores[:n]]
    return [points[i] for i in selected_idx]
