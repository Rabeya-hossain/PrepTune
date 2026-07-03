from __future__ import annotations

import numpy as np

from .base import BaseTF


class HardWinsorTF(BaseTF):
    """Harsh two-sided quantile clipping (winsorization), threshold-driven.

    For each non-binary column, values below the ``q`` quantile and above the
    ``1 - q`` quantile (estimated on the training split) are hard-clipped to those
    bounds. ``q`` is an aggressive knob: small changes in ``q`` can sharply change
    which extreme values survive, so accuracy has a narrow peak at a specific ``q``.
    This is a much finer / harsher control than DiffPrep's coarse fixed outlier
    thresholds (ZS 2/3/4, MAD 2/2.5/3, IQR 1/1.5/2), so a fine ``q`` needle is a
    value guided_ucb's sensitivity filter locks onto but budget-limited BO/TPOT miss.

    Name-preserving: column count/order unchanged (column j in -> column j out).
    Fit on train only -> no leakage. Binary / low-cardinality columns (< min_unique
    distinct values, e.g. one-hot dummies) are left untouched.
    """

    method = "hard_winsor"

    def __init__(self, q=0.05, min_unique=12):
        self.q = float(q)
        self.min_unique = int(min_unique)
        self._bounds = None  # list of (lo, hi) or None per column

    def fit_transform(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q = min(max(self.q, 0.0), 0.49)
        self._bounds = []
        out = np.array(X, dtype=float, copy=True)
        for j in range(X.shape[1]):
            col = X[:, j]
            finite = col[np.isfinite(col)]
            if finite.size < 3 or np.unique(finite).size < self.min_unique or q <= 0.0:
                self._bounds.append(None)
                continue
            lo = float(np.quantile(finite, q))
            hi = float(np.quantile(finite, 1.0 - q))
            if hi <= lo:
                self._bounds.append(None)
                continue
            self._bounds.append((lo, hi))
            out[:, j] = np.clip(out[:, j], lo, hi)
        return out, y

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if self._bounds is None:
            return X
        out = np.array(X, dtype=float, copy=True)
        for j, b in enumerate(self._bounds):
            if b is not None:
                out[:, j] = np.clip(out[:, j], b[0], b[1])
        return out
