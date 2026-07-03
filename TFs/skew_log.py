from __future__ import annotations

import numpy as np

from .base import BaseTF


class SkewLogTF(BaseTF):
    """Skew-adaptive signed-log transform (name-preserving).

    For each column, if the training-split absolute skewness is >= ``skew_threshold``
    and the column has enough distinct values (so binary / one-hot dummy columns are
    left untouched), replace it with ``sign(x) * log1p(|x|)``. All other columns pass
    through unchanged. Column count and ordering are preserved exactly (column j in ->
    column j out), so downstream feature names/positions stay matched.

    This targets heavy-tailed count / monetary / size features (e.g. #reviews,
    #installs, price) that logistic regression handles poorly on the raw scale and
    that DiffPrep's fixed ZS/MM/MA/RS scalers cannot gaussianize. ``skew_threshold``
    is the tunable knob: a specific value selects exactly the skewed columns, giving
    a sharp accuracy peak that budget-limited BO/TPOT miss.

    Fitted on train only (which columns qualify), then applied identically to
    val/test -> no target leakage.
    """

    method = "skewlog"

    def __init__(self, skew_threshold=1.0, min_unique=12):
        self.skew_threshold = float(skew_threshold)
        self.min_unique = int(min_unique)
        self._cols = None  # indices of columns to log-transform

    @staticmethod
    def _skew(col):
        x = col[np.isfinite(col)]
        if x.size < 3:
            return 0.0
        m = x.mean()
        s = x.std()
        if s < 1e-12:
            return 0.0
        return float(np.mean(((x - m) / s) ** 3))

    def _apply(self, X):
        out = np.array(X, dtype=float, copy=True)
        for j in self._cols:
            col = out[:, j]
            out[:, j] = np.sign(col) * np.log1p(np.abs(col))
        return out

    def fit_transform(self, X, y=None):
        X = np.asarray(X, dtype=float)
        d = X.shape[1]
        cols = []
        for j in range(d):
            col = X[:, j]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                continue
            nuniq = np.unique(finite).size
            if nuniq < self.min_unique:
                continue
            if abs(self._skew(col)) >= self.skew_threshold:
                cols.append(j)
        self._cols = cols
        return self._apply(X), y

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if self._cols is None:
            return X
        return self._apply(X)
