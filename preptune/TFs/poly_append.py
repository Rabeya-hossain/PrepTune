from __future__ import annotations

import numpy as np
from sklearn.preprocessing import PolynomialFeatures

from .base import BaseTF


class PolyAppendTF(BaseTF):
    """Append polynomial / interaction features while keeping originals intact.

    Name-preserving: the original columns are passed through unchanged (same
    position/name) and new polynomial cross/square terms — built from the first
    ``top_k`` columns (which are the highest-ranked features when a
    feature_selection step precedes this one) — are appended after them.

    Tunable parameters:
      - degree:           polynomial degree (1 = no new terms, just originals).
      - top_k:            how many leading columns to expand (caps blow-up).
      - interaction_only: if True, only cross terms (no x_i^2).
    """

    method = "poly_append"

    def __init__(self, degree=2, top_k=20, interaction_only=False):
        self.degree = max(1, int(degree))
        self.top_k = int(top_k) if top_k is not None else None
        self.interaction_only = bool(interaction_only)
        self._poly = None
        self._kk = None

    def fit_transform(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if self.degree < 2:
            self._poly = None
            return X, y
        d = X.shape[1]
        self._kk = d if self.top_k is None else min(self.top_k, d)
        self._poly = PolynomialFeatures(
            degree=self.degree,
            include_bias=False,
            interaction_only=self.interaction_only,
        )
        extra = self._poly.fit_transform(X[:, : self._kk])
        # drop the degree-1 block (first kk cols) -> keep only the new terms
        extra = extra[:, self._kk:]
        return np.hstack([X, extra]), y

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if self._poly is None:
            return X
        extra = self._poly.transform(X[:, : self._kk])[:, self._kk:]
        return np.hstack([X, extra])
