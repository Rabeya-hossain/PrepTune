from __future__ import annotations

import numpy as np
from sklearn.feature_selection import f_classif

from .base import BaseTF


class FeatureSelectionTF(BaseTF):
    method = "feature_selection"

    def __init__(self, k):
        self.k = max(1, int(k))
        self.idx = None

    def fit_transform(self, X, y=None):
        X = np.asarray(X)
        n_features = X.shape[1]
        if n_features == 0:
            self.idx = np.array([], dtype=int)
            return X, y

        f_scores, _ = f_classif(X, y)
        f_scores = np.asarray(f_scores, dtype=float)

        # Align ranking with sklearn SelectKBest: non-finite scores are least useful.
        non_finite = ~np.isfinite(f_scores)
        if np.any(non_finite):
            f_scores = f_scores.copy()
            f_scores[non_finite] = -np.inf

        k = min(self.k, n_features)
        order = np.argsort(f_scores, kind="stable")
        self.idx = order[-k:][::-1]
        return X[:, self.idx], y

    def transform(self, X):
        return X[:, self.idx]
