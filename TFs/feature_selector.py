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
        f_scores, _ = f_classif(X, y)
        self.idx = np.argsort(f_scores)[::-1][: self.k]
        return X[:, self.idx], y

    def transform(self, X):
        return X[:, self.idx]
