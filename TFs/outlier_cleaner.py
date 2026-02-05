from __future__ import annotations

import numpy as np
from scipy.stats import zscore

from .base import BaseTF


class ZScoreOutlierTF(BaseTF):
    method = "zscore"

    def __init__(self, threshold, min_keep_ratio=0.3):
        self.threshold = threshold
        self.min_keep_ratio = min_keep_ratio

    def fit_transform(self, X, y=None):
        z = np.abs(zscore(X, axis=0, nan_policy="omit"))
        mask = (z < self.threshold).all(axis=1)
        if mask.mean() < self.min_keep_ratio:
            return None
        X2 = X[mask]
        y2 = None if y is None else y[mask]
        return X2, y2

    def transform(self, X):
        return X
