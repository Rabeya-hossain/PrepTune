from __future__ import annotations

import numpy as np

from .base import BaseTF


class SMOTETF(BaseTF):
    method = "smote"

    def __init__(self, k_neighbors=5, sampling_ratio="auto", random_state=42):
        self.k_neighbors = int(k_neighbors) if k_neighbors is not None else 5
        self.sampling_ratio = sampling_ratio if sampling_ratio is not None else "auto"
        self.random_state = random_state

    def fit_transform(self, X, y=None):
        if y is None:
            return None
        classes, counts = np.unique(y, return_counts=True)
        if len(classes) < 2:
            return None
        if counts.min() <= self.k_neighbors:
            return None

        from imblearn.over_sampling import SMOTE

        smote = SMOTE(
            k_neighbors=self.k_neighbors,
            sampling_strategy=self.sampling_ratio,
            random_state=self.random_state,
        )
        X_res, y_res = smote.fit_resample(X, y)
        return X_res, y_res

    def transform(self, X):
        return X
