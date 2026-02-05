from __future__ import annotations

from sklearn.preprocessing import StandardScaler

from .base import BaseTF


class StandardScalerTF(BaseTF):
    method = "scaler"

    def __init__(self):
        self.scaler = StandardScaler()

    def fit_transform(self, X, y=None):
        return self.scaler.fit_transform(X), y

    def transform(self, X):
        return self.scaler.transform(X)
