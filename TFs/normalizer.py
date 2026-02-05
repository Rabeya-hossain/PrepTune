from __future__ import annotations

from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler

from .base import BaseTF


class StandardScalerTF(BaseTF):
    method = "scaler"

    def __init__(self, method="ZS"):
        self.method = method
        if self.method == "ZS":
            self.scaler = StandardScaler()
        elif self.method == "MM":
            self.scaler = MinMaxScaler(clip=True)
        elif self.method == "MA":
            self.scaler = MaxAbsScaler()
        elif self.method == "RS":
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Invalid normalization method: {self.method}")

    def fit_transform(self, X, y=None):
        return self.scaler.fit_transform(X), y

    def transform(self, X):
        X = self.scaler.transform(X)
        return X.clip(-1e10, 1e10)
