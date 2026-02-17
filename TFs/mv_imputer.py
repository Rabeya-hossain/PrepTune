from __future__ import annotations

from sklearn.impute import KNNImputer, SimpleImputer

from .base import BaseTF


class ImputationTF(BaseTF):
    method = "imputation"

    def __init__(self, param):
        self.param = param
        self.imputer = None

    def _build(self):
        if self.param == "mean":
            return SimpleImputer(strategy="mean")
        if self.param == "median":
            return SimpleImputer(strategy="median")
        if self.param == "mode":
            return SimpleImputer(strategy="most_frequent")
        return KNNImputer(n_neighbors=int(self.param))

    def fit_transform(self, X, y=None):
        if self.param == "identity":
            self.imputer = None
            return X, y
        self.imputer = self._build()
        return self.imputer.fit_transform(X), y

    def transform(self, X):
        if self.imputer is None:
            return X
        return self.imputer.transform(X)
