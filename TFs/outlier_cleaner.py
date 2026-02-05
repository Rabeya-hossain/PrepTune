from __future__ import annotations

import numpy as np
from scipy.stats import zscore
from sklearn.impute import SimpleImputer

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


class OutlierCleanerTF(BaseTF):
    method = "cleaning_outliers"

    def __init__(self, method="ZS", param=None, nstd=None, k=None, nmad=None):
        self.method = method
        if isinstance(self.method, str) and "_" in self.method:
            base, val = self.method.split("_", 1)
            self.method = base
            try:
                param = float(val)
            except ValueError:
                param = None

        if self.method == "ZS":
            self.nstd = float(param) if param is not None else (nstd if nstd is not None else 3)
            self.k = None
            self.nmad = None
        elif self.method == "IQR":
            self.k = float(param) if param is not None else (k if k is not None else 1.5)
            self.nstd = None
            self.nmad = None
        elif self.method == "MAD":
            self.nmad = float(param) if param is not None else (nmad if nmad is not None else 2.5)
            self.nstd = None
            self.k = None
        else:
            raise ValueError(f"Invalid outlier method: {self.method}")

        self.imputer = SimpleImputer()

    def _fit_detector(self, X):
        if self.method == "ZS":
            mean = X.mean(axis=0)
            std = X.std(axis=0)
            cut_off = std * self.nstd
            self.lower = (mean - cut_off).reshape(1, -1)
            self.upper = (mean + cut_off).reshape(1, -1)
        elif self.method == "IQR":
            q25 = np.percentile(X, 25, axis=0)
            q75 = np.percentile(X, 75, axis=0)
            iqr = q75 - q25
            cut_off = iqr * self.k
            self.lower = (q25 - cut_off).reshape(1, -1)
            self.upper = (q75 + cut_off).reshape(1, -1)
        else:
            median = np.median(X, axis=0, keepdims=True)
            mad = np.median(np.abs(X - median), axis=0, keepdims=True)
            self.lower = (median - self.nmad * mad).reshape(1, -1)
            self.upper = (median + self.nmad * mad).reshape(1, -1)

    def _detect(self, X):
        great = X > self.upper
        low = X < self.lower
        return np.logical_or(great, low)

    def fit_transform(self, X, y=None):
        self._fit_detector(X)
        indicator = self._detect(X)
        X_clean = X.copy()
        X_clean[indicator] = np.nan
        self.imputer.fit(X_clean)
        X_trans = self.imputer.transform(X_clean)
        return X_trans, y

    def transform(self, X):
        indicator = self._detect(X)
        X_trans = X.copy()
        X_trans[indicator] = np.nan
        return self.imputer.transform(X_trans)
