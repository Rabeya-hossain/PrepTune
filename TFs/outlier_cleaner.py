from __future__ import annotations

import numpy as np
from sklearn.impute import SimpleImputer

from .base import BaseTF


class ZScoreOutlierTF(BaseTF):
    method = "zscore"

    def __init__(self, threshold, min_keep_ratio=0.3):
        self.threshold = float(threshold)
        self.min_keep_ratio = float(min_keep_ratio)

    def fit_transform(self, X, y=None):
        X = np.asarray(X, dtype=float)
        mean = np.nanmean(X, axis=0)
        std = np.nanstd(X, axis=0)
        std = np.where(std == 0.0, 1e-12, std)

        z = np.abs((X - mean.reshape(1, -1)) / std.reshape(1, -1))
        mask = np.nan_to_num(z < self.threshold, nan=True).all(axis=1)

        if mask.mean() < self.min_keep_ratio:
            return None

        X2 = X[mask]
        y2 = None if y is None else np.asarray(y)[mask]
        return X2, y2

    def transform(self, X):
        return np.asarray(X, dtype=float)


class _BoundDetector:
    def __init__(self, method, strength):
        self.method = method
        self.strength = float(strength)
        self.lower = None
        self.upper = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)

        if self.method == "ZS":
            center = np.nanmean(X, axis=0)
            spread = np.nanstd(X, axis=0)
            spread = np.where(spread == 0.0, 1e-12, spread)
            delta = self.strength * spread
            self.lower = center - delta
            self.upper = center + delta
            return

        if self.method == "IQR":
            q25 = np.nanpercentile(X, 25, axis=0)
            q75 = np.nanpercentile(X, 75, axis=0)
            iqr = q75 - q25
            iqr = np.where(iqr == 0.0, 1e-12, iqr)
            delta = self.strength * iqr
            self.lower = q25 - delta
            self.upper = q75 + delta
            return

        if self.method == "MAD":
            median = np.nanmedian(X, axis=0)
            mad = np.nanmedian(np.abs(X - median.reshape(1, -1)), axis=0)
            mad = np.where(mad == 0.0, 1e-12, mad)
            delta = self.strength * mad
            self.lower = median - delta
            self.upper = median + delta
            return

        raise ValueError(f"Unknown method: {self.method}")

    def detect(self, X):
        X = np.asarray(X, dtype=float)
        return np.logical_or(X < self.lower.reshape(1, -1), X > self.upper.reshape(1, -1))


class OutlierCleanerTF(BaseTF):
    method = "cleaning_outliers"

    def __init__(self, method="ZS", param=None, nstd=None, k=None, nmad=None):
        method_name, method_param = self._parse_method(method=method, param=param, nstd=nstd, k=k, nmad=nmad)
        self.detector = _BoundDetector(method_name, method_param)
        try:
            self.repairer = SimpleImputer(strategy="mean", keep_empty_features=True)
        except TypeError:
            self.repairer = SimpleImputer(strategy="mean")

    @staticmethod
    def _parse_method(method="ZS", param=None, nstd=None, k=None, nmad=None):
        method = str(method).upper()

        if "_" in method and param is None:
            base, raw = method.split("_", 1)
            try:
                return base, float(raw)
            except ValueError:
                pass

        if method == "ZS":
            if param is not None:
                return "ZS", float(param)
            return "ZS", float(nstd if nstd is not None else 3.0)

        if method == "IQR":
            if param is not None:
                return "IQR", float(param)
            return "IQR", float(k if k is not None else 1.5)

        if method == "MAD":
            if param is not None:
                return "MAD", float(param)
            return "MAD", float(nmad if nmad is not None else 2.5)

        raise ValueError(f"Invalid outlier method: {method}")

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.detector.fit(X)
        mask = self.detector.detect(X)
        X_clean = np.array(X, copy=True)
        X_clean[mask] = np.nan
        self.repairer.fit(X_clean)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        mask = self.detector.detect(X)
        X_trans = np.array(X, copy=True)
        X_trans[mask] = np.nan
        return self.repairer.transform(X_trans)

    def fit_transform(self, X, y=None):
        self.fit(X)
        return self.transform(X), y


OutlierCleaner = OutlierCleanerTF
