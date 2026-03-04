from __future__ import annotations

from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import PolynomialFeatures

from .base import BaseTF


class PolynomialFeaturesTF(BaseTF):
    method = "polynomialfeatures"

    def __init__(self, degree=2, include_bias=False):
        self.degree = int(degree)
        self.include_bias = bool(include_bias)
        self.poly = PolynomialFeatures(degree=self.degree, include_bias=self.include_bias)

    def fit_transform(self, X, y=None):
        return self.poly.fit_transform(X), y

    def transform(self, X):
        return self.poly.transform(X)


class VarianceThresholdTF(BaseTF):
    method = "variancethreshold"

    def __init__(self, threshold=0.0):
        self.threshold = float(threshold)
        self.selector = VarianceThreshold(threshold=self.threshold)

    def fit_transform(self, X, y=None):
        try:
            return self.selector.fit_transform(X), y
        except ValueError:
            # Invalid setting for this dataset (for example, no feature passes threshold).
            return None

    def transform(self, X):
        return self.selector.transform(X)
