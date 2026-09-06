from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomTreesEmbedding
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


class RandomTreesEmbeddingTF(BaseTF):
    method = "randomtreesembedding"

    def __init__(
        self,
        n_estimators=100,
        max_depth=5,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        sparse_output=False,
        concat_original=False,
    ):
        self.n_estimators = int(n_estimators)
        self.max_depth = None if max_depth is None else int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.random_state = int(random_state) if random_state is not None else None
        self.sparse_output = bool(sparse_output)
        # When True, the dense embedding is appended AFTER the original columns,
        # so the original features keep their position/name and the nonlinear
        # tree-embedding features are added alongside (common features unchanged).
        self.concat_original = bool(concat_original)

        kwargs = dict(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
        )
        # concat path needs dense embedding to hstack with the original matrix.
        sparse = False if self.concat_original else self.sparse_output
        try:
            self.embedder = RandomTreesEmbedding(sparse_output=sparse, **kwargs)
        except TypeError:
            self.embedder = RandomTreesEmbedding(sparse=sparse, **kwargs)

    def fit_transform(self, X, y=None):
        emb = self.embedder.fit_transform(X)
        if self.concat_original:
            emb = np.hstack([np.asarray(X, dtype=float), emb])
        return emb, y

    def transform(self, X):
        emb = self.embedder.transform(X)
        if self.concat_original:
            emb = np.hstack([np.asarray(X, dtype=float), emb])
        return emb
