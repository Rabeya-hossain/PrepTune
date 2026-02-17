from __future__ import annotations

import numpy as np
from sklearn.preprocessing import KBinsDiscretizer, QuantileTransformer

from .base import BaseTF


class KBinsTF(BaseTF):
    method = "kbins"

    def __init__(self, n_bins, columns=None, strategy="quantile"):
        if isinstance(n_bins, str) and "_" in n_bins:
            s, v = n_bins.split("_", 1)
            strategy = s
            n_bins = int(float(v))
        elif isinstance(n_bins, (tuple, list)) and len(n_bins) == 2:
            n_bins, strategy = n_bins
        self.n_bins = n_bins
        self.strategy = strategy
        self.columns = columns
        self.kb = KBinsDiscretizer(
            n_bins=n_bins,
            encode="onehot-dense",
            strategy=strategy,
        )

    def fit_transform(self, X, y=None):
        cols = self.columns
        if cols is None:
            cols = list(range(X.shape[1]))
            # cols = [1, 13]
        X2 = X.copy()
        X_binned = self.kb.fit_transform(X2[:, cols])
        if X_binned.shape[1] != len(cols):
            X2 = self._replace_cols_with_binned(X2, cols, X_binned)
        else:
            X2[:, cols] = X_binned
        self.columns = cols
        return X2, y

    def transform(self, X):
        X2 = X.copy()
        X_binned = self.kb.transform(X2[:, self.columns])
        if X_binned.shape[1] != len(self.columns):
            X2 = self._replace_cols_with_binned(X2, self.columns, X_binned)
        else:
            X2[:, self.columns] = X_binned
        return X2

    def _replace_cols_with_binned(self, X, cols, X_binned):
        col_pos = {c: i for i, c in enumerate(cols)}
        offsets = np.cumsum([0] + list(self.kb.n_bins_))
        blocks = []
        for c in range(X.shape[1]):
            pos = col_pos.get(c)
            if pos is None:
                blocks.append(X[:, c : c + 1])
            else:
                start = offsets[pos]
                end = offsets[pos + 1]
                blocks.append(X_binned[:, start:end])
        return np.concatenate(blocks, axis=1)


class QuantileTF(BaseTF):
    method = "quantile"

    def __init__(self, n_quantiles, random_state=42):
        self.n_quantiles = n_quantiles
        self.random_state = random_state
        self.qt = QuantileTransformer(
            n_quantiles=n_quantiles,
            output_distribution="uniform",
            random_state=random_state,
        )

    def fit_transform(self, X, y=None):
        return self.qt.fit_transform(X), y

    def transform(self, X):
        return self.qt.transform(X)


class DiscretizerTF(KBinsTF):
    method = "discretizer"
