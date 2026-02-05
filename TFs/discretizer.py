from __future__ import annotations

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
            encode="ordinal",
            strategy=strategy,
        )

    def fit_transform(self, X, y=None):
        cols = self.columns
        if cols is None:
            cols = list(range(X.shape[1]))
            # cols = [1, 13]
        X2 = X.copy()
        X2[:, cols] = self.kb.fit_transform(X2[:, cols])
        self.columns = cols
        return X2, y

    def transform(self, X):
        X2 = X.copy()
        X2[:, self.columns] = self.kb.transform(X2[:, self.columns])
        return X2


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
