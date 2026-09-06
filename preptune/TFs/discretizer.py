from __future__ import annotations

import numpy as np
from sklearn.preprocessing import KBinsDiscretizer

from .base import BaseTF


class DiscretizerTF(BaseTF):
    """Discretize numeric features into ordinal bins."""

    method = "discretizer"

    def __init__(self, n_bins=5, columns=None, strategy="uniform", max_bins=20,
                 encode="ordinal"):
        self.columns = self._parse_columns(columns)
        self._active_columns = None
        self.kbins = None

        encode = str(encode).lower()
        if encode not in {"ordinal", "onehot"}:
            raise ValueError(f"Invalid discretizer encode: {encode}. Use 'ordinal' or 'onehot'.")
        self.encode = encode

        if n_bins is None or str(n_bins).lower() == "none":
            self.n_bins = None
            self.strategy = str(strategy).lower()
            return

        n_bins = int(n_bins)
        if n_bins < 2:
            raise ValueError(f"DiscretizerTF requires n_bins >= 2, got {n_bins}")

        strategy = str(strategy).lower()
        if strategy not in {"uniform", "quantile", "kmeans"}:
            raise ValueError(
                f"Invalid discretizer strategy: {strategy}. "
                "Use 'uniform', 'quantile', or 'kmeans'."
            )

        self.n_bins = min(n_bins, int(max_bins)) if max_bins is not None else n_bins
        self.strategy = strategy
        self.kbins = KBinsDiscretizer(
            n_bins=self.n_bins,
            encode="onehot-dense" if self.encode == "onehot" else "ordinal",
            strategy=self.strategy,
        )

    @staticmethod
    def _parse_columns(columns):
        if columns is None:
            return None
        if isinstance(columns, str):
            columns = columns.split(",")
        return [int(c) for c in columns if str(c).strip() != ""]

    def _resolve_columns(self, X):
        n_features = X.shape[1]
        if self.columns is None:
            return list(range(n_features))
        cols = [int(c) for c in self.columns if 0 <= int(c) < n_features]
        return list(dict.fromkeys(cols))

    def fit_transform(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if self.n_bins is None:
            self._active_columns = []
            return X, y

        cols = self._resolve_columns(X)
        self._active_columns = cols

        if not cols:
            return X, y

        if self.encode == "onehot":
            # Binned columns expand, so untouched columns keep their original
            # order up front and the onehot bin indicators are appended after.
            binned = self.kbins.fit_transform(X[:, cols])
            other = [j for j in range(X.shape[1]) if j not in cols]
            return np.hstack([X[:, other], binned]), y

        X_out = np.array(X, copy=True)
        X_out[:, cols] = self.kbins.fit_transform(X[:, cols])
        return X_out, y

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if self.n_bins is None:
            return X

        cols = self._active_columns
        if not cols:
            return X

        if self.encode == "onehot":
            binned = self.kbins.transform(X[:, cols])
            other = [j for j in range(X.shape[1]) if j not in cols]
            return np.hstack([X[:, other], binned])

        X_out = np.array(X, copy=True)
        X_out[:, cols] = self.kbins.transform(X[:, cols])
        return X_out


class KBinsTF(DiscretizerTF):
    method = "kbins"

    def __init__(self, n_bins=5, columns=None, strategy="quantile", max_bins=20,
                 encode="ordinal"):
        super().__init__(n_bins=n_bins, columns=columns, strategy=strategy,
                         max_bins=max_bins, encode=encode)


class QuantileTF(KBinsTF):
    method = "quantile"

    def __init__(self, n_quantiles, random_state=42, columns=None, max_bins=20):
        del random_state
        super().__init__(
            n_bins=n_quantiles,
            columns=columns,
            strategy="quantile",
            max_bins=max_bins,
        )
