from __future__ import annotations

import numpy as np

from .base import BaseTF


class WoEBinningTF(BaseTF):
    """Weight-of-Evidence supervised binning (binary target).

    Name-preserving: each numeric column is mapped 1:1 to the WoE score of the
    quantile bin its value falls into. Column count and ordering are unchanged,
    so feature names are preserved exactly (column j in -> column j out).

    Fitted on the training split only (edges + per-bin WoE), then applied to
    val/test via the stored mapping, so there is no target leakage.

    Tunable parameters:
      - n_bins:    number of quantile bins per feature (sharper/coarser scoring).
      - smoothing: Laplace prior added to bin pos/neg counts (regularization).
      - strategy:  'quantile' (default) or 'uniform' bin edges.
      - clip:      optional symmetric cap on |WoE| to tame near-empty bins.
    """

    method = "woe"
    requires_y = True

    def __init__(self, n_bins=10, smoothing=0.5, strategy="quantile", clip=None,
                 keep_original=False):
        self.n_bins = max(2, int(n_bins))
        self.smoothing = float(smoothing)
        self.strategy = str(strategy).lower()
        self.clip = None if clip is None else float(clip)
        # When True, the WoE columns are appended AFTER the original columns, so
        # the original features keep their position/name and new WoE-scored
        # features are added alongside (common features unchanged).
        self.keep_original = bool(keep_original)
        self._edges = None      # list of edge arrays, one per column
        self._woe = None        # list of woe arrays (len == n_bins per column)

    def _bin_edges(self, col):
        finite = col[np.isfinite(col)]
        if finite.size == 0:
            return np.array([0.0])
        if self.strategy == "uniform":
            lo, hi = float(np.min(finite)), float(np.max(finite))
            if hi <= lo:
                return np.array([lo])
            edges = np.linspace(lo, hi, self.n_bins + 1)[1:-1]
        else:  # quantile
            qs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
            edges = np.unique(np.quantile(finite, qs))
        return edges

    def _assign(self, col, edges):
        # np.digitize -> bin index in [0, len(edges)]
        col = np.where(np.isfinite(col), col, np.nan)
        idx = np.digitize(np.nan_to_num(col, nan=np.inf), edges, right=False)
        return idx.astype(int)

    def fit_transform(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if y is None:
            return X, y
        y = np.asarray(y).ravel()
        classes = np.unique(y)
        if classes.size != 2:
            # WoE is binary-only; act as identity for non-binary targets.
            self._edges = None
            return X, y
        pos = (y == classes[1])
        neg = ~pos
        tot_pos = float(pos.sum())
        tot_neg = float(neg.sum())

        n, d = X.shape
        self._edges = []
        self._woe = []
        out = np.empty_like(X, dtype=float)
        for j in range(d):
            col = X[:, j]
            edges = self._bin_edges(col)
            nb = edges.size + 1
            idx = self._assign(col, edges)
            woe = np.zeros(nb, dtype=float)
            for b in range(nb):
                mask = idx == b
                p = (pos & mask).sum()
                q = (neg & mask).sum()
                dist_pos = (p + self.smoothing) / (tot_pos + self.smoothing * nb)
                dist_neg = (q + self.smoothing) / (tot_neg + self.smoothing * nb)
                woe[b] = np.log(dist_pos / dist_neg)
            if self.clip is not None:
                woe = np.clip(woe, -self.clip, self.clip)
            self._edges.append(edges)
            self._woe.append(woe)
            out[:, j] = woe[idx]
        if self.keep_original:
            out = np.hstack([X, out])
        return out, y

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if self._edges is None:
            return X
        out = np.empty_like(X, dtype=float)
        for j in range(X.shape[1]):
            idx = self._assign(X[:, j], self._edges[j])
            idx = np.clip(idx, 0, self._woe[j].size - 1)
            out[:, j] = self._woe[j][idx]
        if self.keep_original:
            out = np.hstack([X, out])
        return out
