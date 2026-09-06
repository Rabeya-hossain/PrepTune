from __future__ import annotations

import numpy as np
from sklearn.kernel_approximation import Nystroem, RBFSampler

from .base import BaseTF


class NystroemTF(BaseTF):
    """Nystroem RBF kernel feature map.

    Projects the (already scaled) numeric features into an approximate RBF
    kernel space, so a *linear* model (logistic regression) effectively becomes
    a kernel classifier. This is a non-tree nonlinear feature expansion -- an
    alternative to RandomTreesEmbedding for making non-linearly-separable data
    linearly separable.

    Swept params: ``n_components`` (size of the kernel feature space) and
    ``gamma`` (RBF bandwidth; a single good value tends to create a sharp
    accuracy peak that fixed baselines miss).
    """

    method = "nystroem"

    def __init__(self, n_components=200, gamma="scale", random_state=42, concat_original=False):
        self.n_components = int(n_components)
        self.gamma = gamma
        self.random_state = int(random_state) if random_state is not None else None
        self.concat_original = bool(concat_original)
        self._fitted = None

    def _resolve_gamma(self, X):
        if isinstance(self.gamma, str):
            X = np.asarray(X, dtype=float)
            n_features = X.shape[1] if X.ndim == 2 else 1
            if self.gamma == "scale":
                var = X.var()
                return 1.0 / (n_features * var) if var > 0 else 1.0 / n_features
            if self.gamma == "auto":
                return 1.0 / n_features
            return float(self.gamma)
        return float(self.gamma)

    def fit_transform(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] < 2:
            return None
        gamma = self._resolve_gamma(X)
        # n_components cannot exceed the number of samples.
        n_comp = int(min(self.n_components, X.shape[0]))
        self._fitted = Nystroem(
            kernel="rbf",
            gamma=gamma,
            n_components=n_comp,
            random_state=self.random_state,
        )
        try:
            Xt = self._fitted.fit_transform(X)
        except Exception:
            return None
        if self.concat_original:
            Xt = np.concatenate([X, Xt], axis=1)
        return Xt, y

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        Xt = self._fitted.transform(X)
        if self.concat_original:
            Xt = np.concatenate([X, Xt], axis=1)
        return Xt


class RBFSamplerTF(BaseTF):
    """Random Fourier Features (RBFSampler) approximation of an RBF kernel.

    Cheaper, randomized cousin of :class:`NystroemTF`. Same idea: turn a linear
    model into a kernel classifier without any tree embedding.
    """

    method = "rbf_sampler"

    def __init__(self, n_components=200, gamma="scale", random_state=42):
        self.n_components = int(n_components)
        self.gamma = gamma
        self.random_state = int(random_state) if random_state is not None else None
        self._fitted = None

    def _resolve_gamma(self, X):
        if isinstance(self.gamma, str):
            X = np.asarray(X, dtype=float)
            n_features = X.shape[1] if X.ndim == 2 else 1
            if self.gamma == "scale":
                var = X.var()
                return 1.0 / (n_features * var) if var > 0 else 1.0 / n_features
            return 1.0 / n_features
        return float(self.gamma)

    def fit_transform(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] < 2:
            return None
        gamma = self._resolve_gamma(X)
        self._fitted = RBFSampler(
            gamma=gamma,
            n_components=int(self.n_components),
            random_state=self.random_state,
        )
        try:
            Xt = self._fitted.fit_transform(X)
        except Exception:
            return None
        return Xt, y

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return self._fitted.transform(X)
