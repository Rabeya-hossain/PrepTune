from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from scipy.stats import wasserstein_distance


def _as_2d(X):
    X = np.asarray(X)
    if X.ndim == 1:
        return X.reshape(-1, 1)
    if X.ndim > 2:
        return X.reshape(X.shape[0], -1)
    return X


def _weighted_pca_transform(X, w, n_components):
    w = np.asarray(w, dtype=float)
    w_sum = w.sum()
    if w_sum <= 0.0:
        w = np.ones(len(w), dtype=float) / max(len(w), 1)
    else:
        w = w / w_sum
    mu = np.average(X, axis=0, weights=w)
    X_c = X - mu
    X_s = X_c * np.sqrt(w)[:, np.newaxis]
    pca = PCA(n_components=n_components, random_state=0)
    pca.fit(X_s)
    return X_c @ pca.components_.T


def _pca_to_common_dim(X1, X2, w1=None, w2=None):
    n_feat_1 = X1.shape[1]
    n_feat_2 = X2.shape[1]
    lower_feat = min(n_feat_1, n_feat_2)
    target_dim = max(1, lower_feat - 1)
    max_allowed = min(
        X1.shape[0], X1.shape[1],
        X2.shape[0], X2.shape[1],
    )
    target_dim = max(1, min(target_dim, max_allowed))

    if w1 is not None and w2 is not None:
        return (_weighted_pca_transform(X1, w1, target_dim),
                _weighted_pca_transform(X2, w2, target_dim))
    pca_1 = PCA(n_components=target_dim, random_state=0)
    pca_2 = PCA(n_components=target_dim, random_state=0)
    return pca_1.fit_transform(X1), pca_2.fit_transform(X2)


def max_feature_emd(X1, X2, w1=None, w2=None):
    X1 = _as_2d(X1)
    X2 = _as_2d(X2)
    if X1.size == 0 or X2.size == 0:
        return 0.0

    # Old behavior (flatten all values together):
    # return wasserstein_distance(X1.ravel(), X2.ravel())

    if X1.shape[1] != X2.shape[1]:
        X1, X2 = _pca_to_common_dim(X1, X2, w1=w1, w2=w2)

    dists = [
        wasserstein_distance(X1[:, i], X2[:, i], u_weights=w1, v_weights=w2)
        for i in range(X1.shape[1])
    ]
    return float(np.mean(dists)) if dists else 0.0


def compute_emd_distance_matrix(datasets):
    n = len(datasets)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = max_feature_emd(datasets[i], datasets[j])
            D[i, j] = D[j, i] = d
    return D
