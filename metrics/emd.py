from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from scipy.stats import wasserstein_distance


DEFAULT_EMD_SAMPLE_FRACTION = 0.10


def _as_2d(X):
    X = np.asarray(X)
    if X.ndim == 1:
        return X.reshape(-1, 1)
    if X.ndim > 2:
        return X.reshape(X.shape[0], -1)
    return X


def _pca_to_common_dim(X1, X2):
    n_feat_1 = X1.shape[1]
    n_feat_2 = X2.shape[1]
    lower_feat = min(n_feat_1, n_feat_2)
    target_dim = max(1, lower_feat - 1)
    max_allowed = min(
        X1.shape[0], X1.shape[1],
        X2.shape[0], X2.shape[1],
    )
    target_dim = max(1, min(target_dim, max_allowed))

    pca_1 = PCA(n_components=target_dim, random_state=0)
    pca_2 = PCA(n_components=target_dim, random_state=0)
    return pca_1.fit_transform(X1), pca_2.fit_transform(X2)


def _stratified_sample(X, y, sample_fraction=DEFAULT_EMD_SAMPLE_FRACTION):
    X = _as_2d(X).astype(float, copy=False)
    n_rows = X.shape[0]
    if n_rows <= 1:
        return X

    if y is None:
        target_n = int(np.ceil(float(sample_fraction) * n_rows))
        target_n = max(1, min(n_rows, target_n))
        if target_n >= n_rows:
            return X

        selected = np.linspace(0, n_rows - 1, target_n, dtype=int)
        return X[selected]

    y = np.asarray(y).reshape(-1)
    if len(y) != n_rows:
        raise ValueError("Label vector length does not match number of rows.")

    target_n = int(np.ceil(float(sample_fraction) * n_rows))
    target_n = max(1, min(n_rows, target_n))
    if target_n >= n_rows:
        return X

    unique_labels, counts = np.unique(y, return_counts=True)
    raw_allocations = target_n * counts / counts.sum()
    take_per_label = np.floor(raw_allocations).astype(int)
    take_per_label = np.minimum(take_per_label, counts)

    remaining = target_n - int(take_per_label.sum())
    if remaining > 0:
        fractional = raw_allocations - np.floor(raw_allocations)
        order = np.argsort(-fractional, kind="mergesort")
        for idx in order:
            if remaining == 0:
                break
            if take_per_label[idx] < counts[idx]:
                take_per_label[idx] += 1
                remaining -= 1

    if target_n > 0:
        missing = (counts > 0) & (take_per_label == 0)
        for idx in np.where(missing)[0]:
            donor_candidates = np.where(take_per_label > 1)[0]
            if donor_candidates.size == 0:
                break
            donor = int(donor_candidates[np.argmax(take_per_label[donor_candidates])])
            take_per_label[donor] -= 1
            take_per_label[idx] += 1

    selected = []
    for label, take in zip(unique_labels, take_per_label):
        if take <= 0:
            continue
        label_idx = np.flatnonzero(y == label)
        if take >= len(label_idx):
            selected.extend(label_idx.tolist())
            continue
        positions = np.linspace(0, len(label_idx) - 1, take, dtype=int)
        selected.extend(label_idx[positions].tolist())

    if not selected:
        selected = [int(n_rows // 2)]

    selected = np.asarray(sorted(set(selected)), dtype=int)
    return X[selected]


def max_feature_emd(X1, X2, y1=None, y2=None):
    X1 = _as_2d(X1)
    X2 = _as_2d(X2)
    if X1.size == 0 or X2.size == 0:
        return 0.0

    X1 = _stratified_sample(X1, y1)
    X2 = _stratified_sample(X2, y2)

    # Old behavior (flatten all values together):
    # return wasserstein_distance(X1.ravel(), X2.ravel())

    if X1.shape[1] != X2.shape[1]:
        X1, X2 = _pca_to_common_dim(X1, X2)

    dists = [
        wasserstein_distance(X1[:, i], X2[:, i])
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
