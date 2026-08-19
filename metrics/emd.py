from __future__ import annotations

import numpy as np



DEFAULT_EMD_SAMPLE_FRACTION = 0.20
DEFAULT_SLICED_WASSERSTEIN_PROJECTIONS = 100
DEFAULT_SLICED_WASSERSTEIN_SEED = 0


def _as_2d(X):
    X = np.asarray(X)
    if X.ndim == 1:
        return X.reshape(-1, 1)
    if X.ndim > 2:
        return X.reshape(X.shape[0], -1)
    return X


def _pot_sliced_wasserstein_distance(X1, X2):
    try:
        from ot.sliced import sliced_wasserstein_distance
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "POT is required for sliced Wasserstein EMD. Install it with: pip install POT"
        ) from exc
    
    return sliced_wasserstein_distance(
        X1,
        X2,
        n_projections=DEFAULT_SLICED_WASSERSTEIN_PROJECTIONS,
        seed=DEFAULT_SLICED_WASSERSTEIN_SEED,
    )


def _zero_pad_to_common_dim(X1, X2):
    target_dim = max(X1.shape[1], X2.shape[1])
    if X1.shape[1] < target_dim:
        X1 = np.pad(
            X1,
            ((0, 0), (0, target_dim - X1.shape[1])),
            mode="constant",
            constant_values=0.0,
        )
    if X2.shape[1] < target_dim:
        X2 = np.pad(
            X2,
            ((0, 0), (0, target_dim - X2.shape[1])),
            mode="constant",
            constant_values=0.0,
        )
    return X1, X2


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

    X1 = _stratified_sample(X1, None)
    X2 = _stratified_sample(X2, None)

    X1, X2 = _zero_pad_to_common_dim(X1, X2)
    return float(_pot_sliced_wasserstein_distance(X1, X2))


def compute_emd_distance_matrix(datasets):
    def _split_dataset(dataset):
        if isinstance(dataset, tuple) and len(dataset) == 2:
            return dataset
        return dataset, None

    n = len(datasets)
    D = np.zeros((n, n))
    for i in range(n):
        Xi, yi = _split_dataset(datasets[i])
        for j in range(i + 1, n):
            Xj, yj = _split_dataset(datasets[j])
            d = max_feature_emd(Xi, Xj, y1=yi, y2=yj)
            D[i, j] = D[j, i] = d
    return D
