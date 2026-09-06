from __future__ import annotations

import numpy as np



DEFAULT_EMD_SAMPLE_FRACTION = 0.2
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


def _align_columns_by_name(X1, X2, feature_names1, feature_names2):
    names1 = [str(name) for name in feature_names1]
    names2 = [str(name) for name in feature_names2]
    if len(names1) != X1.shape[1] or len(names2) != X2.shape[1]:
        raise ValueError("Feature-name count must match the corresponding matrix width.")
    if len(set(names1)) != len(names1) or len(set(names2)) != len(names2):
        raise ValueError("Feature names must be unique for name-based EMD alignment.")

    # A canonical order makes the finite random-projection calculation symmetric:
    # aligning (A, B) and (B, A) produces the same coordinate system.
    common_names = sorted(set(names1).union(names2))
    positions = {name: i for i, name in enumerate(common_names)}
    aligned1 = np.zeros((X1.shape[0], len(common_names)), dtype=float)
    aligned2 = np.zeros((X2.shape[0], len(common_names)), dtype=float)
    for source_idx, name in enumerate(names1):
        aligned1[:, positions[name]] = X1[:, source_idx]
    for source_idx, name in enumerate(names2):
        aligned2[:, positions[name]] = X2[:, source_idx]
    return aligned1, aligned2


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


def max_feature_emd(X1, X2, y1=None, y2=None, feature_names1=None, feature_names2=None):
    X1 = _as_2d(X1)
    X2 = _as_2d(X2)
    if X1.size == 0 or X2.size == 0:
        return 0.0

    X1 = _stratified_sample(X1, None)
    X2 = _stratified_sample(X2, None)

    if feature_names1 is not None or feature_names2 is not None:
        if feature_names1 is None or feature_names2 is None:
            raise ValueError("Both feature-name lists are required for name-based alignment.")
        X1, X2 = _align_columns_by_name(X1, X2, feature_names1, feature_names2)
    else:
        X1, X2 = _zero_pad_to_common_dim(X1, X2)
    return float(_pot_sliced_wasserstein_distance(X1, X2))


def compute_emd_distance_matrix(datasets):
    def _split_dataset(dataset):
        if isinstance(dataset, tuple) and len(dataset) in {2, 3}:
            return dataset
        return dataset, None, None

    n = len(datasets)
    D = np.zeros((n, n))
    for i in range(n):
        split_i = _split_dataset(datasets[i])
        Xi, yi, names_i = split_i if len(split_i) == 3 else (*split_i, None)
        for j in range(i + 1, n):
            split_j = _split_dataset(datasets[j])
            Xj, yj, names_j = split_j if len(split_j) == 3 else (*split_j, None)
            d = max_feature_emd(Xi, Xj, y1=yi, y2=yj, feature_names1=names_i, feature_names2=names_j)
            D[i, j] = D[j, i] = d
    return D
