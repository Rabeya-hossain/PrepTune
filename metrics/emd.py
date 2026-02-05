from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance


def max_feature_emd(X1, X2):
    X1 = np.asarray(X1)
    X2 = np.asarray(X2)
    return wasserstein_distance(X1.ravel(), X2.ravel())


def compute_emd_distance_matrix(datasets):
    n = len(datasets)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = max_feature_emd(datasets[i], datasets[j])
            D[i, j] = D[j, i] = d
    return D
