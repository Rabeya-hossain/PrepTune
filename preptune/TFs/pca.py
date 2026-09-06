from __future__ import annotations

from sklearn.decomposition import PCA

from .base import BaseTF


class PCATF(BaseTF):
    method = "pca"

    def __init__(self, n_components, random_state=42):
        self.n_components = n_components
        self.random_state = random_state
        self.pca = PCA(n_components=n_components, random_state=random_state)

    def fit_transform(self, X, y=None):
        Z = self.pca.fit_transform(X)
        return self.pca.inverse_transform(Z), y

    def transform(self, X):
        Z = self.pca.transform(X)
        return self.pca.inverse_transform(Z)
