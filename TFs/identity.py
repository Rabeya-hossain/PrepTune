from __future__ import annotations

from .base import BaseTF


class IdentityTF(BaseTF):
    method = "identity"

    def fit_transform(self, X, y=None):
        return X, y

    def transform(self, X):
        return X
