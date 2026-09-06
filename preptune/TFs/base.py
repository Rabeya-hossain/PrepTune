from __future__ import annotations


class BaseTF:
    method: str | None = None
    input_type: str = "numerical"

    def fit_transform(self, X, y=None):
        raise NotImplementedError

    def transform(self, X):
        raise NotImplementedError
