from __future__ import annotations

from sklearn.preprocessing import (
    MaxAbsScaler,
    MinMaxScaler,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)

from .base import BaseTF


class StandardScalerTF(BaseTF):
    method = "scaler"

    def __init__(self, method="ZS"):
        aliases = {
            "standard": "ZS",
            "zscore": "ZS",
            "zs": "ZS",
            "minmax": "MM",
            "mm": "MM",
            "maxabs": "MA",
            "ma": "MA",
            "robust": "RS",
            "rs": "RS",
            "power": "PT",
            "powertransformer": "PT",
            "power_transformer": "PT",
            "pt": "PT",
            "quantile": "QT",
            "quantiletransformer": "QT",
            "quantile_transformer": "QT",
            "qt": "QT",
            "uniformquantile": "QT",
            "uniform_quantile": "QT",
            "uqt": "QT",
            "normalquantile": "NQT",
            "normal_quantile": "NQT",
            "nqt": "NQT",
        }
        key = str(method).strip().lower()
        self.method = aliases.get(key, str(method).strip().upper())
        if self.method == "ZS":
            self.scaler = StandardScaler()
        elif self.method == "MM":
            self.scaler = MinMaxScaler(clip=True)
        elif self.method == "MA":
            self.scaler = MaxAbsScaler()
        elif self.method == "RS":
            self.scaler = RobustScaler()
        elif self.method == "PT":
            self.scaler = PowerTransformer()
        elif self.method == "QT":
            self.scaler = QuantileTransformer(random_state=42)
        elif self.method == "NQT":
            self.scaler = QuantileTransformer(output_distribution="normal", random_state=42)
        else:
            raise ValueError(f"Invalid normalization method: {self.method}")

    def fit_transform(self, X, y=None):
        return self.scaler.fit_transform(X), y

    def transform(self, X):
        X = self.scaler.transform(X)
        return X.clip(-1e10, 1e10)
