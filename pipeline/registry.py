from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple

from HPO_feb.TFs import (
    FeatureSelectionTF,
    IdentityTF,
    ImputationTF,
    KBinsTF,
    PCATF,
    QuantileTF,
    SMOTETF,
    StandardScalerTF,
    ZScoreOutlierTF,
)
from .pipeline import Pipeline

TF_REGISTRY = {
    "identity": IdentityTF,
    "imputation": ImputationTF,
    "scaler": StandardScalerTF,
    "kbins": KBinsTF,
    "quantile": QuantileTF,
    "feature_selection": FeatureSelectionTF,
    "zscore": ZScoreOutlierTF,
    "pca": PCATF,
    "smote": SMOTETF,
}


def _build_tf(name: str, param=None, extra: Dict[str, Any] | None = None):
    extra = extra or {}
    cls = TF_REGISTRY[name]

    if name == "scaler" or name == "identity":
        return cls()
    if name == "imputation":
        return cls(param)
    if name == "kbins":
        return cls(param, columns=extra.get("columns"))
    if name == "quantile":
        return cls(param, random_state=extra.get("random_state", 42))
    if name == "feature_selection":
        return cls(param)
    if name == "zscore":
        return cls(param, min_keep_ratio=extra.get("min_keep_ratio", 0.3))
    if name == "pca":
        return cls(param, random_state=extra.get("random_state", 42))
    if name == "smote":
        return cls(
            k_neighbors=param,
            random_state=extra.get("random_state", 42),
        )

    return cls(param)


def build_pipeline(
    spec: Iterable,
    *,
    random_state: int = 42,
    min_keep_ratio: float = 0.3,
    columns=None,
) -> Pipeline:
    tfs: List = []
    for item in spec:
        if isinstance(item, tuple) and len(item) == 2:
            name, param = item
            extra = {
                "random_state": random_state,
                "min_keep_ratio": min_keep_ratio,
                "columns": columns,
            }
            tfs.append(_build_tf(name, param, extra))
        elif isinstance(item, dict):
            name = item["name"]
            param = item.get("param")
            extra = {
                "random_state": item.get("random_state", random_state),
                "min_keep_ratio": item.get("min_keep_ratio", min_keep_ratio),
                "columns": item.get("columns", columns),
            }
            tfs.append(_build_tf(name, param, extra))
        else:
            raise ValueError(f"Invalid spec item: {item}")
    return Pipeline(tfs)
