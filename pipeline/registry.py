from __future__ import annotations

from typing import Any, Dict, Iterable, List

from HPO_feb.TFs import (
    DiscretizerTF,
    FeatureSelectionTF,
    IdentityTF,
    ImputationTF,
    KBinsTF,
    OutlierCleanerTF,
    PCATF,
    PolynomialFeaturesTF,
    RandomTreesEmbeddingTF,
    QuantileTF,
    SMOTETF,
    StandardScalerTF,
    VarianceThresholdTF,
    ZScoreOutlierTF,
)
from .pipeline import Pipeline

TF_REGISTRY = {
    "identity": IdentityTF,
    "imputation": ImputationTF,
    "scaler": StandardScalerTF,
    "kbins": KBinsTF,
    "discretizer": DiscretizerTF,
    "quantile": QuantileTF,
    "feature_selection": FeatureSelectionTF,
    "zscore": ZScoreOutlierTF,
    "cleaning_outliers": OutlierCleanerTF,
    "outlier_cleaner": OutlierCleanerTF,
    "pca": PCATF,
    "smote": SMOTETF,
    "polynomialfeatures": PolynomialFeaturesTF,
    "polynomial_features": PolynomialFeaturesTF,
    "randomtreesembedding": RandomTreesEmbeddingTF,
    "random_trees_embedding": RandomTreesEmbeddingTF,
    "randomtrees": RandomTreesEmbeddingTF,
    "variancethreshold": VarianceThresholdTF,
    "variance_threshold": VarianceThresholdTF,
}


def _normalize_name(name: str) -> str:
    normalized = str(name).strip().replace("-", "_").replace(" ", "_").lower()
    if normalized in {"variancethreshold"}:
        return "variancethreshold"
    if normalized in {"polynomialfeatures"}:
        return "polynomialfeatures"
    if normalized in {"randomtreesembedding", "randomtrees"}:
        return "randomtreesembedding"
    return normalized


def _build_tf(name: str, param=None, extra: Dict[str, Any] | None = None):
    extra = extra or {}
    name = _normalize_name(name)
    if name not in TF_REGISTRY:
        raise ValueError(f"Unknown transformer name: {name}")
    cls = TF_REGISTRY[name]

    if name == "scaler":
        return cls(param)
    if name == "identity":
        return cls()
    if name == "imputation":
        return cls(param)
    if name == "kbins":
        if isinstance(param, dict):
            return cls(
                param.get("n_bins"),
                columns=param.get("columns", extra.get("columns")),
                strategy=param.get("strategy", "quantile"),
            )
        return cls(param, columns=extra.get("columns"))
    if name == "discretizer":
        if isinstance(param, dict):
            return cls(
                param.get("n_bins"),
                columns=param.get("columns", extra.get("columns")),
                strategy=param.get("strategy", "uniform"),
            )
        return cls(param, columns=extra.get("columns"))
    if name == "quantile":
        return cls(param, random_state=extra.get("random_state", 42))
    if name == "feature_selection":
        return cls(param)
    if name == "zscore":
        return cls(param, min_keep_ratio=extra.get("min_keep_ratio", 0.3))
    if name in {"cleaning_outliers", "outlier_cleaner"}:
        if isinstance(param, dict):
            return cls(
                method=param.get("method", "ZS"),
                param=param.get("param"),
                nstd=param.get("nstd"),
                k=param.get("k"),
                nmad=param.get("nmad"),
            )
        if isinstance(param, (tuple, list)) and len(param) == 2:
            return cls(method=param[0], param=param[1])
        return cls(method="ZS", param=param)
    if name == "pca":
        return cls(param, random_state=extra.get("random_state", 42))
    if name == "smote":
        k_neighbors = param
        sampling_ratio = "auto"
        if isinstance(param, dict):
            k_neighbors = param.get("k_neighbors", param.get("k", 5))
            sampling_ratio = param.get(
                "sampling_ratio",
                param.get(
                    "sampling_strategy",
                    param.get("ratio", "auto"),
                ),
            )
        elif isinstance(param, (tuple, list)):
            if len(param) >= 1:
                k_neighbors = param[0]
            if len(param) >= 2:
                sampling_ratio = param[1]
        return cls(
            k_neighbors=k_neighbors,
            sampling_ratio=sampling_ratio,
            random_state=extra.get("random_state", 42),
        )
    if name in {"polynomialfeatures", "polynomial_features"}:
        if isinstance(param, dict):
            return cls(
                degree=param.get("degree", 2),
                include_bias=param.get("include_bias", False),
            )
        return cls(degree=param)
    if name in {"randomtreesembedding", "random_trees_embedding", "randomtrees"}:
        if isinstance(param, dict):
            return cls(
                n_estimators=param.get("n_estimators", param.get("n", 100)),
                max_depth=param.get("max_depth", 5),
                min_samples_split=param.get("min_samples_split", 2),
                min_samples_leaf=param.get("min_samples_leaf", 1),
                random_state=param.get("random_state", extra.get("random_state", 42)),
                sparse_output=param.get("sparse_output", False),
            )
        if param is None:
            return cls(random_state=extra.get("random_state", 42))
        return cls(n_estimators=param, random_state=extra.get("random_state", 42))
    if name in {"variancethreshold", "variance_threshold"}:
        if isinstance(param, dict):
            return cls(threshold=param.get("threshold", 0.0))
        return cls(threshold=param if param is not None else 0.0)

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
        if hasattr(item, "fit_transform") and hasattr(item, "transform"):
            tfs.append(item)
            continue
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
