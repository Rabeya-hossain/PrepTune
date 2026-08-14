from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from typing import Any, Dict, List


def _expand_range(spec: Dict[str, Any]) -> List[Any]:
    start = spec["start"]
    stop = spec["stop"]
    step = spec["step"]
    inclusive = bool(spec.get("inclusive", True))

    if step == 0:
        raise ValueError("Range step cannot be 0.")

    values: List[Any] = []
    current = start
    eps = 1e-12

    if step > 0:
        limit = stop + (eps if inclusive else -eps)
        while current <= limit:
            values.append(current)
            current = current + step
    else:
        limit = stop - (eps if inclusive else +eps)
        while current >= limit:
            values.append(current)
            current = current + step

    if all(isinstance(v, int) for v in (start, stop, step)):
        return [int(v) for v in values]
    return [float(v) if isinstance(v, (int, float)) else v for v in values]


def _expand_values(space: Any) -> List[Any]:
    if isinstance(space, list):
        return list(space)

    if not isinstance(space, dict):
        return [space]

    if "values" in space:
        values = list(space["values"])
        if not values:
            raise ValueError("Space with 'values' must not be empty.")
        return values

    if all(k in space for k in ("start", "stop", "step")):
        values = _expand_range(space)
        if not values:
            raise ValueError("Range space expanded to zero values.")
        return values

    keys = list(space.keys())
    value_lists = [_expand_values(space[k]) for k in keys]
    combos = []
    for combo in product(*value_lists):
        combos.append({k: v for k, v in zip(keys, combo)})
    return combos


def build_search_space_from_pipeline_config(pipeline_config: List[Dict[str, Any]]) -> List[List]:
    if not pipeline_config:
        raise ValueError("pipeline must be a non-empty list.")

    op_names: List[str] = []
    op_value_lists: List[List[Any]] = []

    for op in pipeline_config:
        if not isinstance(op, dict):
            raise ValueError("Each pipeline item must be an object with keys: name, space.")
        if "name" not in op or "space" not in op:
            raise ValueError("Each pipeline item must include 'name' and 'space'.")
        name = str(op["name"]).strip()
        if not name:
            raise ValueError("Operator name cannot be empty.")
        values = _expand_values(op["space"])
        if not values:
            raise ValueError(f"Operator '{name}' has an empty space.")
        op_names.append(name)
        op_value_lists.append(values)

    search_space: List[List] = []
    for point in product(*op_value_lists):
        search_space.append([(op_names[i], point[i]) for i in range(len(op_names))])
    return search_space


def normalize_model_names(model_config: Any, *, config_path: str | Path = "<config>") -> List[str]:
    """Return the configured model(s), accepting either a string or a JSON list."""
    raw_models = model_config if isinstance(model_config, (list, tuple)) else [model_config]
    models = [str(model).strip() for model in raw_models]
    if not models or any(not model for model in models):
        raise ValueError(f"'model' must be a non-empty string or list of strings in: {config_path}")
    # Avoid accidentally running the same model twice while preserving user order.
    return list(dict.fromkeys(models))


def expand_dataset_configs_by_model(configs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Expand each dataset config into one independent config per model."""
    expanded: List[Dict[str, Any]] = []
    for config in configs:
        for model in normalize_model_names(
            config.get("models", config.get("model", "logreg")),
            config_path=config.get("config_path", "<config>"),
        ):
            model_config = dict(config)
            model_config["model"] = model
            model_config.pop("models", None)
            expanded.append(model_config)
    return expanded


def load_dataset_config_from_json(
    config_path: str | Path,
    *,
    default_test_size: float = 0.2,
    default_val_size: float = 0.2,
    default_cat_imputation: str = "mode",
    default_cat_encoding: str = "onehot",
    default_model: str = "logreg",
    default_metric: str = "accuracy",
) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset config file not found: {path}")

    config = json.loads(path.read_text())
    if not isinstance(config, dict):
        raise ValueError(f"Dataset config must be a JSON object: {path}")

    dataset = config.get("dataset", config.get("data_path"))
    if not dataset:
        raise ValueError(f"Dataset config missing 'dataset' (or 'data_path'): {path}")

    split = config.get("split", {})
    if split is None:
        split = {}
    if not isinstance(split, dict):
        raise ValueError(f"'split' must be an object in: {path}")

    pipeline_config = config.get("pipeline")
    if pipeline_config is None:
        hpo = config.get("hpo", {})
        if isinstance(hpo, dict):
            pipeline_config = hpo.get("pipeline")
    if pipeline_config is None:
        raise ValueError(f"Dataset config missing 'pipeline' (or 'hpo.pipeline'): {path}")
    if not isinstance(pipeline_config, list):
        raise ValueError(f"'pipeline' must be a list in: {path}")

    metric = config.get("metric", default_metric)
    if isinstance(metric, list):
        if not metric:
            raise ValueError(f"'metric' list must not be empty in: {path}")
        metric_value = [str(m) for m in metric]
    else:
        metric_value = str(metric)

    models = normalize_model_names(config.get("model", default_model), config_path=path)

    return {
        "dataset": str(dataset),
        "search_space": build_search_space_from_pipeline_config(pipeline_config),
        "test_size": float(split.get("test_size", default_test_size)),
        "val_size": float(split.get("val_size", default_val_size)),
        "cat_imputation": str(split.get("cat_imputation", default_cat_imputation)),
        "cat_encoding": str(split.get("cat_encoding", default_cat_encoding)),
        # Keep ``model`` scalar for legacy callers; runners use ``models`` to
        # expand list-valued configurations into independent experiments.
        "model": models[0],
        "models": models,
        "metric": metric_value,
        "config_path": str(path),
        "name": str(config.get("name", Path(dataset).stem)),
        "materialization_budget": (
            int(config["materialization_budget"])
            if "materialization_budget" in config else None
        ),
        "retraining_budget": (
            int(config["retraining_budget"])
            if "retraining_budget" in config else None
        ),
        "emd_threshold": (
            float(config["emd_threshold"])
            if "emd_threshold" in config else None
        ),
    }
