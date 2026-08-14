"""GPT-driven sequential pipeline search.

Only training data and validation feedback are sent to the API.  The evaluator
remains the sole authority for fitting pipelines and computing scores.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from typing import Any, Iterable

import numpy as np


SYSTEM_PROMPT = """You are the search policy in a machine-learning pipeline parameter
optimization experiment. Select exactly one previously unevaluated candidate ID
that is likely to maximize the requested validation metric.

Use the supplied  dataset information, its metadata, the legal
candidate pipelines, and prior validation results. D not try to recognize the dataset.
Never invent a candidate, repeat an evaluated candidate, estimate a test score,
or ask for test data. Return only the required structured response."""


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _class_counts(y: np.ndarray) -> dict[str, int]:
    return {
        str(_json_safe(label)): int(count)
        for label, count in Counter(np.asarray(y).tolist()).items()
    }


def build_training_payload(evaluator, *, sample_rows: int, random_state: int) -> dict:
    """Build metadata and a reproducible, approximately stratified train sample."""
    X = np.asarray(evaluator.Xtr_raw)
    y = np.asarray(evaluator.ytr_raw)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("Evaluator training features and labels are not aligned.")

    n_take = min(max(int(sample_rows), 0), len(y))
    rng = np.random.default_rng(int(random_state))
    selected: list[int] = []
    labels, inverse = np.unique(y, return_inverse=True)
    if n_take > 0:
        for label_idx in range(len(labels)):
            group = np.flatnonzero(inverse == label_idx)
            take = max(1, int(round(n_take * len(group) / len(y))))
            selected.extend(rng.choice(group, size=min(take, len(group)), replace=False).tolist())

    if n_take == 0:
        selected = []
    elif len(selected) > n_take:
        selected = rng.choice(np.asarray(selected), size=n_take, replace=False).tolist()
    elif len(selected) < n_take:
        remaining = np.setdiff1d(np.arange(len(y)), np.asarray(selected), assume_unique=False)
        extra = rng.choice(remaining, size=min(n_take - len(selected), len(remaining)), replace=False)
        selected.extend(extra.tolist())
    rng.shuffle(selected)

    numeric = np.asarray(evaluator.Xtr_num_raw)
    categorical = np.asarray(evaluator.Xtr_cat_raw)
    finite_numeric = np.asarray(numeric, dtype=float) if numeric.size else numeric
    metadata = {
        "split": "training_only",
        "n_rows": int(len(y)),
        "n_features": int(X.shape[1]),
        "n_numeric_features": int(numeric.shape[1]),
        "n_encoded_categorical_features": int(categorical.shape[1]),
        "n_classes": int(len(labels)),
        "class_counts": _class_counts(y),
        "sample_rows": int(len(selected)),
    }
    if numeric.size:
        metadata.update({
            "numeric_missing_fraction": float(np.mean(~np.isfinite(finite_numeric))),
            "numeric_mean": _json_safe(np.nanmean(finite_numeric, axis=0)),
            "numeric_std": _json_safe(np.nanstd(finite_numeric, axis=0)),
            "numeric_min": _json_safe(np.nanmin(finite_numeric, axis=0)),
            "numeric_max": _json_safe(np.nanmax(finite_numeric, axis=0)),
        })

    # Columnar form is substantially smaller than repeating "features" and
    # "target" for every row.
    payload = {
        "metadata": metadata,
        "feature_columns": [f"x_{idx}" for idx in range(X.shape[1])],
    }
    if selected:
        payload["X"] = _json_safe(X[np.asarray(selected, dtype=int)])
        payload["y"] = _json_safe(y[np.asarray(selected, dtype=int)])
    return payload


def _candidate_payload(points: list) -> list[dict]:
    return [
        [idx, [[str(operator), _json_safe(parameter)] for operator, parameter in point]]
        for idx, point in enumerate(points)
    ]


def _fit_training_payload(
    evaluator,
    *,
    requested_rows: int,
    random_state: int,
    fixed_payload: dict,
    max_input_chars: int,
) -> tuple[dict, int]:
    """Choose the largest deterministic row sample that fits the prompt limit."""
    limit = int(max_input_chars)
    if int(requested_rows) <= 0:
        payload = build_training_payload(
            evaluator, sample_rows=0, random_state=random_state
        )
        probe = {**fixed_payload, "training_data": payload}
        size = len(json.dumps(probe, separators=(",", ":"), allow_nan=False))
        if limit > 0 and size > limit:
            raise ValueError(
                "Dataset metadata and pipeline candidates exceed "
                f"max_input_chars={limit}. Increase the limit or reduce the search space."
            )
        return payload, 0

    if limit <= 0:
        payload = build_training_payload(
            evaluator, sample_rows=requested_rows, random_state=random_state
        )
        return payload, int(payload["metadata"]["sample_rows"])

    low, high = 1, min(int(requested_rows), len(evaluator.ytr_raw))
    best = None
    best_rows = 0
    while low <= high:
        middle = (low + high) // 2
        candidate = build_training_payload(
            evaluator, sample_rows=middle, random_state=random_state
        )
        probe = {**fixed_payload, "training_data": candidate}
        size = len(json.dumps(probe, separators=(",", ":"), allow_nan=False))
        if size <= limit:
            best, best_rows = candidate, int(candidate["metadata"]["sample_rows"])
            low = middle + 1
        else:
            high = middle - 1

    if best is None:
        raise ValueError(
            "Dataset metadata and pipeline candidates alone exceed "
            f"max_input_chars={limit}. Increase the limit or reduce the search space."
        )
    return best, best_rows


def _response_usage(response) -> dict:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return _json_safe(usage.model_dump())
    return _json_safe(getattr(usage, "__dict__", {}))


def gpt_sequential_search(
    search_space: Iterable,
    evaluator,
    *,
    budget: int,
    model: str = "gpt-5.6-terra",
    reasoning_effort: str = "medium",
    sample_rows: int = 1000,
    sample_once: bool = False,
    max_input_chars: int = 2_000_000,
    print_api: bool = False,
    random_state: int = 42,
    client=None,
):
    """Select and evaluate one legal pipeline per GPT call."""
    points = list(search_space)
    n_evaluations = min(max(int(budget), 0), len(points))
    if n_evaluations == 0:
        return None, 0.0, []

    if client is None:
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Export it before running the GPT baseline."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The OpenAI Python SDK is required. Install it with: pip install openai"
            ) from exc
        client = OpenAI()

    candidates = _candidate_payload(points)
    base_payload = {
        "objective": {
            "metric": str(evaluator.metric),
            "direction": "maximize",
            "total_evaluation_budget": n_evaluations,
        },
        "downstream_model": {
            "name": str(evaluator.model_spec["name"]),
        },
        "candidate_format": "[candidate_id, [[operator, parameter], ...]]",
        "candidate_pipelines": candidates,
    }
    training_payload, actual_sample_rows = _fit_training_payload(
        evaluator,
        requested_rows=sample_rows,
        random_state=random_state,
        fixed_payload=base_payload,
        max_input_chars=max_input_chars,
    )
    if actual_sample_rows < min(int(sample_rows), len(evaluator.ytr_raw)):
        print(
            f"[GPT] Requested {sample_rows} training rows, but using "
            f"{actual_sample_rows} to stay below {int(max_input_chars):,} input characters."
        )
    metadata_only_payload = build_training_payload(
        evaluator, sample_rows=0, random_state=random_state
    )
    history: list[dict] = []
    evaluated_ids: set[int] = set()
    dataset_insights = ""

    for trial in range(n_evaluations):
        remaining_ids = [idx for idx in range(len(points)) if idx not in evaluated_ids]
        prior_trials = [
            {
                "trial": idx + 1,
                "candidate_id": row["candidate_id"],
                "validation_score": row["score"],
                "valid": bool(row["metrics"].get("valid", False)),
            }
            for idx, row in enumerate(history)
        ]
        request_payload = {
            **base_payload,
            "objective": {
                **base_payload["objective"],
                "trial": trial + 1,
                "remaining_evaluations": n_evaluations - trial,
            },
            "training_data": (
                training_payload
                if not sample_once or trial == 0
                else metadata_only_payload
            ),
            "previous_validation_trials": prior_trials,
        }
        if sample_once and actual_sample_rows > 0:
            request_payload["sample_once_protocol"] = (
                "The raw training sample is included only on trial 1. On trial 1, "
                "return reusable dataset_insights summarizing sample properties "
                "relevant to pipeline selection. Later trials receive that summary "
                "instead of the raw rows."
            )
            if trial > 0:
                request_payload["dataset_insights_from_trial_1"] = dataset_insights

        properties = {
            "candidate_id": {"type": "integer", "enum": remaining_ids},
        }
        required = ["candidate_id"]
        if sample_once and actual_sample_rows > 0 and trial == 0:
            properties["dataset_insights"] = {
                "type": "string",
                "description": (
                    "A concise reusable summary of the raw training sample's "
                    "properties that are relevant to future pipeline choices."
                ),
                "maxLength": 4000,
            }
            required.append("dataset_insights")
        schema = {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }
        api_request = {
            "model": model,
            "reasoning": {"effort": reasoning_effort},
            "instructions": SYSTEM_PROMPT,
            "input": request_payload,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "pipeline_choice",
                    "strict": True,
                    "schema": schema,
                }
            },
        }
        if print_api:
            print(f"\n[GPT API REQUEST trial={trial + 1}]")
            print(json.dumps(api_request, indent=2, allow_nan=False))

        response = client.responses.create(
            model=model,
            reasoning={"effort": reasoning_effort},
            instructions=SYSTEM_PROMPT,
            input=json.dumps(request_payload, separators=(",", ":"), allow_nan=False),
            text={
                "format": {
                    "type": "json_schema",
                    "name": "pipeline_choice",
                    "strict": True,
                    "schema": schema,
                }
            },
        )
        if print_api:
            print(f"\n[GPT API RESPONSE trial={trial + 1}]")
            print(json.dumps({
                "response_id": str(getattr(response, "id", "")),
                "output_text": str(response.output_text),
                "usage": _response_usage(response),
            }, indent=2, allow_nan=False))
        choice = json.loads(response.output_text)
        if sample_once and actual_sample_rows > 0 and trial == 0:
            dataset_insights = str(choice["dataset_insights"])
        candidate_id = int(choice["candidate_id"])
        if candidate_id not in remaining_ids:
            raise RuntimeError(f"GPT returned invalid or duplicate candidate ID {candidate_id}.")

        point = points[candidate_id]
        metrics = evaluator.evaluate(point)
        score = float(metrics.get("val_score", metrics.get("val_acc", 0.0)))
        evaluated_ids.add(candidate_id)
        history.append({
            "stage": "gpt",
            "point": point,
            "score": score,
            "metrics": metrics,
            "candidate_id": candidate_id,
            "selection_reason": "",
            "response_id": str(getattr(response, "id", "")),
            "api_provider": "openai",
            "api_model": model,
            "reasoning_effort": reasoning_effort,
            "requested_sample_rows": int(sample_rows),
            "actual_sample_rows": actual_sample_rows,
            "sample_once": bool(sample_once),
            "dataset_insights": dataset_insights if trial == 0 else "",
            "input_characters": len(
                json.dumps(request_payload, separators=(",", ":"), allow_nan=False)
            ),
            "api_usage": _response_usage(response),
        })

    best = max(history, key=lambda row: row["score"])
    return best["point"], float(best["score"]), history
