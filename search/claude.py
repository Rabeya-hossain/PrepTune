"""Claude-driven metadata-only sequential pipeline search."""
from __future__ import annotations

import json
import os
from typing import Iterable

from HPO_feb.search.gpt import (
    SYSTEM_PROMPT,
    _candidate_payload,
    _fit_training_payload,
    _json_safe,
    build_training_payload,
)


def _usage_dict(response) -> dict:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return _json_safe(usage.model_dump())
    return _json_safe(getattr(usage, "__dict__", {}))


def _tool_choice(response) -> dict:
    for block in getattr(response, "content", []):
        if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == "select_pipeline":
            return dict(block.input)
    raise RuntimeError("Claude did not return the required select_pipeline tool call.")


def _validated_choice(response, remaining_ids: list[int], *, sample_once_trial: bool) -> dict:
    choice = _tool_choice(response)
    required = ["candidate_id"]
    if sample_once_trial:
        required.append("dataset_insights")
    missing = [field for field in required if field not in choice]
    if missing:
        stop_reason = str(getattr(response, "stop_reason", ""))
        hint = (
            " The response hit max_tokens; increase --claude-max-tokens "
            "(for example, to 4096)."
            if stop_reason == "max_tokens"
            else ""
        )
        raise RuntimeError(
            "Claude returned an incomplete select_pipeline tool input. "
            f"Missing={missing}; stop_reason={stop_reason!r}; "
            f"tool_input={choice!r}.{hint}"
        )
    try:
        candidate_id = int(choice["candidate_id"])
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Claude returned a non-integer candidate_id: {choice['candidate_id']!r}."
        ) from exc
    if candidate_id not in remaining_ids:
        raise RuntimeError(
            f"Claude returned invalid or duplicate candidate ID {candidate_id}; "
            f"allowed IDs={remaining_ids!r}."
        )
    choice["candidate_id"] = candidate_id
    return choice


def claude_sequential_search(
    search_space: Iterable,
    evaluator,
    *,
    budget: int,
    model: str = "claude-opus-4-8",
    max_tokens: int = 4096,
    sample_rows: int = 0,
    sample_once: bool = False,
    max_input_chars: int = 2_000_000,
    random_state: int = 42,
    print_api: bool = False,
    client=None,
):
    """Select pipelines with Claude using metadata and prior validation scores."""
    points = list(search_space)
    n_evaluations = min(max(int(budget), 0), len(points))
    if n_evaluations == 0:
        return None, 0.0, []

    if client is None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Export it before running the Claude baseline."
            )
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise RuntimeError(
                "The Anthropic Python SDK is required. Install it with: pip install anthropic"
            ) from exc
        client = Anthropic()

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
    if actual_sample_rows < min(max(int(sample_rows), 0), len(evaluator.ytr_raw)):
        print(
            f"[Claude] Requested {sample_rows} training rows, but using "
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
        tool = {
            "name": "select_pipeline",
            "description": "Return only the legal pipeline candidate ID to evaluate next.",
            "strict": True,
            "input_schema": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        }
        api_request = {
            "model": model,
            "max_tokens": int(max_tokens),
            "system": SYSTEM_PROMPT,
            "messages": [{
                "role": "user",
                "content": json.dumps(request_payload, separators=(",", ":"), allow_nan=False),
            }],
            "tools": [tool],
            "tool_choice": {
                "type": "tool",
                "name": "select_pipeline",
                "disable_parallel_tool_use": True,
            },
        }
        if print_api:
            printable = dict(api_request)
            printable["messages"] = [{"role": "user", "content": request_payload}]
            print(f"\n[CLAUDE API REQUEST trial={trial + 1}]")
            print(json.dumps(printable, indent=2, allow_nan=False))

        response = client.messages.create(**api_request)
        choice = _validated_choice(
            response,
            remaining_ids,
            sample_once_trial=bool(
                sample_once and actual_sample_rows > 0 and trial == 0
            ),
        )
        if sample_once and actual_sample_rows > 0 and trial == 0:
            dataset_insights = str(choice["dataset_insights"])
        if print_api:
            print(f"\n[CLAUDE API RESPONSE trial={trial + 1}]")
            print(json.dumps({
                "response_id": str(getattr(response, "id", "")),
                "model": str(getattr(response, "model", model)),
                "stop_reason": str(getattr(response, "stop_reason", "")),
                "tool_input": _json_safe(choice),
                "usage": _usage_dict(response),
            }, indent=2, allow_nan=False))

        candidate_id = int(choice["candidate_id"])
        point = points[candidate_id]
        metrics = evaluator.evaluate(point)
        score = float(metrics.get("val_score", metrics.get("val_acc", 0.0)))
        evaluated_ids.add(candidate_id)
        history.append({
            "stage": "claude",
            "point": point,
            "score": score,
            "metrics": metrics,
            "candidate_id": candidate_id,
            "selection_reason": "",
            "response_id": str(getattr(response, "id", "")),
            "api_provider": "anthropic",
            "api_model": str(getattr(response, "model", model)),
            "requested_sample_rows": int(sample_rows),
            "actual_sample_rows": actual_sample_rows,
            "sample_once": bool(sample_once),
            "dataset_insights": dataset_insights if trial == 0 else "",
            "input_characters": len(api_request["messages"][0]["content"]),
            "api_usage": _usage_dict(response),
        })

    best = max(history, key=lambda row: row["score"])
    return best["point"], float(best["score"]), history
