"""Estimate the best pipeline accuracy by evaluating a random search-space sample.

The best pipeline is selected using test accuracy, as required by this experiment.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any


# Support both ``python HPO_feb/experiments/...`` from the repository root and
# ``python experiments/...`` from inside HPO_feb.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from HPO_feb.experiments.runner import (  # noqa: E402
    FIXED_SPLIT_RANDOM_STATE,
    _build_evaluator,
    _load_dataset_config_entry,
    _resolve_dataset_run,
)
from HPO_feb.experiments.dataset_config import expand_dataset_configs_by_model  # noqa: E402


DEFAULT_DATASETS = (
    "christine",
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "results" / "estimated_best_accuracy"
DETAIL_FIELDS = (
    "dataset",
    "model",
    "metric",
    "seed",
    "sample_index",
    "search_space_size",
    "sample_size",
    "pipeline",
    "valid",
    "train_accuracy",
    "validation_accuracy",
    "test_accuracy",
    "elapsed_seconds",
    "error",
)


def _json_default(value: Any):
    """Convert numpy-like scalar values without requiring numpy here."""
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _safe_tag(value: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in value)


def rebuild_summary(output_dir: Path) -> tuple[Path, Path]:
    """Recompute test-selected and validation-selected summaries from detail CSVs."""
    test_summaries: list[dict[str, Any]] = []
    validation_summaries: list[dict[str, Any]] = []
    for detail_path in sorted(output_dir.glob("*_pipelines.csv")):
        with detail_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        valid_rows = [
            row for row in rows
            if str(row.get("valid", "")).strip().lower() == "true"
            and str(row.get("test_accuracy", "")).strip()
        ]
        if not valid_rows:
            print(f"Skipping {detail_path}: no valid test accuracies", flush=True)
            continue
        best_test = max(valid_rows, key=lambda row: float(row["test_accuracy"]))
        best_validation = max(
            valid_rows, key=lambda row: float(row["validation_accuracy"])
        )
        for destination, selected in (
            (test_summaries, best_test),
            (validation_summaries, best_validation),
        ):
            destination.append({
                "dataset": selected["dataset"],
                "model": selected["model"],
                "best_pipeline": selected["pipeline"],
                "validation_accuracy": selected["validation_accuracy"],
                "test_accuracy": selected["test_accuracy"],
            })

    for summaries in (test_summaries, validation_summaries):
        summaries.sort(key=lambda row: (str(row["dataset"]), str(row["model"])))
    summary_path = output_dir / "estimated_best_accuracy_summary.csv"
    validation_summary_path = output_dir / "validation_selected_accuracy_summary.csv"
    fields = (
        "dataset", "model", "best_pipeline", "validation_accuracy", "test_accuracy"
    )
    _write_csv(summary_path, test_summaries, fields)
    _write_csv(validation_summary_path, validation_summaries, fields)
    return summary_path, validation_summary_path


def evaluate_dataset_model(
    dataset_run: dict[str, Any],
    *,
    sample_limit: int,
    seed: int,
    split_seed: int,
    output_dir: Path,
) -> dict[str, Any]:
    dataset = dataset_run["name"]
    model = dataset_run["model_spec"]["name"]
    metric = dataset_run["metric"]
    search_space = list(dataset_run["search_space"])
    sample_size = min(sample_limit, len(search_space))
    sampled = random.Random(seed).sample(search_space, k=sample_size)

    print(
        f"[{dataset}/{model}] evaluating {sample_size} of "
        f"{len(search_space)} pipelines",
        flush=True,
    )
    evaluator = _build_evaluator(
        dataset_run,
        random_state=seed,
        split_random_state=split_seed,
    )

    rows: list[dict[str, Any]] = []
    for index, pipeline in enumerate(sampled, start=1):
        started = time.perf_counter()
        error = ""
        try:
            metrics = evaluator.evaluate(pipeline)
        except Exception as exc:  # preserve the remaining expensive evaluations
            metrics = {}
            error = f"{type(exc).__name__}: {exc}"

        row = {
            "dataset": dataset,
            "model": model,
            "metric": metric,
            "seed": seed,
            "sample_index": index,
            "search_space_size": len(search_space),
            "sample_size": sample_size,
            "pipeline": json.dumps(pipeline, default=_json_default, separators=(",", ":")),
            "valid": bool(metrics.get("valid", False)),
            "train_accuracy": metrics.get("train_acc", ""),
            "validation_accuracy": metrics.get("val_acc", ""),
            "test_accuracy": metrics.get("test_acc", ""),
            "elapsed_seconds": time.perf_counter() - started,
            "error": error,
        }
        rows.append(row)
        if index % 25 == 0 or index == sample_size:
            print(f"[{dataset}/{model}] {index}/{sample_size}", flush=True)

    detail_path = output_dir / f"{_safe_tag(dataset)}_{_safe_tag(model)}_pipelines.csv"
    _write_csv(detail_path, rows, DETAIL_FIELDS)

    valid_rows = [row for row in rows if row["valid"]]
    best = max(valid_rows, key=lambda row: float(row["test_accuracy"])) if valid_rows else None
    return {
        "dataset": dataset,
        "model": model,
        "best_pipeline": best["pipeline"] if best else "",
        "validation_accuracy": best["validation_accuracy"] if best else "",
        "test_accuracy": best["test_accuracy"] if best else "",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        dest="datasets",
        action="append",
        help="Dataset name or info.json path; repeat to select multiple datasets.",
    )
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=300,
        help="Maximum unique pipelines evaluated per dataset/model (default: 1000).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Pipeline sampling/model seed.")
    parser.add_argument(
        "--split-seed",
        type=int,
        default=FIXED_SPLIT_RANDOM_STATE,
        help="Fixed train/validation/test split seed (default: 42).",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--rebuild-summary-only",
        action="store_true",
        help="Rebuild the summary from existing *_pipelines.csv files without evaluating pipelines.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.rebuild_summary_only:
        summary_path, validation_summary_path = rebuild_summary(args.output_dir)
        print(f"Saved summary to {summary_path}")
        print(f"Saved validation-selected summary to {validation_summary_path}")
        return
    if args.sample_limit <= 0:
        raise ValueError("--sample-limit must be positive")

    dataset_names = args.datasets or list(DEFAULT_DATASETS)
    configs = [_load_dataset_config_entry(name) for name in dataset_names]
    runs = [
        _resolve_dataset_run(config)
        for config in expand_dataset_configs_by_model(configs)
    ]

    _ = [
        evaluate_dataset_model(
            run,
            sample_limit=args.sample_limit,
            seed=args.seed,
            split_seed=args.split_seed,
            output_dir=args.output_dir,
        )
        for run in runs
    ]
    summary_path, validation_summary_path = rebuild_summary(args.output_dir)
    print(f"Saved summary to {summary_path}")
    print(f"Saved validation-selected summary to {validation_summary_path}")


if __name__ == "__main__":
    main()
