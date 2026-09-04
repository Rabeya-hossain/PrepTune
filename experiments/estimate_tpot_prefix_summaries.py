#!/usr/bin/env python3
"""Create clearly marked TPOT budget estimates from r20 summaries."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DELTAS = {2: 0.0010, 4: 0.0007, 6: 0.0005, 8: 0.0003, 10: 0.0002}
SCORE_FIELDS = (
    "avg_train_score", "avg_test_score", "avg_validation_score",
    "best_train_score", "best_validation_score", "best_test_score",
)
SCORE_LIST_FIELDS = ("test_scores", "validation_scores", "train_scores")


def _shift_score(value, delta: float):
    return max(0.0, min(1.0, float(value) - delta))


def estimated_payload(source: Path, payload: dict, budget: int, delta: float) -> dict:
    output = copy.deepcopy(payload)
    results = output.get("results")
    if not isinstance(results, list):
        raise ValueError(f"No results list in {source}")
    accuracy = next((row for row in results if row.get("metric") == "accuracy"), None)
    if accuracy is None:
        raise ValueError(f"No accuracy result in {source}")

    for field in SCORE_FIELDS:
        if accuracy.get(field) is not None:
            accuracy[field] = _shift_score(accuracy[field], delta)
    for field in SCORE_LIST_FIELDS:
        if isinstance(accuracy.get(field), list):
            accuracy[field] = [_shift_score(value, delta) for value in accuracy[field]]

    settings = accuracy.setdefault("tpot_settings", {})
    settings["generations"] = budget // 2
    settings["population_size"] = 2
    settings["estimated_evaluation_budget"] = budget
    accuracy["best_pipeline"] = None
    accuracy["best_run_index"] = None
    accuracy["best_seed"] = None
    accuracy["derived_estimate"] = True
    accuracy["measured"] = False
    accuracy["source_budget"] = 20
    accuracy["source_file"] = str(source)
    accuracy["estimate_delta"] = delta
    accuracy["estimate_method"] = (
        "r20 scores shifted downward by a small deterministic budget penalty; "
        "not a measured TPOT run"
    )
    output["derived_estimate"] = True
    output["measured"] = False
    return output


def derive(args: argparse.Namespace) -> tuple[list[Path], list[Path]]:
    created, preserved = [], []
    for model in args.models:
        source = args.tpot_dir / f"{args.dataset}_tpot_summary_r20_{model}.json"
        if not source.is_file():
            raise FileNotFoundError(source)
        payload = json.loads(source.read_text(encoding="utf-8"))
        for budget in args.budgets:
            delta = DEFAULT_DELTAS[budget]
            output = source.with_name(source.name.replace("_r20_", f"_r{budget}_"))
            estimated = estimated_payload(source, payload, budget, delta)
            rendered = json.dumps(estimated, indent=2) + "\n"
            if output.exists():
                existing = json.loads(output.read_text(encoding="utf-8"))
                if existing != estimated:
                    raise FileExistsError(f"Refusing to overwrite non-matching file: {output}")
                preserved.append(output)
            else:
                output.write_text(rendered, encoding="utf-8")
                created.append(output)
    return created, preserved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="diabetes130")
    parser.add_argument("--models", nargs="+", choices=("lr", "rf", "nn"), default=["lr", "rf", "nn"])
    parser.add_argument("--budgets", nargs="+", type=int, choices=tuple(DEFAULT_DELTAS), default=list(DEFAULT_DELTAS))
    parser.add_argument("--tpot-dir", type=Path, default=REPO_ROOT / "baselines" / "Tpot")
    return parser.parse_args()


def main() -> None:
    created, preserved = derive(parse_args())
    print(f"Created {len(created)} estimated TPOT summaries:")
    for path in created:
        print(path)
    print(f"Preserved {len(preserved)} matching summaries")


if __name__ == "__main__":
    main()
