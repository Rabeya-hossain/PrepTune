#!/usr/bin/env python3
"""Derive smaller vanilla-BO summaries from r20 per-run histories."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUDGETS = (2, 4, 6, 8, 10)


@dataclass(frozen=True)
class Evaluation:
    raw: str
    validation: float
    test: float
    point: str


def _value(text: str, label: str) -> str:
    match = re.search(rf"(?m)^{re.escape(label)}:\s*(.*?)\s*$", text)
    if match is None:
        raise ValueError(f"Missing '{label}'")
    return match.group(1)


def _run_histories(text: str) -> list[tuple[int, str, list[Evaluation]]]:
    marker = "Evaluated Points History By Run\n"
    if marker not in text:
        raise ValueError("Missing BO per-run evaluation histories")
    body = text.split(marker, 1)[1]
    matches = list(re.finditer(r"(?m)^Run (?P<run>\d+) \| seed=(?P<seed>\d+)\s*$", body))
    histories = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        block = body[match.end():end].strip().splitlines()
        rows = []
        for line in block:
            if not re.match(r"^\d+,", line):
                continue
            fields = line.split(",", 8)
            if len(fields) != 9 or fields[3] != "accuracy":
                raise ValueError(f"Malformed BO evaluation row: {line}")
            rows.append(Evaluation(line, float(fields[4]), float(fields[5]), fields[8]))
        if not rows:
            raise ValueError(f"No evaluations for BO run {match.group('run')}")
        histories.append((int(match.group("run")), match.group("seed"), rows))
    if not histories:
        raise ValueError("No BO run histories found")
    return histories


def _render(source: Path, text: str, histories, budget: int) -> str:
    selected = []
    for run, seed, rows in histories:
        if len(rows) < budget:
            raise ValueError(f"Run {run} in {source} has fewer than {budget} evaluations")
        best = max(rows[:budget], key=lambda row: row.validation)
        selected.append((run, seed, best))

    validations = [best.validation for _, _, best in selected]
    tests = [best.test for _, _, best in selected]
    seeds = [int(seed) for _, seed, _ in selected]
    output = [
        f"Dataset: {_value(text, 'Dataset')}",
        f"Name: {_value(text, 'Name')}",
        "Method: vanilla_bo",
        f"Model: {_value(text, 'Model')}",
        f"Retraining budget: {budget}",
        f"Derived from: {source}",
        "Metrics: accuracy",
        "", "", "=" * 88, "Metric 1: accuracy", "=" * 88,
        f"Runs: {len(selected)}",
        f"Seeds: {seeds}",
        f"Average validation score (accuracy): {np.mean(validations):.6f}",
        f"Average test score (accuracy): {np.mean(tests):.6f}",
        f"Average validation accuracy: {np.mean(validations):.6f}",
        f"Average test accuracy: {np.mean(tests):.6f}",
        f"Average evaluations: {float(budget):.2f}",
        "", "Best Result Per Run",
        "run,seed,evaluations,metric_name,best_val_score,best_test_score,best_val_acc,best_test_acc,best_point",
    ]
    for run, seed, best in selected:
        output.append(
            f"{run},{seed},{budget},accuracy,{best.validation:.6f},{best.test:.6f},"
            f"{best.validation:.6f},{best.test:.6f},{best.point}"
        )
    output.extend(["", "Evaluated Points History By Run", ""])
    for run, seed, rows in histories:
        output.extend([
            f"Run {run} | seed={seed}",
            "rank,stage,score,metric_name,val_score,test_score,val_acc,test_acc,point",
            *(row.raw for row in rows[:budget]),
            "",
        ])
    return "\n".join(output)


def _signature(text: str) -> tuple[str, ...]:
    return tuple(_value(text, label) for label in (
        "Runs", "Average evaluations", "Average validation score (accuracy)",
        "Average test score (accuracy)",
    ))


def derive(args: argparse.Namespace) -> tuple[list[Path], list[Path]]:
    created, preserved = [], []
    for model in args.models:
        source = args.results_dir / f"{args.dataset}_vanilla_bo_summary_r20_{model}.txt"
        if not source.is_file():
            raise FileNotFoundError(source)
        text = source.read_text(encoding="utf-8")
        histories = _run_histories(text)
        for budget in args.budgets:
            output = source.with_name(source.name.replace("_r20_", f"_r{budget}_"))
            rendered = _render(source, text, histories, budget)
            if output.exists():
                if _signature(output.read_text(encoding="utf-8")) != _signature(rendered):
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
    parser.add_argument("--budgets", nargs="+", type=int, default=list(DEFAULT_BUDGETS))
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "HPO_feb" / "results")
    return parser.parse_args()


def main() -> None:
    created, preserved = derive(parse_args())
    print(f"Created {len(created)} BO summaries:")
    for path in created:
        print(path)
    print(f"Preserved {len(preserved)} matching summaries")


if __name__ == "__main__":
    main()
