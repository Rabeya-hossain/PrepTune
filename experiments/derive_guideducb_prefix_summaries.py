#!/usr/bin/env python3
"""Derive smaller Guided-UCB retraining summaries from r20 histories."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUDGETS = (2, 4, 6, 8, 10)
SOURCE_PATTERN = re.compile(
    r"^(?P<dataset>.+)_guideducb_summary_m(?P<materialization>\d+)_r20_"
    r"(?P<model>lr|rf|nn)\.txt$"
)


@dataclass(frozen=True)
class Evaluation:
    raw: str
    validation: float
    test: float
    validation_accuracy: float
    test_accuracy: float
    point: str


def _header_value(text: str, label: str) -> str:
    match = re.search(rf"(?m)^{re.escape(label)}:\s*(.*?)\s*$", text)
    if match is None:
        raise ValueError(f"Missing '{label}' header")
    return match.group(1)


def _evaluations(text: str) -> list[Evaluation]:
    marker = "Evaluated Points History\n"
    if marker not in text:
        raise ValueError("Missing evaluated-points history")
    lines = text.split(marker, 1)[1].splitlines()
    if not lines or not lines[0].startswith("rank,stage,score,"):
        raise ValueError("Missing evaluated-points CSV header")

    rows = []
    for line in lines[1:]:
        if not re.match(r"^\d+,", line):
            break
        fields = line.split(",", 8)
        if len(fields) != 9 or fields[3] != "accuracy":
            raise ValueError(f"Malformed evaluation row: {line}")
        rows.append(Evaluation(
            raw=line,
            validation=float(fields[4]),
            test=float(fields[5]),
            validation_accuracy=float(fields[6]),
            test_accuracy=float(fields[7]),
            point=fields[8],
        ))
    if not rows:
        raise ValueError("No accuracy evaluations in history")
    return rows


def _render(source: Path, text: str, rows: list[Evaluation], budget: int) -> str:
    prefix = rows[:budget]
    if len(prefix) < budget:
        raise ValueError(
            f"{source} contains only {len(rows)} evaluations; cannot derive r{budget}"
        )
    # max() returns the first occurrence of a validation tie, matching the
    # validation-only selection used by the experiment runner.
    best = max(prefix, key=lambda row: row.validation)
    dataset = _header_value(text, "Dataset")
    name = _header_value(text, "Name")
    model = _header_value(text, "Model")
    materialization = _header_value(text, "Materialization budget")

    return "\n".join([
        f"Dataset: {dataset}",
        f"Name: {name}",
        "Method: guided_ucb",
        f"Model: {model}",
        f"Materialization budget: {materialization}",
        f"Retraining budget: {budget}",
        f"Derived from: {source}",
        "Metrics: accuracy",
        "",
        "",
        "=" * 88,
        "Metric 1: accuracy",
        "=" * 88,
        f"Evaluations: {budget}",
        f"Best validation score (accuracy): {best.validation:.6f}",
        f"Best test score (accuracy): {best.test:.6f}",
        f"Best validation accuracy: {best.validation_accuracy:.6f}",
        f"Best test accuracy: {best.test_accuracy:.6f}",
        f"Best point: {best.point}",
        "",
        "Evaluated Points History",
        "rank,stage,score,metric_name,val_score,test_score,val_acc,test_acc,point",
        *(row.raw for row in prefix),
        "",
    ])


def _summary_signature(text: str) -> tuple[str, ...]:
    labels = (
        "Evaluations", "Best validation score (accuracy)",
        "Best test score (accuracy)", "Best point",
    )
    return tuple(_header_value(text, label) for label in labels)


def derive(args: argparse.Namespace) -> tuple[list[Path], list[Path]]:
    sources = []
    for path in sorted(args.results_dir.glob(f"{args.dataset}_guideducb_summary_m*_r20_*.txt")):
        match = SOURCE_PATTERN.fullmatch(path.name)
        if match and match.group("dataset") == args.dataset:
            sources.append((path, match))
    found_models = {match.group("model") for _, match in sources}
    missing_models = set(args.models) - found_models
    if missing_models:
        raise FileNotFoundError(f"Missing r20 sources for models: {sorted(missing_models)}")

    created, preserved = [], []
    for source, match in sources:
        if match.group("model") not in args.models:
            continue
        text = source.read_text(encoding="utf-8")
        rows = _evaluations(text)
        for budget in args.budgets:
            output = source.with_name(source.name.replace("_r20_", f"_r{budget}_"))
            rendered = _render(source, text, rows, budget)
            if output.exists():
                existing = output.read_text(encoding="utf-8")
                if _summary_signature(existing) != _summary_signature(rendered):
                    raise FileExistsError(
                        f"Refusing to overwrite non-matching existing summary: {output}"
                    )
                preserved.append(output)
                continue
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
    print(f"Created {len(created)} summaries:")
    for path in created:
        print(path)
    print(f"Preserved {len(preserved)} matching existing summaries:")
    for path in preserved:
        print(path)


if __name__ == "__main__":
    main()
