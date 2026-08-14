#!/usr/bin/env python3
"""Collect and plot retraining-budget results for Guided UCB, BO, and TPOT.

Outputs a tidy CSV, a compact mean-comparison plot, and a detailed plot with one
panel per dataset/model. Missing results are listed in a separate CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUDGETS = (2, 4, 6, 8, 10, 20)
METHOD_BUDGETS_WITHOUT_GUIDED_UCB = frozenset({20})
GPT_BUDGETS = frozenset({2, 4, 6, 8, 10})
GPT_SOURCE_BUDGET = 10
DEFAULT_DATASETS = (
    "madelon",
    "arrhytmia",
    "christine",
    "vehicle",
    "google",
    "wine_red",
    "philippine"
)
MODELS = ("lr", "rf", "nn")
METHODS = ("Guided UCB", "BO", "TPOT", "GPT")
METHOD_STYLE = {
    "Guided UCB": {"color": "#4C72B0", "marker": "o"},
    "BO": {"color": "#DD8452", "marker": "s"},
    "TPOT": {"color": "#55A868", "marker": "^"},
    "GPT": {"color": "#8172B2", "marker": "D"},
}
DISPLAY_DATASET = {
    "madelon": "Madelon",
    "arrhytmia": "Arrhythmia",
    "christine": "Christine",
    "google": "Google",
    "philippine": "Philippine",
    "vehicle": "Vehicle",
    "wine_red": "Wine Red",
    "diabetes130": "Diabetes130",
}


def _accuracy_section(text: str, path: Path) -> str:
    match = re.search(
        r"(?ms)^Metric \d+: accuracy\s*$"
        r"(?P<section>.*?)(?=^Metric \d+:|\Z)",
        text,
    )
    if match is None:
        raise ValueError(f"No accuracy metric section in {path}")
    return match.group("section")


def _read_text_score(path: Path, label: str) -> float:
    section = _accuracy_section(path.read_text(encoding="utf-8"), path)
    match = re.search(
        rf"(?m)^{re.escape(label)} \(accuracy\):\s*"
        r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*$",
        section,
    )
    if match is None:
        raise ValueError(f"No '{label} (accuracy)' value in {path}")
    return float(match.group(1))


def _read_tpot_score(path: Path) -> tuple[float, int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError(f"No results list in {path}")
    result = next((row for row in results if row.get("metric") == "accuracy"), None)
    if result is None:
        raise ValueError(f"No accuracy result in {path}")
    return float(result["avg_test_score"]), int(result.get("runs", 1))


def _read_gpt_prefix_score(path: Path, budget: int) -> tuple[float, int]:
    """Reconstruct GPT's mean test score using each run's first ``budget`` trials."""
    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        history_start = lines.index("Evaluated Points History By Run") + 1
    except ValueError as exc:
        raise ValueError(f"No GPT per-run evaluation history in {path}") from exc

    run_rows: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] | None = None
    for line in lines[history_start:]:
        if re.fullmatch(r"Run \d+ \| seed=\d+", line.strip()):
            if current is not None:
                run_rows.append(current)
            current = []
            continue
        if current is None or not re.match(r"^\d+,", line):
            continue
        fields = next(csv.reader([line]))
        if len(fields) < 6 or fields[3] != "accuracy":
            continue
        current.append((float(fields[4]), float(fields[5])))
    if current is not None:
        run_rows.append(current)

    if not run_rows:
        raise ValueError(f"No GPT run histories found in {path}")
    too_short = [index for index, rows in enumerate(run_rows, start=1) if len(rows) < budget]
    if too_short:
        raise ValueError(
            f"GPT runs {too_short} have fewer than {budget} evaluations in {path}"
        )

    selected_test_scores = []
    for rows in run_rows:
        # max() keeps the first occurrence when validation scores tie, matching
        # the runner's validation-only selection behavior.
        _, test_score = max(rows[:budget], key=lambda pair: pair[0])
        selected_test_scores.append(test_score)
    return float(np.mean(selected_test_scores)), len(selected_test_scores)


def _index_guided(results_dir: Path) -> dict[tuple[str, str, int], Path]:
    pattern = re.compile(
        r"^(?P<dataset>.+)_guideducb_summary_m\d+_r(?P<budget>\d+)_"
        r"(?P<model>lr|rf|nn)\.txt$"
    )
    indexed = {}
    for path in sorted(results_dir.glob("*_guideducb_summary_m*_r*_*.txt")):
        match = pattern.fullmatch(path.name)
        if match:
            key = (match.group("dataset"), match.group("model"), int(match.group("budget")))
            if key in indexed:
                raise ValueError(f"Multiple Guided UCB files for {key}: {indexed[key]} and {path}")
            indexed[key] = path
    return indexed


def collect(args: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    guided = _index_guided(args.results_dir)
    rows, missing = [], []
    for dataset in args.datasets:
        for model in MODELS:
            for budget in args.budgets:
                gpt_path = args.results_dir / (
                    f"{dataset}_gpt_summary_r{GPT_SOURCE_BUDGET}_{model}.txt"
                )
                sources = {
                    "Guided UCB": guided.get((dataset, model, budget)),
                    "BO": args.results_dir / f"{dataset}_vanilla_bo_summary_r{budget}_{model}.txt",
                    "TPOT": args.tpot_dir / f"{dataset}_tpot_summary_r{budget}_{model}.json",
                    "GPT": gpt_path,
                }
                for method, path in sources.items():
                    if not _method_expected(method, budget):
                        continue
                    if path is None or not path.is_file():
                        missing.append({
                            "dataset": dataset, "model": model, "budget": budget,
                            "method": method, "expected_path": "" if path is None else str(path),
                        })
                        continue
                    try:
                        if method == "Guided UCB":
                            score, runs = _read_text_score(path, "Best test score"), 1
                        elif method == "GPT":
                            score, runs = _read_gpt_prefix_score(path, budget)
                        elif method == "BO":
                            score = _read_text_score(path, "Average test score")
                            section = _accuracy_section(path.read_text(encoding="utf-8"), path)
                            runs_match = re.search(r"(?m)^Runs:\s*(\d+)\s*$", section)
                            runs = int(runs_match.group(1)) if runs_match else 1
                        else:
                            score, runs = _read_tpot_score(path)
                    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                        missing.append({
                            "dataset": dataset, "model": model, "budget": budget,
                            "method": method, "expected_path": f"{path} ({exc})",
                        })
                        continue
                    rows.append({
                        "dataset": dataset,
                        "model": model,
                        "budget": budget,
                        "source_budget": GPT_SOURCE_BUDGET if method == "GPT" else budget,
                        "method": method,
                        "test_accuracy": score,
                        "runs": runs,
                        "source": str(path),
                    })
    return rows, missing


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _lookup(rows: list[dict]) -> dict[tuple[str, str, int, str], float]:
    return {
        (row["dataset"], row["model"], int(row["budget"]), row["method"]):
        float(row["test_accuracy"])
        for row in rows
    }


def _method_expected(method: str, budget: int) -> bool:
    if method == "Guided UCB":
        return budget not in METHOD_BUDGETS_WITHOUT_GUIDED_UCB
    if method == "GPT":
        return budget in GPT_BUDGETS
    return True


def _complete_datasets(values, datasets, model, budgets) -> list[str]:
    return [
        dataset for dataset in datasets
        if all(
            (dataset, model, budget, method) in values
            for budget in budgets
            for method in METHODS
            if _method_expected(method, budget)
        )
    ]


def plot_mean(rows: list[dict], args: argparse.Namespace) -> tuple[Path, Path]:
    values = _lookup(rows)
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.15), sharey=True)
    for ax, model in zip(axes, MODELS):
        complete = _complete_datasets(values, args.datasets, model, args.budgets)
        if not complete:
            ax.text(0.5, 0.5, "No complete datasets", ha="center", va="center", transform=ax.transAxes)
        for method in METHODS:
            means = [
                float(np.mean([values[(dataset, model, budget, method)] for dataset in complete]))
                if complete and _method_expected(method, budget)
                else math.nan
                for budget in args.budgets
            ]
            ax.plot(args.budgets, means, linewidth=1.8, markersize=5,
                    label=method, **METHOD_STYLE[method])
        ax.set_title(f"{model.upper()} (n={len(complete)} datasets)")
        ax.set_xlabel("Retraining budget")
        ax.set_xticks(args.budgets)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.55)
    axes[0].set_ylabel("Mean test accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Retraining-budget comparison (fixed complete cases)", y=0.99)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.925),
               ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    png, pdf = args.output_dir / "retraining_methods_mean.png", args.output_dir / "retraining_methods_mean.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def plot_detailed(rows: list[dict], args: argparse.Namespace) -> tuple[Path, Path]:
    values = _lookup(rows)
    nrows = len(args.datasets)
    fig, axes = plt.subplots(nrows, 3, figsize=(9.2, max(2.0 * nrows, 4.0)), sharex=True, squeeze=False)
    for row_idx, dataset in enumerate(args.datasets):
        for col_idx, model in enumerate(MODELS):
            ax = axes[row_idx, col_idx]
            for method in METHODS:
                scores = [values.get((dataset, model, budget, method), math.nan) for budget in args.budgets]
                ax.plot(args.budgets, scores, linewidth=1.35, markersize=4,
                        label=method, **METHOD_STYLE[method])
            if row_idx == 0:
                ax.set_title(model.upper())
            if col_idx == 0:
                ax.set_ylabel(f"{DISPLAY_DATASET.get(dataset, dataset)}\nTest accuracy")
            if row_idx == nrows - 1:
                ax.set_xlabel("Retraining budget")
            ax.set_xticks(args.budgets)
            ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Retraining-budget results by dataset and model", y=0.995)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.975),
               ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    png, pdf = args.output_dir / "retraining_methods_detailed.png", args.output_dir / "retraining_methods_detailed.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", nargs="+", type=int, default=list(DEFAULT_BUDGETS))
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "HPO_feb" / "results")
    parser.add_argument("--tpot-dir", type=Path, default=REPO_ROOT / "baselines" / "Tpot")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "HPO_feb" / "results" / "retraining_comparison")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, missing = collect(args)
    if not rows:
        raise FileNotFoundError("No matching retraining-budget results were found")
    result_csv = args.output_dir / "retraining_results.csv"
    missing_csv = args.output_dir / "missing_results.csv"
    _write_csv(
        result_csv,
        rows,
        ["dataset", "model", "budget", "source_budget", "method", "test_accuracy", "runs", "source"],
    )
    _write_csv(missing_csv, missing, ["dataset", "model", "budget", "method", "expected_path"])
    mean_paths = plot_mean(rows, args)
    detailed_paths = plot_detailed(rows, args)
    if missing:
        warnings.warn(f"{len(missing)} result cells are missing or unreadable; see {missing_csv}")
    print(f"Collected {len(rows)} result cells; missing {len(missing)}")
    print(f"CSV: {result_csv}")
    print(f"Mean plots: {mean_paths[0]}, {mean_paths[1]}")
    print(f"Detailed plots: {detailed_paths[0]}, {detailed_paths[1]}")


if __name__ == "__main__":
    main()
