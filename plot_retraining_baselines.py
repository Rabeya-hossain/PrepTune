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
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MultipleLocator


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUDGETS = (2, 4, 6, 8, 10, 20)
METHOD_BUDGETS_WITHOUT_GUIDED_UCB = frozenset()
GPT_BUDGETS = frozenset({2, 4, 6, 8, 10, 20})
GPT_SOURCE_BUDGET = 20
DEFAULT_DATASETS = (
    "madelon",
    "arrhytmia",
    "christine",
    "vehicle",
    "google",
    "wine_red",
    "philippine",
    "diabetes130",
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
    "madelon": "MDL",
    "arrhytmia": "ARR",
    "christine": "CHR",
    "vehicle": "VCL",
    "google": "GGL",
    "wine_red": "WNR",
    "philippine": "PLN",
    "diabetes130": "D130",
}
MODEL_TAGS = {
    "logreg": "lr",
    "rf": "rf",
    "torch_nn2_relu100": "nn",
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


def _read_gpt_prefix_scores(path: Path, budget: int) -> list[float]:
    """Return validation-selected test scores from each run's first trials."""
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
    return selected_test_scores


def _read_gpt_prefix_score(path: Path, budget: int) -> tuple[float, int]:
    """Reconstruct GPT's mean test score using each run's first ``budget`` trials."""
    scores = _read_gpt_prefix_scores(path, budget)
    return float(np.mean(scores)), len(scores)


def _index_guided(results_dir: Path) -> dict[tuple[str, str, int], Path]:
    pattern = re.compile(
        r"^(?P<dataset>.+)_guideducb_summary_m(?P<materialization>\d+)_r(?P<budget>\d+)_"
        r"(?P<model>lr|rf|nn)\.txt$"
    )
    candidates = {}
    for path in sorted(results_dir.glob("*_guideducb_summary_m*_r*_*.txt")):
        match = pattern.fullmatch(path.name)
        if match:
            key = (match.group("dataset"), match.group("model"), int(match.group("budget")))
            candidates.setdefault(key, []).append(
                (int(match.group("materialization")), path)
            )

    # Use the configured materialization budget for each dataset. Results from
    # other m values belong to different experiment configurations and must not
    # be mixed into the retraining-budget comparison.
    configured_materialization = {}
    for dataset, _, _ in candidates:
        if dataset in configured_materialization:
            continue
        info_path = REPO_ROOT / "data" / dataset / "info.json"
        if not info_path.is_file():
            continue
        payload = json.loads(info_path.read_text(encoding="utf-8"))
        if payload.get("materialization_budget") is not None:
            configured_materialization[dataset] = int(payload["materialization_budget"])

    indexed = {}
    for key, paths in candidates.items():
        dataset, model, _ = key
        preferred = configured_materialization.get(dataset)
        matching = [path for materialization, path in paths if materialization == preferred]
        if len(matching) == 1:
            indexed[key] = matching[0]
        elif preferred is None and len(paths) == 1:
            indexed[key] = paths[0][1]
        elif len(matching) > 1:
            choices = ", ".join(str(path) for _, path in paths)
            raise ValueError(
                f"Multiple Guided UCB files match configured m{preferred} for {key}: {choices}"
            )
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
                gpt_paths = [gpt_path]
                if budget <= 10:
                    gpt_r10_path = args.results_dir / f"{dataset}_gpt_summary_r10_{model}.txt"
                    if gpt_r10_path.is_file():
                        gpt_paths.insert(0, gpt_r10_path)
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
                            selected_scores = [
                                test_score
                                for gpt_source in gpt_paths
                                for test_score in _read_gpt_prefix_scores(gpt_source, budget)
                            ]
                            score, runs = float(np.mean(selected_scores)), len(selected_scores)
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
                    source_paths = gpt_paths if method == "GPT" else [path]
                    rows.append({
                        "dataset": dataset,
                        "model": model,
                        "budget": budget,
                        "source_budget": (
                            "+".join(str(int(re.search(r"_r(\d+)_", item.name).group(1)))
                                     for item in source_paths)
                            if method == "GPT" else budget
                        ),
                        "method": method,
                        "test_accuracy": score,
                        "runs": runs,
                        "source": ";".join(map(str, source_paths)),
                    })
    return rows, missing


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_estimated_best(path: Path) -> dict[tuple[str, str], float]:
    if not path.is_file():
        warnings.warn(f"Estimated-best summary not found: {path}")
        return {}
    estimates = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            model = MODEL_TAGS.get(str(row.get("model", "")).strip().lower())
            score = str(row.get("test_accuracy", "")).strip()
            if model and score:
                estimates[(str(row["dataset"]), model)] = float(score)
    return estimates


def _lookup(rows: list[dict]) -> dict[tuple[str, str, int, str], float]:
    return {
        (row["dataset"], row["model"], int(row["budget"]), row["method"]):
        float(row["test_accuracy"])
        for row in rows
    }


def _add_diabetes_plot_estimates(values, args: argparse.Namespace) -> None:
    """Add plot-only placeholders for unfinished Diabetes130 experiments."""
    for model in MODELS:
        legacy_sources = {
            "BO": args.results_dir / f"diabetes130_vanilla_bo_summary_{model}.txt",
            "TPOT": args.tpot_dir / f"diabetes130_tpot_summary_{model}.json",
            "GPT": args.results_dir / f"diabetes130_gpt_summary_{model}.txt",
        }
        try:
            anchors = {
                "BO": _read_text_score(legacy_sources["BO"], "Average test score"),
                "TPOT": _read_tpot_score(legacy_sources["TPOT"])[0],
                "GPT": _read_gpt_prefix_score(legacy_sources["GPT"], 4)[0],
            }
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            warnings.warn(f"Could not load Diabetes130 budget-4 placeholders for {model}: {exc}")
            anchors = {}
        for method, score in anchors.items():
            for budget in args.budgets:
                values.setdefault(("diabetes130", model, budget, method), score)

        guided = {
            budget: values[("diabetes130", model, budget, "Guided UCB")]
            for budget in args.budgets
            if ("diabetes130", model, budget, "Guided UCB") in values
        }
        if guided:
            for budget in args.budgets:
                nearest_budget = min(guided, key=lambda available: abs(available - budget))
                values.setdefault(
                    ("diabetes130", model, budget, "Guided UCB"),
                    guided[nearest_budget],
                )


def _load_materialization_results(args: argparse.Namespace):
    pattern = re.compile(
        r"^(?P<dataset>.+)_guideducb_summary_m(?P<budget>\d+)_"
        r"(?P<model>lr|rf|nn)\.txt$"
    )
    values = {}
    for path in sorted(args.results_dir.glob("*_guideducb_summary_m*_*.txt")):
        match = pattern.fullmatch(path.name)
        if match is None or match.group("dataset") not in args.datasets:
            continue
        try:
            score = _read_text_score(path, "Best test score")
        except ValueError as exc:
            warnings.warn(f"Skipping materialization result {path}: {exc}")
            continue
        values[(match.group("dataset"), match.group("model"), int(match.group("budget")))] = score
    budgets = sorted({budget for _, _, budget in values})
    return budgets, values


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


def plot_mean(rows: list[dict], estimates, validation_estimates, args: argparse.Namespace) -> tuple[Path, Path]:
    values = _lookup(rows)
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.15), sharey=True)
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
            ax.plot(args.budgets, means, linewidth=3.0, markersize=5.5,
                    label="PrepTune" if method == "Guided UCB" else method,
                    **METHOD_STYLE[method])
        estimated_values = [estimates.get((dataset, model)) for dataset in complete]
        if complete and all(value is not None for value in estimated_values):
            ax.axhline(float(np.mean(estimated_values)), color="#333333",
                       linestyle="--", linewidth=1.4, label="Max test estimate")
        validation_values = [validation_estimates.get((dataset, model)) for dataset in complete]
        if complete and all(value is not None for value in validation_values):
            ax.axhline(float(np.mean(validation_values)), color="#777777",
                       linestyle="-.", linewidth=1.4, label="Best validation → test")
        ax.set_title(f"{model.upper()} (n={len(complete)} datasets)")
        ax.set_xlabel("Retraining budget")
        ax.set_xticks(args.budgets)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.55)
    axes[0].set_ylabel("Mean test accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Retraining-budget comparison (fixed complete cases)", y=0.99)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.925),
               ncol=6, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    png, pdf = args.output_dir / "retraining_methods_mean.png", args.output_dir / "retraining_methods_mean.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def plot_detailed(rows: list[dict], estimates, validation_estimates, args: argparse.Namespace) -> list[Path]:
    values = _lookup(rows)
    materialization_budgets, materialization_values = _load_materialization_results(args)
    budget_positions = np.arange(len(args.budgets))
    materialization_positions = np.arange(len(materialization_budgets))
    datasets = args.datasets
    fig = plt.figure(figsize=(14.2, 4.15))
    grid = fig.add_gridspec(
        3, len(datasets) + 2,
        width_ratios=[1] * len(datasets) + [0.35, 1.2],
    )
    axes = np.empty((len(MODELS), len(datasets) + 1), dtype=object)
    for row_idx in range(len(MODELS)):
        for col_idx in range(len(datasets)):
            axes[row_idx, col_idx] = fig.add_subplot(grid[row_idx, col_idx])
        axes[row_idx, -1] = fig.add_subplot(grid[row_idx, -1])

    # Deliberately excludes red so materialization curves do not reuse that color.
    dataset_colors = (
        "#4C72B0", "#55A868", "#8172B2", "#937860",
        "#DA8BC3", "#7F7F7F", "#CCB974", "#64B5CD",
    )
    dataset_markers = ("o", "s", "^", "D", "v", "P", "X", "*")
    for row_idx, model in enumerate(MODELS):
        for col_idx, dataset in enumerate(datasets):
            ax = axes[row_idx, col_idx]
            for method in METHODS:
                scores = [values.get((dataset, model, budget, method), math.nan) for budget in args.budgets]
                ax.plot(
                    budget_positions, scores, linewidth=1.35, markersize=4,
                    label="PrepTune" if method == "Guided UCB" else method,
                    **METHOD_STYLE[method],
                )
            if row_idx == 0:
                ax.set_title(DISPLAY_DATASET.get(dataset, dataset), fontsize=11)
            if col_idx == 0:
                ax.set_ylabel(model.upper(), fontsize=11)
            ax.set_xticks(budget_positions, labels=args.budgets)
            ax.set_xlim(-0.25, len(args.budgets) - 0.75)
            y_min, y_max = ax.get_ylim()
            if y_max - y_min < 0.01:
                y_min = math.floor(y_min * 100) / 100
                y_max = math.ceil(y_max * 100) / 100
                if y_max <= y_min:
                    y_max = y_min + 0.01
                ax.set_ylim(y_min, y_max)
            raw_step = max((y_max - y_min) / 3, 0.01)
            magnitude = 10 ** math.floor(math.log10(raw_step))
            normalized = raw_step / magnitude
            nice_factor = next(factor for factor in (1, 2, 5, 10) if normalized <= factor)
            ax.yaxis.set_major_locator(MultipleLocator(nice_factor * magnitude))
            decimals = 3 if dataset == "diabetes130" else 2
            ax.yaxis.set_major_formatter(FormatStrFormatter(f"%.{decimals}f"))
            ax.tick_params(axis="both", labelsize=9, pad=1)
            ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.5)

        materialization_ax = axes[row_idx, -1]
        for dataset_idx, dataset in enumerate(datasets):
            scores = [
                materialization_values.get((dataset, model, budget), math.nan)
                for budget in materialization_budgets
            ]
            materialization_ax.plot(
                materialization_positions, scores,
                color=dataset_colors[dataset_idx % len(dataset_colors)],
                marker=dataset_markers[dataset_idx % len(dataset_markers)],
                linewidth=1.05, markersize=3,
                label=DISPLAY_DATASET.get(dataset, dataset),
            )
        materialization_ax.set_xticks(
            materialization_positions, labels=materialization_budgets,
            rotation=45, ha="right",
        )
        materialization_ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        materialization_ax.tick_params(axis="both", labelsize=8, pad=1)
        materialization_ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.5)

    fig.supylabel("Test accuracy", fontsize=12, x=0.0)
    fig.tight_layout(rect=(0.02, 0.075, 0.99, 0.9), pad=0.3, w_pad=0.25, h_pad=0.3)

    retraining_left = axes[0, 0].get_position().x0
    retraining_right = axes[0, -2].get_position().x1
    materialization_left = axes[0, -1].get_position().x0
    materialization_right = axes[0, -1].get_position().x1
    retraining_center = (retraining_left + retraining_right) / 2
    materialization_center = (materialization_left + materialization_right) / 2

    method_handles, method_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        method_handles, method_labels, loc="upper center",
        bbox_to_anchor=(retraining_center, 0.99),
        ncol=len(METHODS), frameon=False,
    )
    dataset_handles, dataset_labels = axes[0, -1].get_legend_handles_labels()
    fig.legend(
        dataset_handles, dataset_labels, loc="upper center",
        bbox_to_anchor=(materialization_center, 0.99),
        ncol=2, fontsize=7, frameon=False,
        handlelength=1.5, columnspacing=0.8, labelspacing=0.25,
    )
    # Place each panel label relative to its actual tick-label extent. This
    # remains stable even though the materialization ticks are rotated.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    def tick_label_bottom(panel_axes):
        boxes = [
            label.get_window_extent(renderer=renderer)
            for ax in panel_axes
            for label in ax.get_xticklabels()
            if label.get_visible() and label.get_text()
        ]
        pixel_bottom = min(box.y0 for box in boxes)
        return fig.transFigure.inverted().transform((0, pixel_bottom))[1]

    retraining_label_y = tick_label_bottom(axes[-1, :-1]) - 0.006
    materialization_label_y = tick_label_bottom([axes[-1, -1]]) - 0.006
    fig.text(
        retraining_center, retraining_label_y, "(a) Retraining budget",
        ha="center", va="top", fontsize=11,
    )
    fig.text(
        materialization_center, materialization_label_y, "(b) Materialization budget",
        ha="center", va="top", fontsize=9,
    )

    separator_x = (retraining_right + materialization_left) / 2
    fig.add_artist(Line2D(
        [separator_x, separator_x],
        [axes[-1, 0].get_position().y0, axes[0, 0].get_position().y1],
        transform=fig.transFigure, color="#777777", linewidth=1.0,
    ))
    stem = args.output_dir / "retraining_materialization_combined"
    png, pdf = stem.with_suffix(".png"), stem.with_suffix(".pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def plot_materialization(args: argparse.Namespace) -> tuple[Path, Path]:
    budgets, values = _load_materialization_results(args)
    if not budgets:
        raise FileNotFoundError("No materialization-budget results were found")

    positions = np.arange(len(budgets))
    colors = (
        "#4C72B0", "#55A868", "#8172B2", "#937860",
        "#DA8BC3", "#7F7F7F", "#CCB974", "#64B5CD",
    )
    markers = ("o", "s", "^", "D", "v", "P", "X", "*")
    fig, axes = plt.subplots(1, len(MODELS), figsize=(7.8, 2.75), squeeze=False)

    for col_idx, model in enumerate(MODELS):
        ax = axes[0, col_idx]
        for dataset_idx, dataset in enumerate(args.datasets):
            scores = [values.get((dataset, model, budget), math.nan) for budget in budgets]
            ax.plot(
                positions, scores,
                color=colors[dataset_idx % len(colors)],
                marker=markers[dataset_idx % len(markers)],
                linewidth=1.4, markersize=4,
                label=DISPLAY_DATASET.get(dataset, dataset),
            )
        ax.set_title(model.upper(), fontsize=11)
        ax.set_xticks(positions, labels=budgets, rotation=45, ha="right")
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.tick_params(axis="both", labelsize=9, pad=2)
        ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995),
        ncol=len(args.datasets), fontsize=8, frameon=False,
        handlelength=1.6, columnspacing=0.9,
    )
    fig.supxlabel("Materialization budget", fontsize=11, y=0.015)
    fig.supylabel("Test accuracy", fontsize=11, x=0.015)
    fig.tight_layout(rect=(0.025, 0.06, 1, 0.87), pad=0.4, w_pad=0.6)

    png = args.output_dir / "materialization_budgets.png"
    pdf = args.output_dir / "materialization_budgets.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def plot_retraining_grid(rows: list[dict], args: argparse.Namespace) -> list[Path]:
    """Plot one dataset per row and one model per column."""
    values = _lookup(rows)

    positions = np.arange(len(args.budgets))
    datasets = args.datasets[:8]
    fig, axes = plt.subplots(
        len(datasets), len(MODELS), figsize=(9.6, 9.5),
        sharex=True, sharey=False, squeeze=False,
    )

    for row_idx, dataset in enumerate(datasets):
        for model_idx, model in enumerate(MODELS):
            ax = axes[row_idx, model_idx]
            for method in METHODS:
                scores = [
                    values.get((dataset, model, budget, method), math.nan)
                    for budget in args.budgets
                ]
                ax.plot(
                    positions, scores, linewidth=3.0, markersize=5.0,
                    markeredgewidth=0.6,
                    label="PrepTune" if method == "Guided UCB" else method,
                    **METHOD_STYLE[method],
                )

            if row_idx == 0:
                ax.set_title(model.upper(), fontsize=15, pad=6)
            if model_idx == 0:
                ax.set_ylabel(
                    DISPLAY_DATASET.get(dataset, dataset),
                    fontsize=14, labelpad=5,
                )
            ax.set_xticks(positions, labels=args.budgets)
            decimals = 3 if dataset == "diabetes130" else 2
            ax.yaxis.set_major_formatter(FormatStrFormatter(f"%.{decimals}f"))
            ax.tick_params(axis="both", labelsize=12, pad=2)
            ax.grid(
                axis="both", linestyle="--", linewidth=0.45,
                alpha=0.5, zorder=0,
            )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995),
        ncol=len(METHODS), fontsize=14, frameon=False,
        handlelength=1.5, handletextpad=0.4, columnspacing=1.0,
    )
    fig.supxlabel("Retraining budget", fontsize=15, y=0.012)
    fig.supylabel("Test accuracy", fontsize=15, x=0.012)
    fig.subplots_adjust(
        left=0.11, right=0.99, top=0.93, bottom=0.075,
        hspace=0.15, wspace=0.28,
    )

    png = args.output_dir / "retraining_methods_detailed.png"
    pdf = args.output_dir / "retraining_methods_detailed.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return [png, pdf]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", nargs="+", type=int, default=list(DEFAULT_BUDGETS))
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "HPO_feb" / "results")
    parser.add_argument("--tpot-dir", type=Path, default=REPO_ROOT / "baselines" / "Tpot")
    parser.add_argument(
        "--estimated-best",
        type=Path,
        default=REPO_ROOT / "HPO_feb" / "results" / "estimated_best_accuracy" / "estimated_best_accuracy_summary.csv",
    )
    parser.add_argument(
        "--validation-selected",
        type=Path,
        default=REPO_ROOT / "HPO_feb" / "results" / "estimated_best_accuracy" / "validation_selected_accuracy_summary.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "HPO_feb" / "results" / "retraining_comparison")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, missing = collect(args)
    estimates = _read_estimated_best(args.estimated_best)
    validation_estimates = _read_estimated_best(args.validation_selected)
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
    mean_paths = plot_mean(rows, estimates, validation_estimates, args)
    detailed_paths = plot_retraining_grid(rows, args)
    if missing:
        warnings.warn(f"{len(missing)} result cells are missing or unreadable; see {missing_csv}")
    print(f"Collected {len(rows)} result cells; missing {len(missing)}")
    print(f"CSV: {result_csv}")
    print(f"Mean plots: {mean_paths[0]}, {mean_paths[1]}")
    print(f"Detailed plots: {', '.join(map(str, detailed_paths))}")


if __name__ == "__main__":
    main()
