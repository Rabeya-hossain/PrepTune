"""Run model-specific SAVAGE generators over multiple budget ratios.

Examples:
    python HPO_feb/savage/run_budget_sweep.py --budgets 0.05 0.10 0.20
    python HPO_feb/savage/run_budget_sweep.py --datasets madelon --models lr rf --budgets 0.10 0.20
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SAVAGE_DIR = REPO_ROOT / "HPO_feb" / "savage"

SUPPORTED_DATASETS = ("madelon", "arrhytmia", "google")
SUPPORTED_MODELS = ("lr", "rf", "nn")


def budget_tag(budget: float) -> str:
    """Return a filesystem-safe ratio tag such as 0p05 or 0p2."""
    text = f"{budget:.12g}"
    return text.replace(".", "p")


def generator_path(dataset: str, model: str) -> Path:
    path = SAVAGE_DIR / f"generate_{dataset}_{model}.py"
    if not path.exists():
        raise FileNotFoundError(f"Generator not found: {path}")
    return path


def output_path(dataset: str, model: str, budget: float) -> Path:
    tag = budget_tag(budget)
    return (
        REPO_ROOT
        / "data"
        / dataset
        / f"{dataset}_missing_savage_{model}_budget_{tag}.csv"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate SAVAGE datasets for multiple datasets and budget ratios."
    )
    parser.add_argument(
        "--budgets",
        type=float,
        nargs="+",
        required=True,
        help="Budget ratios in (0, 1], for example: --budgets 0.05 0.1 0.2",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=SUPPORTED_DATASETS,
        default=list(SUPPORTED_DATASETS),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=SUPPORTED_MODELS,
        default=list(SUPPORTED_MODELS),
    )
    parser.add_argument(
        "--num-rounds",
        type=int,
        default=None,
        help="Override each generator's default number of SAVAGE rounds.",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=None,
        help="Override each generator's default number of trials.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate outputs that already exist.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue with later jobs if one generator fails.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without running SAVAGE.",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    invalid = [budget for budget in args.budgets if not 0 < budget <= 1]
    if invalid:
        parser.error(f"Budget ratios must be in (0, 1]. Invalid values: {invalid}")
    if args.num_rounds is not None and args.num_rounds < 1:
        parser.error("--num-rounds must be at least 1.")
    if args.n_trials is not None and args.n_trials < 1:
        parser.error("--n-trials must be at least 1.")
    return args


def main():
    args = parse_args()
    jobs = [
        (dataset, model, budget)
        for dataset in args.datasets
        for model in args.models
        for budget in args.budgets
    ]
    failures = []

    print(f"Planned SAVAGE jobs: {len(jobs)}")
    for job_number, (dataset, model, budget) in enumerate(jobs, start=1):
        output = output_path(dataset, model, budget)
        metadata = output.with_suffix(".metadata.json")
        label = f"[{job_number}/{len(jobs)}] {dataset}/{model}/budget={budget:g}"

        if output.exists() and metadata.exists() and not args.force:
            print(f"{label} -> skipped (output exists)")
            continue

        command = [
            sys.executable,
            str(generator_path(dataset, model)),
            "--budget",
            f"{budget:.12g}",
            "--output-path",
            str(output),
        ]
        if args.num_rounds is not None:
            command.extend(["--num-rounds", str(args.num_rounds)])
        if args.n_trials is not None:
            command.extend(["--n-trials", str(args.n_trials)])
        if args.quiet:
            command.append("--quiet")

        print(f"{label} -> {output.name}")
        if args.dry_run:
            print("  " + " ".join(command))
            continue

        try:
            subprocess.run(command, cwd=REPO_ROOT, check=True)
        except subprocess.CalledProcessError as exc:
            failures.append((dataset, model, budget, exc.returncode))
            print(f"{label} -> FAILED (exit code {exc.returncode})", file=sys.stderr)
            if not args.continue_on_error:
                raise SystemExit(exc.returncode) from exc

    if failures:
        print("\nFailed jobs:", file=sys.stderr)
        for dataset, model, budget, returncode in failures:
            print(
                f"  {dataset}/{model}/budget={budget:g}: exit {returncode}",
                file=sys.stderr,
            )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
