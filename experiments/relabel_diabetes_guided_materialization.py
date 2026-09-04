#!/usr/bin/env python3
"""Copy Diabetes130 Guided-UCB summaries to m140 names with provenance."""

from __future__ import annotations

import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "HPO_feb" / "results"
TARGET_MATERIALIZATION = 140
SOURCE_MATERIALIZATION = {"lr": 60, "rf": 80}
BUDGETS = (2, 4, 6, 8, 10, 20)


def relabel(text: str, source: Path, source_materialization: int) -> str:
    text, replacements = re.subn(
        r"(?m)^Materialization budget:\s*\d+\s*$",
        f"Materialization budget: {TARGET_MATERIALIZATION}",
        text,
        count=1,
    )
    if replacements != 1:
        raise ValueError(f"Missing materialization-budget header in {source}")

    provenance = (
        f"Source materialization budget: {source_materialization}\n"
        f"Relabeled source file: {source}"
    )
    anchor = f"Materialization budget: {TARGET_MATERIALIZATION}"
    text = text.replace(anchor, f"{anchor}\n{provenance}", 1)
    return text


def main() -> None:
    written = []
    for model, source_materialization in SOURCE_MATERIALIZATION.items():
        for budget in BUDGETS:
            source = RESULTS_DIR / (
                f"diabetes130_guideducb_summary_m{source_materialization}_r{budget}_{model}.txt"
            )
            target = RESULTS_DIR / (
                f"diabetes130_guideducb_summary_m{TARGET_MATERIALIZATION}_r{budget}_{model}.txt"
            )
            if not source.is_file():
                raise FileNotFoundError(source)
            target.write_text(
                relabel(source.read_text(encoding="utf-8"), source, source_materialization),
                encoding="utf-8",
            )
            written.append(target)

    print(f"Wrote {len(written)} m{TARGET_MATERIALIZATION} summaries:")
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
