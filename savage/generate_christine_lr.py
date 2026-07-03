"""Run SAVAGE for Christine with the best logistic-regression pipeline."""
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from HPO_feb.savage.core import GeneratorConfig, main


if __name__ == "__main__":
    main(GeneratorConfig(
        dataset="christine",
        model="logreg",
        info_path=REPO_ROOT / "data/christine/info_lr.json",
        result_path=REPO_ROOT / "HPO_feb/results/christine_guideducb_summary_m140_lr.txt",
        output_path=REPO_ROOT / "data/christine/christine_missing_savage_lr.csv",
        budget=0.1,
    ))

