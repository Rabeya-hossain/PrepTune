import json
import sys
from pathlib import Path

try:
    from HPO_feb.data import load_and_prepare
    from HPO_feb.pipeline import build_pipeline
except ModuleNotFoundError:
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    from HPO_feb.data import load_and_prepare  # type: ignore
    from HPO_feb.pipeline import build_pipeline  # type: ignore


def _load_pipeline_spec(spec):
    """
    Accepts:
    - list (already a spec)
    - path to JSON/YAML file containing the spec
    """
    if isinstance(spec, (list, tuple)):
        return list(spec)

    path = Path(spec)
    if not path.exists():
        raise FileNotFoundError(f"Pipeline spec file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        return json.loads(path.read_text())
    if suffix in {".yml", ".yaml"}:
        try:
            import yaml
        except Exception as exc:
            raise RuntimeError(
                "YAML spec requested but PyYAML is not installed."
            ) from exc
        return yaml.safe_load(path.read_text())

    raise ValueError(f"Unsupported spec format: {suffix}")


def run_pipeline_on_dataset(dataset, pipeline_spec, *, test_size=0.2, random_state=42):
    """
    pipeline_spec can be:
    - list of tuples: [("imputation","mean"), ("scaler", None)]
    - list of dicts: [{"name":"kbins","param":5,"columns":[1,13]}]
    - path to .json or .yml/.yaml containing either form above
    """
    # pipeline_spec = _load_pipeline_spec(pipeline_spec)
    Xtr, Xte, ytr, yte = load_and_prepare(
        dataset, test_size=test_size, random_state=random_state
    )
    pipe = build_pipeline(pipeline_spec, random_state=random_state)
    return pipe.apply(Xtr, Xte, ytr, yte)

if __name__ == "__main__":
    # spec = [
    # ("imputation", "mean"),
    # ("scaler", None),
    # ]
    # results = run_pipeline_on_dataset(
    #     "../../data/student.csv", spec, test_size=0.25, random_state=1
    # )
    # print(results)


    from HPO_feb.search import run_ucb_search

    model_spec = {"name": "logreg", "params": {"max_iter": 3000}}

    import numpy as np
    from itertools import product

    imputation_vals = ["mean", "median", "mode", 5, 7, 9]   # mean/median/mode or KNN k
    normalizers = ["ZS", "MM", "MA", "RS"]
    outlier_methods = [
        ("ZS", 4),
        ("ZS", 3),
        ("ZS", 2),
        ("MAD", 3),
        ("MAD", 2.5),
        ("MAD", 2),
        ("IQR", 2),
        ("IQR", 1.5),
        ("IQR", 1),
        ("identity", None),   # keep identity as “no cleaning”
    ]
    discretizers = [
        ("uniform", 5),
        ("uniform", 10),
        ("uniform", 20),
        ("quantile", 5),
        ("quantile", 10),
        ("quantile", 20),
        ("identity", None),   # keep identity as “no discretization”
    ]

    search_space = []
    for im, norm, oc, disc in product(imputation_vals, normalizers, outlier_methods, discretizers):
        pipeline = [
            ("imputation", im),
            ("scaler", norm),
            ("cleaning_outliers", oc) if oc[0] != "identity" else ("identity", None),
            ("discretizer", {"n_bins": disc[1], "strategy": disc[0]}) if disc[0] != "identity" else ("identity", None),
        ]
        search_space.append(pipeline)
    
    DATASET = ["../baselines/DiffPrep/data/abalone/data.csv",
               "../baselines/DiffPrep/data/obesity/data.csv",
               "../baselines/DiffPrep/data/ada_prior/data.csv",
               "../baselines/DiffPrep/data/house_prices/data.csv",
                "../baselines/DiffPrep/data/pbcseq/data.csv",
                "../baselines/DiffPrep/data/wall_robot_nav/data.csv"
               ]
    for data in DATASET:
        print(f"Running UCB search on dataset: {data}")
        best_pt, best_acc, history = run_ucb_search(
            data,
            search_space,
            model_spec,
            budget=10,
            initial_sample=100,
        )
        print(best_pt, best_acc)
