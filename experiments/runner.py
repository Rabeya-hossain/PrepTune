import warnings

# Apply warning filters as early as possible.
warnings.simplefilter("ignore")
warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

try:
    from sklearn.exceptions import ConvergenceWarning

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except Exception:
    pass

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


def run_pipeline_on_dataset(
    dataset, pipeline_spec, *, test_size=0.2, val_size=0.2, random_state=42
):
    """
    pipeline_spec can be:
    - list of tuples: [("imputation","mean"), ("scaler", None)]
    - list of dicts: [{"name":"kbins","param":5,"columns":[1,13]}]
    - path to .json or .yml/.yaml containing either form above
    """
    # pipeline_spec = _load_pipeline_spec(pipeline_spec)
    Xtr, Xval, Xte, ytr, yval, yte = load_and_prepare(
        dataset,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
    )
    pipe = build_pipeline(pipeline_spec, random_state=random_state)
    out = pipe.fit_transform(Xtr, ytr)
    if out is None:
        return None
    Xtr_t, ytr_t = out
    Xval_t = pipe.transform(Xval)
    Xte_t = pipe.transform(Xte)
    return Xtr_t, Xval_t, Xte_t, ytr_t, yval, yte

if __name__ == "__main__":
    # spec = [
    # ("imputation", "mean"),
    # ("scaler", None),
    # ]
    # results = run_pipeline_on_dataset(
    #     "../../data/student.csv", spec, test_size=0.25, random_state=1
    # )
    # print(results)


    from HPO_feb.search import (
        evaluate_point,
        make_transform_fn,
        run_initial_grid_search,
        run_ucb_search,
    )

    model_spec = {"name": "logreg", "params": {"max_iter": 3000}}
#     model_spec = {
#     "name": "diffprep_logreg",
#     "params": {
#         "epochs": 2000,
#         "lr": 1e-1,
#         "weight_decay": 0.0,
#         "batch_size": 512,
#         "device": "cpu",  # or "cuda"
#         "patience": 3,
#         "momentum": 0.9
#     }
# }




    import numpy as np
    from itertools import product

    imputation_vals = ["mean", "median", "mode", 5, 7, 9,20] 
    # imputation_vals = ["mean"]  # mean/median/mode or KNN k
    normalizers = [ "ZS","RS","MM","MA"]
    # normalizers = ["ZS"]  # ZS, RS, MM, MA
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
        ("quantile", 30),
        ("quantile", 10),
        ("quantile", 20),
        ("identity", None),   # keep identity as “no discretization”
    ]

    search_space = []
    for im, norm, oc, disc in product( imputation_vals, normalizers, outlier_methods, discretizers):
        pipeline = [
            ("imputation", im),
            ("cleaning_outliers", oc) if oc[0] != "identity" else ("identity", None),
            ("scaler", norm),
           
            ("discretizer", {"n_bins": disc[1], "strategy": disc[0]}) if disc[0] != "identity" else ("identity", None),
        ]
        search_space.append(pipeline)
    
    DATASET = [
            #    "../baselines/DiffPrep/data/abalone/data.csv",
               "../baselines/DiffPrep/data/obesity/data.csv",
            #    "../baselines/DiffPrep/data/ada_prior/data.csv",
            #    "../baselines/DiffPrep/data/house_prices/data.csv",
                # "../baselines/DiffPrep/data/pbcseq/data.csv",
                # "../baselines/DiffPrep/data/page-blocks/data.csv",
                "../baselines/DiffPrep/data/wall-robot-navigation/data.csv"
                # "../baselines/DiffPrep/data/eeg/data.csv",
                # "../baselines/DiffPrep/data/google/data.csv",
                # "../baselines/DiffPrep/data/microaggregation2/data.csv",
                # "../baselines/DiffPrep/data/mozilla4/data.csv",
                # "../baselines/DiffPrep/data/pol/data.csv"

               ]
    test_size = 0.2
    val_size = 0.2
    random_state = 42

    def _dataset_tag(path):
        p = Path(path)
        return p.parent.name if p.parent.name else p.stem

    for data in DATASET:
        tag = _dataset_tag(data)
        print(f"Running initial grid search on dataset: {data}")
        best_pt, best_acc, records, plot_info = run_initial_grid_search(
            data,
            search_space,
            model_spec,
            initial_sample=100,
            n_clusters=2,
            test_size=test_size,
            val_size=val_size,
            random_state=random_state,
            output_csv=f"plots/initial_sample_acc_{tag}.csv",
            plot_path=f"plots/initial_sample_clusters_{tag}.png",
            show_plot=False,
        )
        best_test = None
        valid = [r for r in records if r["valid"]]
        if valid:
            best = max(valid, key=lambda r: r["val_acc"])
            best_test = best["test_acc"]
        print(
            f"Initial sample best val acc: {best_acc:.4f} | "
            f"best test acc: {best_test:.4f}" if best_test is not None else
            f"Initial sample best val acc: {best_acc:.4f}"
        )

        print(f"Running UCB search on dataset: {data}")
        import time
        t0 = time.time()
        best_pt, best_acc, history = run_ucb_search(
            data,
            search_space,
            model_spec,
            budget=15,
            initial_sample=100,
            test_size=test_size,
            val_size=val_size,
            random_state=random_state,
        )
        dt = time.time() - t0
        print(f"UCB search time for {data}: {dt:.2f}s")
        print(best_pt, best_acc)

        Xtr, Xval, Xte, ytr, yval, yte = load_and_prepare(
            data,
            test_size=test_size,
            val_size=val_size,
            random_state=random_state,
        )
        transform_fn = make_transform_fn(Xtr, Xval, Xte, ytr, yval, yte)
        accs = evaluate_point(best_pt, transform_fn, model_spec)
        print(
            f"Best train acc: {accs['train_acc']:.4f} | "
            f"best val acc: {accs['val_acc']:.4f} | "
            f"test acc: {accs['test_acc']:.4f}"
        )
