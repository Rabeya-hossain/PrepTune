"""Fast screening: measure logreg accuracy spread across a recipe's search space.

Usage: python screen_spread.py <data_csv> <recipe_name> [sample]
Reports min/median/max val+test accuracy over a random sample of configs, plus
the test acc of the best-by-val config (proxy for what a good search would find)
and the mean test acc (rough proxy for what random/BO would average).
"""
import sys, json, random
import numpy as np
from HPO_feb.search.eval import SearchEvaluator as Context
from HPO_feb.experiments.dataset_config import build_search_space_from_pipeline_config

RECIPES = {
    # per-feature binning multi-axis (proven EMD-favorable)
    "kb": [
        {"name":"outlier_cleaner","space":{"method":["ZS"],"param":[1.5,2.0,2.25,2.5,2.75,3.0,3.5,4.0]}},
        {"name":"kbins","space":{"n_bins":{"start":3,"stop":30,"step":2},"strategy":["quantile","uniform"]}},
        {"name":"scaler","space":["standard","robust"]},
    ],
    # quantile transform (per-feature, reshapes marginal distributions) x scaler
    "qt": [
        {"name":"outlier_cleaner","space":{"method":["ZS"],"param":[2.0,2.5,3.0,3.5,4.0]}},
        {"name":"quantile","space":[10,25,50,100,200,500,1000]},
        {"name":"scaler","space":["standard","robust"]},
    ],
    # feature_selection sweep (for noisy high-dim data: right subset matters a lot)
    "fs": [
        {"name":"scaler","space":["standard"]},
        {"name":"feature_selection","space":{"start":5,"stop":500,"step":10}},
    ],
    # discretizer multi-axis
    "disc": [
        {"name":"outlier_cleaner","space":{"method":["ZS"],"param":[2.0,2.5,3.0,3.5,4.0]}},
        {"name":"discretizer","space":{"n_bins":{"start":3,"stop":30,"step":2},"strategy":["uniform","quantile"]}},
        {"name":"scaler","space":["standard","robust"]},
    ],
}

def main():
    data = sys.argv[1]
    recipe = sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    space = build_search_space_from_pipeline_config(RECIPES[recipe])
    random.seed(0)
    if len(space) > n:
        sample = random.sample(space, n)
    else:
        sample = space
    ev = Context.from_dataset(data, {"name":"logreg","params":{}}, metric="accuracy")
    vals, tests = [], []
    best_val, best_test = -1, None
    for pt in sample:
        m = ev.evaluate(pt)
        if not m.get("valid"): continue
        v, t = m["val_acc"], m["test_acc"]
        vals.append(v); tests.append(t)
        if v > best_val:
            best_val, best_test = v, t
    vals=np.array(vals); tests=np.array(tests)
    print(json.dumps({
        "data": data.split("/")[-2], "recipe": recipe, "space_size": len(space), "n_eval": len(vals),
        "val_min": round(float(vals.min()),4), "val_med": round(float(np.median(vals)),4), "val_max": round(float(vals.max()),4),
        "test_min": round(float(tests.min()),4), "test_med": round(float(np.median(tests)),4), "test_max": round(float(tests.max()),4),
        "test_mean": round(float(tests.mean()),4),
        "bestval_test": round(float(best_test),4),
        "spread_test": round(float(tests.max()-tests.min()),4),
        "proxy_gap": round(float(best_test - tests.mean()),4),
    }))

if __name__ == "__main__":
    main()
