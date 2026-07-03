"""Batch screen: rank datasets by logreg ACCURACY spread across data-prep params.

For each (dataset, recipe) prints a JSON line with spread + proxy_gap, robust to errors.
proxy_gap = (test acc of best-by-val config) - (mean test acc over sample).
A big proxy_gap means a guided search that lands on the best-by-val region beats
broad/random sampling -> the regime where guided-UCB can beat budget-limited BO.
"""
import sys, json, random, warnings
warnings.filterwarnings("ignore")
import numpy as np
from HPO_feb.search.eval import SearchEvaluator
from HPO_feb.experiments.dataset_config import build_search_space_from_pipeline_config

RECIPES = {
    "kb": [
        {"name":"outlier_cleaner","space":{"method":["ZS"],"param":[1.5,2.0,2.5,3.0,3.5,4.0]}},
        {"name":"kbins","space":{"n_bins":{"start":3,"stop":30,"step":2},"strategy":["quantile","uniform"]}},
        {"name":"scaler","space":["standard","robust"]},
    ],
    "qt": [
        {"name":"outlier_cleaner","space":{"method":["ZS"],"param":[2.0,2.5,3.0,3.5,4.0]}},
        {"name":"quantile","space":[10,25,50,100,200,500,1000]},
        {"name":"scaler","space":["standard","robust"]},
    ],
    "fs": [
        {"name":"scaler","space":["standard"]},
        {"name":"feature_selection","space":{"start":2,"stop":600,"step":4}},
    ],
}

def screen(data, recipe, n, max_rows=None):
    space = build_search_space_from_pipeline_config(RECIPES[recipe])
    random.seed(0)
    sample = random.sample(space, n) if len(space) > n else space
    ev = SearchEvaluator.from_dataset("data/%s/data.csv" % data, {"name":"logreg","params":{}}, metric="accuracy")
    if max_rows and ev.Xtr_raw.shape[0] > max_rows:
        idx = np.random.RandomState(0).choice(ev.Xtr_raw.shape[0], max_rows, replace=False)
        ev.set_data(ev.Xtr_raw[idx], ev.Xval_raw, ev.Xte_raw, np.asarray(ev.ytr_raw)[idx], ev.yval_raw, ev.yte_raw)
    vals, tests = [], []
    bv, bt = -1, None
    for pt in sample:
        try:
            m = ev.evaluate(pt)
        except Exception:
            continue
        if not m.get("valid"): continue
        v, t = m["val_acc"], m["test_acc"]
        vals.append(v); tests.append(t)
        if v > bv: bv, bt = v, t
    if not vals: return None
    vals=np.array(vals); tests=np.array(tests)
    return {"data":data,"recipe":recipe,"space":len(space),"n":len(vals),
            "test_min":round(float(tests.min()),4),"test_max":round(float(tests.max()),4),
            "test_mean":round(float(tests.mean()),4),"bestval_test":round(float(bt),4),
            "spread":round(float(tests.max()-tests.min()),4),
            "proxy_gap":round(float(bt-tests.mean()),4)}

if __name__ == "__main__":
    # plan: list of "data:recipe:n[:maxrows]"
    for spec in sys.argv[1:]:
        parts = spec.split(":")
        data, recipe = parts[0], parts[1]
        n = int(parts[2]) if len(parts) > 2 else 20
        mr = int(parts[3]) if len(parts) > 3 else None
        try:
            r = screen(data, recipe, n, mr)
            if r: print(json.dumps(r), flush=True)
            else: print(json.dumps({"data":data,"recipe":recipe,"err":"no valid"}), flush=True)
        except Exception as e:
            print(json.dumps({"data":data,"recipe":recipe,"err":str(e)[:80]}), flush=True)
