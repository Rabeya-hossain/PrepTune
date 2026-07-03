import warnings, json, os, subprocess, re, sys
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.datasets import fetch_openml
from collections import Counter

ROOT = "/uufs/chpc.utah.edu/common/home/u1591808/Documents/HPO/data"
HPO  = "/uufs/chpc.utah.edu/common/home/u1591808/Documents/HPO/HPO_feb"

def R_binxl():
    return [{"name":"outlier_cleaner","space":{"method":["ZS"],"param":[1.5,2.0,2.25,2.5,2.75,3.0,3.5,4.0]}},
            {"name":"kbins","space":{"n_bins":{"start":2,"stop":30,"step":1},"strategy":["quantile","uniform"]}},
            {"name":"scaler","space":["standard","robust"]}]
def R_binbig():
    return [{"name":"outlier_cleaner","space":{"method":["ZS"],"param":[1.5,2.0,2.25,2.5,3.0,4.0]}},
            {"name":"kbins","space":{"n_bins":{"start":2,"stop":30,"step":2},"strategy":["quantile","uniform"]}},
            {"name":"scaler","space":["standard","robust"]}]
def R_pcaxl(maxd):
    comps=[c for c in [2,3,4,5,6,8,10,13,16,20,25,32,40,50,64,80,100,128,160,200,260,340,440,580,760] if c<maxd]
    return [{"name":"outlier_cleaner","space":{"method":["ZS"],"param":[2.0,2.5,3.0,4.0]}},
            {"name":"scaler","space":["standard","robust"]},
            {"name":"pca","space":comps}]
def R_quantxl():
    return [{"name":"outlier_cleaner","space":{"method":["ZS"],"param":[1.5,2.0,2.5,3.0,3.5,4.0]}},
            {"name":"quantile","space":{"start":3,"stop":30,"step":1}},
            {"name":"scaler","space":["standard","robust"]}]
def R_zsxl():
    return [{"name":"outlier_cleaner","space":{"method":["ZS","IQR"],"param":[1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0]}},
            {"name":"kbins","space":{"n_bins":{"start":3,"stop":27,"step":2},"strategy":["quantile","uniform"]}},
            {"name":"scaler","space":["standard","robust"]}]

def fetch_save(name, oml):
    try: d=fetch_openml(name=oml,as_frame=True)
    except Exception as e: print(f"{name}: FETCH FAIL {str(e)[:50]}",flush=True); return None
    X=d.data.select_dtypes(include=[np.number]).replace([np.inf,-np.inf],np.nan).dropna(axis=1,how="all")
    df=X.copy(); df["target"]=np.asarray(d.target); df=df[~pd.isna(df["target"])]
    cnt=Counter(df["target"]); df=df[df["target"].isin({k for k,v in cnt.items() if v>=10})].reset_index(drop=True)
    o=os.path.join(ROOT,name); os.makedirs(o,exist_ok=True); df.to_csv(os.path.join(o,"data.csv"),index=False)
    c=Counter(df["target"]);cc=sorted(c.values(),reverse=True)
    return df.shape, len(c), cc[0]/cc[-1], X.shape[1]

def run(name, metric, pipeline):
    info={"name":name,"dataset":f"data/{name}/data.csv","label":"target","model":"logreg",
      "metric":metric,"split":{"test_size":0.2,"val_size":0.2,"cat_imputation":"mode"},"pipeline":pipeline}
    json.dump(info,open(os.path.join(ROOT,name,"info.json"),"w"),indent=2)
    for m in ["guided_ucb","bo"]:
        cmd=[sys.executable,"experiments/runner.py","--dataset",name,"--method",m]
        if m=="bo": cmd+=["--bo-runs","10"]
        subprocess.run(cmd,cwd=HPO,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    def g(f,pat):
        try: return float(re.search(pat,open(f).read()).group(1))
        except Exception: return float("nan")
    pm=metric[0]
    u=g(os.path.join(HPO,f"results/{name}_guideducb_summary.txt"), rf"Best test score \({pm}\): ([0-9.]+)")
    b=g(os.path.join(HPO,f"results/{name}_bo_summary.txt"), rf"Average test score \({pm}\): ([0-9.]+)")
    return u,b,pm

# (canonical_name, openml_name, recipe_fn_or_None_for_pca)
CANDS = [
    ("christine","christine",R_binxl),    # high-dim balanced (philippine-like)
    ("speech","Speech",R_binxl),          # high-dim signal
    ("pc2","pc2",R_binxl),                # extreme-imbalance defect
    ("ilpd","ilpd",R_binxl),              # medical liver
    ("musk","musk",R_binxl),              # chemistry 166 feat
    ("spectrometer","spectrometer",R_binxl), # spectro multiclass->?
    ("nomao","nomao",R_binbig),           # large web/dedup
    ("adabig","ada",R_binxl),             # marketing/census
]
results=[]
for name,oml,rfn in CANDS:
    meta=fetch_save(name,oml)
    if meta is None: continue
    shp,nc,imb,dorig=meta
    pipe = R_pcaxl(dorig) if rfn is None else rfn()
    u,b,pm=run(name,["auc","accuracy"],pipe)
    print(f"{name:14s} n={shp[0]:6d} d={shp[1]-1:4d} k={nc} imb={imb:5.1f} | {pm}: UCB={u:.4f} BO={b:.4f} gap={u-b:+.4f}",flush=True)
    results.append((name,u-b,u,b))
print("---- ranked ----",flush=True)
for name,gap,u,b in sorted(results,key=lambda x:-x[1]):
    print(f"{name:14s} gap={gap:+.4f} (UCB={u:.4f} BO={b:.4f})",flush=True)
print("EXPLOREDONE",flush=True)
