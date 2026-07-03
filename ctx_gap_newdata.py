"""Find non-DiffPrep, >=5k-row datasets where a no-poly/no-RTE pipeline beats
the ctxpipe-style pipeline (which appends RandomTreesEmbedding or
PolynomialFeatures) by >5% test accuracy with LogisticRegression.

One consistent sklearn harness: same split, same LogisticRegression, same
accuracy metric. The ONLY thing that varies is the preprocessing pipeline, so
the gap is attributable purely to RTE/poly hurting logreg.

ctx = best-on-VALIDATION of {minmax+RTE, minmax+RTE+varthresh, minmax+poly2}
      (ctxpipe always ends in MinMaxScaler then RTE or PolynomialFeatures)
alt = best-on-VALIDATION over scaling / pca / kbest pipelines (NO poly, NO RTE)
gap = alt_test - ctx_test   (we want > +0.05)
"""
import os, sys, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (StandardScaler, MinMaxScaler, RobustScaler,
                                    MaxAbsScaler, PowerTransformer, QuantileTransformer)
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomTreesEmbedding
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline as SkPipe
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.feature_selection import VarianceThreshold

DATA = "../data"
CAP = 8000  # subsample cap for compute (datasets are still >=5k by real size)

CANDS = sys.argv[1:] or [
 "creditcard","connect4","kdd_churn","kdd_churn_num","adult","electricity",
 "nomao","letter","gasdrift","phishing","pendigits","jm1","gesture_phase",
 "mc1","ringnorm","twonorm","wind","satellite_img","satimage","pc2",
 "phoneme","Satellite","churn",
]

def lr(): return LogisticRegression(max_iter=1000)

def ctx_pipes(d):
    base=[("imp",SimpleImputer(strategy="median"))]
    P={}
    P["minmax+RTE"]=SkPipe(base+[("s",MinMaxScaler()),
        ("rte",RandomTreesEmbedding(n_estimators=50,max_depth=5,random_state=42,n_jobs=-1)),
        ("clf",lr())])
    P["minmax+RTE+vt"]=SkPipe(base+[("s",MinMaxScaler()),
        ("rte",RandomTreesEmbedding(n_estimators=50,max_depth=5,random_state=42,n_jobs=-1)),
        ("vt",VarianceThreshold(0.0)),("clf",lr())])
    if d<=60:
        P["minmax+poly2"]=SkPipe(base+[("s",MinMaxScaler()),
            ("poly",PolynomialFeatures(2,include_bias=False)),("clf",lr())])
    return P

def alt_pipes(d):
    base=[("imp",SimpleImputer(strategy="median"))]
    P={}
    P["standard"]=SkPipe(base+[("s",StandardScaler()),("clf",lr())])
    P["robust"]  =SkPipe(base+[("s",RobustScaler()),("clf",lr())])
    P["minmax"]  =SkPipe(base+[("s",MinMaxScaler()),("clf",lr())])
    P["maxabs"]  =SkPipe(base+[("s",MaxAbsScaler()),("clf",lr())])
    P["power"]   =SkPipe(base+[("s",PowerTransformer()),("clf",lr())])
    P["quantile"]=SkPipe(base+[("s",QuantileTransformer(output_distribution="normal",random_state=42)),("clf",lr())])
    if d>=10:
        P["std+pca95"]=SkPipe(base+[("s",StandardScaler()),("pca",PCA(0.95,random_state=42)),("clf",lr())])
    for frac in (0.25,0.5,0.75):
        k=max(1,int(d*frac))
        if 1<k<d:
            P[f"std+kbest{int(frac*100)}"]=SkPipe(base+[("s",StandardScaler()),
                ("kb",SelectKBest(f_classif,k=k)),("clf",lr())])
    return P

def run(name):
    path=os.path.join(DATA,name,"data.csv")
    if not os.path.exists(path): return None
    df=pd.read_csv(path).dropna(axis=1,how="all")
    X=df.iloc[:,:-1]; y=df.iloc[:,-1]
    m=~y.isna(); X,y=X[m],y[m]
    n_full=len(X)
    if len(X)>CAP:
        Xs=X.sample(CAP,random_state=42); X,y=Xs,y.loc[Xs.index]
    X=pd.get_dummies(X,dummy_na=False).replace([np.inf,-np.inf],np.nan)
    Xv=X.values.astype(float); yv=pd.factorize(y)[0]; d=Xv.shape[1]
    # drop ultra-rare classes that break stratification
    vc=pd.Series(yv).value_counts()
    keep=vc[vc>=4].index
    mk=np.isin(yv,keep); Xv,yv=Xv[mk],yv[mk]
    strat=yv if len(np.unique(yv))>1 else None
    Xtr,Xte,ytr,yte=train_test_split(Xv,yv,test_size=0.2,random_state=42,stratify=strat)
    s2=ytr if len(np.unique(ytr))>1 else None
    Xtr,Xval,ytr,yval=train_test_split(Xtr,ytr,test_size=0.25,random_state=42,stratify=s2)
    def score(p):
        try:
            p.fit(Xtr,ytr)
            return accuracy_score(yval,p.predict(Xval)),accuracy_score(yte,p.predict(Xte))
        except Exception:
            return None,None
    def best(P):
        bn,bv,bt=None,-1,None
        for nm,pp in P.items():
            v,t=score(pp)
            if v is not None and v>bv: bn,bv,bt=nm,v,t
        return bn,bv,bt
    cn,cv,ct=best(ctx_pipes(d))
    an,av,at=best(alt_pipes(d))
    maj=pd.Series(yte).value_counts(normalize=True).iloc[0]
    return dict(name=name,n=n_full,d=d,nclass=len(np.unique(yv)),maj=maj,
                ctx=cn,ctx_test=ct,alt=an,alt_test=at)

res=[]
for nm in CANDS:
    try:
        r=run(nm)
    except Exception as e:
        print(f"{nm:18} ERROR {e}",flush=True); continue
    if not r or r["ctx_test"] is None or r["alt_test"] is None:
        print(f"{nm:18} skip/fail",flush=True); continue
    res.append(r)
    g=r["alt_test"]-r["ctx_test"]
    print(f"{r['name']:18} n={r['n']:6d} d={r['d']:4d} k={r['nclass']:2d} maj={r['maj']:.2f} | "
          f"ctx({r['ctx']:>13})={r['ctx_test']:.4f} | alt({r['alt']:>11})={r['alt_test']:.4f} | GAP={g:+.4f}",flush=True)

print("\n=== sorted by gap (alt - ctx, test acc) ===")
res.sort(key=lambda r:-(r["alt_test"]-r["ctx_test"]))
print(f"{'dataset':18} {'n':>6} {'d':>4} {'maj':>5} {'ctx':>7} {'alt':>7} {'gap':>7}  ctx_pipe / alt_pipe")
for r in res:
    print(f"{r['name']:18} {r['n']:6d} {r['d']:4d} {r['maj']:.2f} {r['ctx_test']:7.4f} {r['alt_test']:7.4f} "
          f"{r['alt_test']-r['ctx_test']:+7.4f}  {r['ctx']} / {r['alt']}")
