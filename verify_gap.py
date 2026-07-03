"""Multi-seed verification of the >5% ctxpipe-RTE/poly gap on full data."""
import os, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (StandardScaler, MinMaxScaler, RobustScaler,
                                    PowerTransformer, QuantileTransformer)
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomTreesEmbedding
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline as SkPipe
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

DATA="../data"
def lr(): return LogisticRegression(max_iter=2000)

def load(name, cap=None, seed=0):
    df=pd.read_csv(os.path.join(DATA,name,"data.csv")).dropna(axis=1,how="all")
    X=df.iloc[:,:-1]; y=df.iloc[:,-1]; m=~y.isna(); X,y=X[m],y[m]
    if cap and len(X)>cap:
        Xs=X.sample(cap,random_state=seed); X,y=Xs,y.loc[Xs.index]
    X=pd.get_dummies(X,dummy_na=False).replace([np.inf,-np.inf],np.nan)
    return X.values.astype(float), pd.factorize(y)[0]

def ctx_pipes(d):
    b=[("imp",SimpleImputer(strategy="median"))]
    P={"minmax+RTE":SkPipe(b+[("s",MinMaxScaler()),("rte",RandomTreesEmbedding(n_estimators=50,max_depth=5,random_state=42,n_jobs=-1)),("clf",lr())]),
       "minmax+RTE+vt":SkPipe(b+[("s",MinMaxScaler()),("rte",RandomTreesEmbedding(n_estimators=50,max_depth=5,random_state=42,n_jobs=-1)),("vt",VarianceThreshold(0.0)),("clf",lr())])}
    if d<=60: P["minmax+poly2"]=SkPipe(b+[("s",MinMaxScaler()),("poly",PolynomialFeatures(2,include_bias=False)),("clf",lr())])
    return P

def alt_pipes(d):
    b=[("imp",SimpleImputer(strategy="median"))]
    P={"standard":SkPipe(b+[("s",StandardScaler()),("clf",lr())]),
       "robust":SkPipe(b+[("s",RobustScaler()),("clf",lr())]),
       "minmax":SkPipe(b+[("s",MinMaxScaler()),("clf",lr())]),
       "power":SkPipe(b+[("s",PowerTransformer()),("clf",lr())]),
       "quantile":SkPipe(b+[("s",QuantileTransformer(output_distribution="normal",random_state=42)),("clf",lr())])}
    if d>=10: P["std+pca95"]=SkPipe(b+[("s",StandardScaler()),("pca",PCA(0.95,random_state=42)),("clf",lr())])
    for f in (0.25,0.5,0.75):
        k=max(1,int(d*f))
        if 1<k<d: P[f"std+kbest{int(f*100)}"]=SkPipe(b+[("s",StandardScaler()),("kb",SelectKBest(f_classif,k=k)),("clf",lr())])
    return P

def evalseed(name, seed, cap):
    Xv,yv=load(name,cap,seed)
    d=Xv.shape[1]
    vc=pd.Series(yv).value_counts(); keep=vc[vc>=4].index; mk=np.isin(yv,keep); Xv,yv=Xv[mk],yv[mk]
    Xtr,Xte,ytr,yte=train_test_split(Xv,yv,test_size=0.2,random_state=seed,stratify=yv)
    Xtr,Xval,ytr,yval=train_test_split(Xtr,ytr,test_size=0.25,random_state=seed,stratify=ytr)
    def score(p):
        try: p.fit(Xtr,ytr); return accuracy_score(yval,p.predict(Xval)),accuracy_score(yte,p.predict(Xte))
        except Exception: return None,None
    def best(P):
        bn,bv,bt=None,-1,None
        for nm,pp in P.items():
            v,t=score(pp)
            if v is not None and v>bv: bn,bv,bt=nm,v,t
        return bn,bt
    cn,ct=best(ctx_pipes(d)); an,at=best(alt_pipes(d))
    return cn,ct,an,at

for name,cap in [("gasdrift",None),("adult",12000),("nomao",12000)]:
    print(f"\n### {name} (cap={cap}) ###")
    gaps=[]
    for seed in (0,1,2,42,7):
        cn,ct,an,at=evalseed(name,seed,cap)
        g=at-ct; gaps.append(g)
        print(f"  seed={seed:2d}  ctx({cn:>13})={ct:.4f}  alt({an:>11})={at:.4f}  gap={g:+.4f}")
    print(f"  MEAN gap = {np.mean(gaps):+.4f}  (min {min(gaps):+.4f}, max {max(gaps):+.4f})")
