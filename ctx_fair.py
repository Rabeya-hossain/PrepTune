"""FAIR head-to-head: reconstruct ctxpipe's ACTUAL chosen pipeline (from
pipelines.tsv) per dataset, vs a no-RTE/no-poly alternative portfolio, in one
consistent sklearn harness (same split, same LogisticRegression, same metric).
Multi-seed. Goal: non-DiffPrep, >=5k-row datasets where alt beats ctx by >5%.
"""
import os, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (StandardScaler, MinMaxScaler, RobustScaler,
                                    MaxAbsScaler, PowerTransformer, QuantileTransformer)
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomTreesEmbedding
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline as SkPipe
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

DATA="../data"; CAP=8000
def lr(): return LogisticRegression(max_iter=2000)

# ctxpipe's actual chosen transform tokens (order matters), from pipelines.tsv
CTX={
 "nomao":(["PowerTransformer","PCA_AUTO"],0.9414),
 "gasdrift":(["PowerTransformer","PCA_AUTO"],0.9914),
 "letter":(["MinMaxScaler","RandomTreesEmbedding","VarianceThreshold"],0.9158),
 "pendigits":(["MaxAbsScaler","RandomTreesEmbedding","VarianceThreshold"],0.9936),
 "churn":(["RobustScaler","RandomTreesEmbedding","VarianceThreshold"],0.9030),
 "electricity":(["VarianceThreshold","MinMaxScaler","RandomTreesEmbedding"],0.8100),
 "mc1":(["MinMaxScaler","RandomTreesEmbedding"],0.9968),
 "phishing":(["RandomTreesEmbedding","PowerTransformer"],0.9629),
 "wind":(["MinMaxScaler","RandomTreesEmbedding","VarianceThreshold"],0.8532),
 "adult":(["MinMaxScaler","RandomTreesEmbedding"],0.8559),
 "satimage":(["MinMaxScaler","RandomTreesEmbedding"],0.8989),
 "gesture_phase":(["VarianceThreshold","PowerTransformer","RandomTreesEmbedding"],0.5347),
 "jm1":(["MaxAbsScaler","RandomTreesEmbedding"],0.8186),
 "kdd_churn":(["VarianceThreshold","PowerTransformer","RandomTreesEmbedding"],0.5820),
 "pc2":(["MinMaxScaler","RandomTreesEmbedding"],0.9955),
 "phoneme":(["VarianceThreshold","PowerTransformer","PolynomialFeatures"],0.8150),
 "ringnorm":(["RobustScaler","RandomTreesEmbedding","VarianceThreshold"],0.9649),
 "satellite_img":(["MinMaxScaler","RandomTreesEmbedding"],0.9005),
 "twonorm":(["VarianceThreshold","PowerTransformer","RandomTreesEmbedding"],0.9703),
}

def step(tok):
    return {
     "MinMaxScaler":MinMaxScaler(),"RobustScaler":RobustScaler(),"MaxAbsScaler":MaxAbsScaler(),
     "StandardScaler":StandardScaler(),"PowerTransformer":PowerTransformer(method="yeo-johnson",standardize=True),
     "QuantileTransformer":QuantileTransformer(output_distribution="normal",random_state=42),
     "RandomTreesEmbedding":RandomTreesEmbedding(n_estimators=50,max_depth=5,random_state=42,n_jobs=-1),
     "VarianceThreshold":VarianceThreshold(0.0),"PCA_AUTO":PCA(0.95,random_state=42),
     "PolynomialFeatures":PolynomialFeatures(2,include_bias=False),
    }.get(tok,None)

def build_ctx(tokens):
    s=[("imp",SimpleImputer(strategy="median"))]
    for i,t in enumerate(tokens):
        st=step(t)
        if st is not None: s.append((f"{t}{i}",st))
    s.append(("clf",lr())); return SkPipe(s)

def alt_pipes(d):
    b=[("imp",SimpleImputer(strategy="median"))]
    P={"standard":SkPipe(b+[("s",StandardScaler()),("clf",lr())]),
       "robust":SkPipe(b+[("s",RobustScaler()),("clf",lr())]),
       "minmax":SkPipe(b+[("s",MinMaxScaler()),("clf",lr())]),
       "maxabs":SkPipe(b+[("s",MaxAbsScaler()),("clf",lr())]),
       "power":SkPipe(b+[("s",PowerTransformer()),("clf",lr())]),
       "quantile":SkPipe(b+[("s",QuantileTransformer(output_distribution="normal",random_state=42)),("clf",lr())])}
    if d>=10: P["std+pca95"]=SkPipe(b+[("s",StandardScaler()),("pca",PCA(0.95,random_state=42)),("clf",lr())])
    for f in (0.25,0.5,0.75):
        k=max(1,int(d*f))
        if 1<k<d: P[f"std+kbest{int(f*100)}"]=SkPipe(b+[("s",StandardScaler()),("kb",SelectKBest(f_classif,k=k)),("clf",lr())])
    return P

def load(name,seed):
    df=pd.read_csv(os.path.join(DATA,name,"data.csv")).dropna(axis=1,how="all")
    X=df.iloc[:,:-1]; y=df.iloc[:,-1]; m=~y.isna(); X,y=X[m],y[m]
    if len(X)>CAP: Xs=X.sample(CAP,random_state=seed); X,y=Xs,y.loc[Xs.index]
    X=pd.get_dummies(X,dummy_na=False).replace([np.inf,-np.inf],np.nan)
    return X.values.astype(float), pd.factorize(y)[0]

def evalseed(name,seed):
    Xv,yv=load(name,seed); d=Xv.shape[1]
    vc=pd.Series(yv).value_counts(); keep=vc[vc>=4].index; mk=np.isin(yv,keep); Xv,yv=Xv[mk],yv[mk]
    Xtr,Xte,ytr,yte=train_test_split(Xv,yv,test_size=0.2,random_state=seed,stratify=yv)
    Xtr,Xval,ytr,yval=train_test_split(Xtr,ytr,test_size=0.25,random_state=seed,stratify=ytr)
    def sc(p):
        try: p.fit(Xtr,ytr); return accuracy_score(yval,p.predict(Xval)),accuracy_score(yte,p.predict(Xte))
        except Exception: return None,None
    cv,ct=sc(build_ctx(CTX[name][0]))
    bn,bv,bt=None,-1,None
    for nm,pp in alt_pipes(d).items():
        v,t=sc(pp)
        if v is not None and v>bv: bn,bv,bt=nm,v,t
    maj=pd.Series(yte).value_counts(normalize=True).iloc[0]
    return ct,bn,bt,maj,d

import sys
names=sys.argv[1:] or list(CTX)
rows=[]
for name in names:
    cts=[];bts=[];alts=[];maj=d=None
    for seed in (0,1,2,42,7):
        try:
            ct,bn,bt,mj,dd=evalseed(name,seed)
        except Exception as e:
            print(f"{name:16} seed{seed} ERR {e}",flush=True); continue
        if ct is None or bt is None: continue
        cts.append(ct);bts.append(bt);alts.append(bn);maj=mj;d=dd
    if not cts: print(f"{name:16} FAIL",flush=True); continue
    mc=np.mean(cts);mb=np.mean(bts);g=mb-mc
    from collections import Counter
    altname=Counter(alts).most_common(1)[0][0]
    ctxrep=CTX[name][1]
    rows.append((name,d,maj,mc,mb,g,altname,ctxrep))
    print(f"{name:16} d={d:4d} maj={maj:.2f} | ctx_reconstr={mc:.4f} (ctx_reported={ctxrep:.4f}) | "
          f"best_alt({altname:>11})={mb:.4f} | GAP={g:+.4f}",flush=True)

print("\n=== sorted by gap (alt - ctx_reconstructed, mean of 5 seeds) ===")
rows.sort(key=lambda r:-r[5])
print(f"{'dataset':16} {'d':>4} {'maj':>5} {'ctx':>7} {'ctxRep':>7} {'alt':>7} {'gap':>7}  alt_pipe")
for name,d,maj,mc,mb,g,altname,ctxrep in rows:
    print(f"{name:16} {d:4d} {maj:.2f} {mc:7.4f} {ctxrep:7.4f} {mb:7.4f} {g:+7.4f}  {altname}")
