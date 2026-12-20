from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
ANALYSES = REPO_ROOT / "revision_r1/analyses"
MODULE = ANALYSES / "03_ablation_circularity"
RESULTS = MODULE / "results"
CONFIG = Path(__file__).with_name("spec.json")
FROZEN_DATA = REPO_ROOT / "data/modeling_outputs"

import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm

WP=MODULE
SPEC=json.loads((CONFIG).read_text(encoding='utf-8'))
DATA=FROZEN_DATA; REPO=REPO_ROOT; OUT=RESULTS
ID='analysis_active_moiety_id'
PC=[f'probability_state_{i}' for i in range(3)]

def savejson(obj,name):
    def convert(value):
        if isinstance(value,np.generic):return value.item()
        if isinstance(value,np.ndarray):return value.tolist()
        if isinstance(value,Path):return str(value)
        raise TypeError(f'Unsupported JSON value: {type(value).__name__}')
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=convert),encoding='utf-8')

def align(df, ids):
    assert not df[ID].duplicated().any()
    return df.set_index(ID).loc[ids].reset_index()

def rank_metrics(y,score,raw=False):
    order=pd.Series(score).sort_values(ascending=False).index.to_numpy() if raw else np.argsort(-score,kind='stable')
    hits=np.cumsum(y[order]==2); pos=(y==2).sum()
    d={}
    for k in (10,20,40):
        n=min(k,len(y)); h=hits[n-1]
        d.update({f'hits{k}':float(h),f'precision{k}':float(h/n),f'recall{k}':float(h/pos) if pos else np.nan})
    d['k50']=float(np.flatnonzero(hits>=np.ceil(pos*.5))[0]+1) if pos else np.nan
    return d

def auc_ap(y,score):
    pos=y.sum(); neg=len(y)-pos
    if not pos or not neg:return np.nan,np.nan
    auc=(rankdata(score)[y==1].sum()-pos*(pos+1)/2)/(pos*neg)
    ix=np.argsort(-score,kind='stable'); s=score[ix]; yy=y[ix]
    ends=np.r_[np.flatnonzero(np.diff(s)),len(s)-1]
    tp=np.cumsum(yy)[ends]; prec=tp/(ends+1)
    ap=np.sum(np.diff(np.r_[0,tp])*prec)/pos
    return float(auc),float(ap)

def ece(y,p):
    bins=np.minimum((p*10).astype(int),9); ans=0.
    for k in range(10):
        m=bins==k
        if m.any():ans+=m.mean()*abs(y[m].mean()-p[m].mean())
    return float(ans)

def performance(y,p,rawscore=None):
    d={'rps':float(np.mean((np.cumsum(p,axis=1)[:,:2]-(y[:,None]<=np.arange(2)))**2))}
    anyp=p[:,1:].sum(axis=1); cond=p[:,2]/np.maximum(anyp,1e-15); m=y>=1
    for task,yy,score in [('any',(y>=1).astype(int),anyp if rawscore is None else rawscore),('conditional',(y[m]==2).astype(int),cond[m] if rawscore is None else rawscore[m])]:
        d[task+'_auc'],d[task+'_ap']=auc_ap(yy,score)
        if rawscore is None:d[task+'_ece']=ece(yy,score)
    return d

def delong(y,a,b):
    pos=y==1; neg=~pos
    va=[];vb=[];au=[]
    for s in (a,b):
        kernel=(s[pos,None]>s[None,neg]).astype(float)+.5*(s[pos,None]==s[None,neg])
        va.append(kernel.mean(axis=1));vb.append(kernel.mean(axis=0));au.append(kernel.mean())
    covariance=np.cov(va,ddof=1)/pos.sum()+np.cov(vb,ddof=1)/neg.sum()
    var=float(covariance[0,0]+covariance[1,1]-2*covariance[0,1]); diff=au[0]-au[1]
    return float(2*norm.sf(abs(diff)/np.sqrt(var))) if var>0 else (1. if abs(diff)<1e-14 else 0.)

def strata_draws(y,n):
    rng=np.random.default_rng(SPEC['bootstrap']['seed']);groups=[np.flatnonzero(y==k) for k in np.unique(y)]
    for _ in range(n):yield np.sort(np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]))
