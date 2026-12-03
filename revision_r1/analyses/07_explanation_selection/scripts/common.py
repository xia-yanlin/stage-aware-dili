from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
ANALYSES = REPO_ROOT / "revision_r1/analyses"
MODULE = ANALYSES / "07_explanation_selection"
RESULTS = MODULE / "results"
CONFIG = Path(__file__).with_name("spec.json")
FROZEN_DATA = REPO_ROOT / "02_REPRODUCIBILITY_PROJECT/work/cohort_812_264_full_feature_upgrade_v2/outputs"

import json
import numpy as np
import pandas as pd
W=MODULE
O=RESULTS
S=json.loads((CONFIG).read_text(encoding='utf-8'))
D=FROZEN_DATA; R=REPO_ROOT
ID='analysis_active_moiety_id'
COLS=S['features']
def savej(x,name):
 (O/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def read(name): return pd.read_parquet(D/name)
def probs(df,pre=''): return df[[pre+f'probability_state_{i}' for i in range(3)]].to_numpy(float)
def losses(y,p): return ((np.cumsum(p,axis=1)[:,:2]-(y[:,None]<=np.arange(2)))**2).mean(axis=1)
def review(y,score,ids):
 order=np.lexsort((ids,-score)); h=np.cumsum(y[order]==2)
 return {**{f'hits_{k}':int(h[k-1]) for k in [10,20,40]},'k50':int(np.flatnonzero(h>=np.ceil((y==2).sum()/2))[0]+1)}
def require_gate():
 assert json.loads((O/'reproduction.json').read_text())['passed']
def gate():
 d=read('target_evaluated_predictions.parquet');y=d.state.to_numpy(int); ids=d[ID].to_numpy(str)
 p=probs(d,'raw_');r=float(losses(y,p).mean()); rows=[]
 for name,score in [('locked',p[:,2]),('case_count',d.log_observed_dili.to_numpy()),('IC025',d.ic025.to_numpy())]:
  rows.append({'model':name,**review(y,score,ids)})
 passed=abs(r-S['gate']['rps'])<=1e-9 and list(rows[0].values())[1:]==[9,16,27,35] and rows[1]['hits_40']==25 and rows[1]['k50']==37 and rows[2]['hits_40']==12 and rows[2]['k50']==82
 result={'passed':passed,'rps':r,'expected_rps':S['gate']['rps'],'absolute_difference':abs(r-S['gate']['rps']),'target_n':len(y),'state2_n':int(sum(y==2)),'review':rows,'ranking_rule':S['ranking']}
 savej(result,'reproduction.json'); print(json.dumps(result,indent=2))
 if not passed:
  raise SystemExit(1)
if __name__=='__main__': gate()
