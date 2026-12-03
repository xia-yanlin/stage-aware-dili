from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
ANALYSES = REPO_ROOT / "revision_r1/analyses"
MODULE = ANALYSES / "02_endpoint_sensitivity"
RESULTS = MODULE / "results"
CONFIG = Path(__file__).with_name("spec.json")

import json
import numpy as np
import pandas as pd

WP = MODULE
SPEC = json.loads((CONFIG).read_text(encoding='utf-8-sig'))
BASE = REPO_ROOT/'02_REPRODUCIBILITY_PROJECT/work/cohort_812_264_full_feature_upgrade_v2/outputs'
OUT = RESULTS
ID = 'analysis_active_moiety_id'
NAMES = ['no','ambiguous','less','most']

def load(name):
    return pd.read_parquet(BASE/(name+'.parquet')).set_index(ID)

def probs(frame,prefix=''):
    return frame[[f'{prefix}probability_state_{i}' for i in range(3)]].to_numpy()

def gate():
    d=load('target_evaluated_predictions')
    y=d.state.to_numpy()
    p=probs(d,'raw_')
    rps=np.mean((p.cumsum(axis=1)[:,:2]-(y[:,None]<=np.arange(2)))**2)
    result={'rps':rps}
    for key,col in [('model','raw_probability_state_2'),('count','log_observed_dili'),('ic025','ic025')]:
        order=d[col].sort_values(ascending=False,kind='stable' if key=='model' else 'quicksort').index
        h=(d.loc[order,'state'].to_numpy()==2).cumsum()
        for k in (10,20,40):
            result[f'{key}_hits_{k}']=int(h[k-1])
        result[f'{key}_k50']=int(np.flatnonzero(h>=24)[0]+1)
    (OUT/'replication.json').write_text(json.dumps(result,indent=2))
    assert abs(rps-SPEC['checks'][0])<1e-9 and [result[k] for k in ('model_hits_10','model_hits_20','model_hits_40','model_k50','count_hits_40','count_k50','ic025_hits_40','ic025_k50')]==SPEC['checks'][1:],result
    print(result,flush=True)

if __name__=='__main__':
    gate()
