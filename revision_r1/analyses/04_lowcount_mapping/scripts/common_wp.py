from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
ANALYSES = REPO_ROOT / "revision_r1/analyses"
MODULE = ANALYSES / "04_lowcount_mapping"
RESULTS = MODULE / "results"
import sys
sys.path.insert(0, str(REPO_ROOT / "revision_r1"))
from raw_inputs import raw_data_dir

import json
import numpy as np
import pandas as pd

WP = MODULE
OUT = RESULTS

REPO = REPO_ROOT
WORK = REPO / '02_REPRODUCIBILITY_PROJECT/work'
MAIN = WORK / 'cohort_812_264_full_feature_upgrade_v2'
FROZEN = MAIN / 'outputs'
LEGACY = WORK / 'report_only_cohort_rebuild_v1'
ID = 'analysis_active_moiety_id'

def target():
    base = pd.read_parquet(FROZEN/'pv_univariate_target_predictions.parquet')
    ref = pd.read_parquet(FROZEN/'target_feature_matrix.parquet').set_index(ID).sort_index()
    model = pd.read_parquet(FROZEN/'target_evaluated_predictions.parquet').set_index(ID).loc[ref.index]
    ps = {'full': model[[f'raw_probability_state_{i}' for i in range(3)]].to_numpy()}
    scores = {'full': ps['full'][:,2]}
    for name, feature in [('count','log_observed_dili'), ('ic025','ic025')]:
        sub = base[base.feature.eq(feature)].set_index(ID).loc[ref.index]
        ps[name] = sub[[f'probability_state_{i}' for i in range(3)]].to_numpy()
        scores[name] = ref[feature].to_numpy()
    return ref, ps, scores

def gate():
    ref, ps, scores = target()
    y = ref.state.to_numpy()
    rps = np.square(ps['full'].cumsum(axis=1)[:,:2] - (y[:, None] <= np.arange(2))).mean()
    rows = []
    for name, score in scores.items():
        h = np.cumsum(y[np.argsort(-score,kind='stable')] == 2)
        rows.append(dict(name=name,h10=int(h[9]),h20=int(h[19]),h40=int(h[39]),k50=int(np.flatnonzero(h>=24)[0]+1)))
    passed = abs(rps-0.1709543344885125)<=1e-9 and [[r[k] for k in ('h10','h20','h40','k50')] for r in rows]==[[9,16,27,35],[6,13,25,37],[3,7,12,82]]
    (OUT/'gate.json').write_text(json.dumps(dict(pass_gate=bool(passed),rps=rps,rows=rows),indent=2))
    assert passed, rows

if __name__ == '__main__':
    gate()
