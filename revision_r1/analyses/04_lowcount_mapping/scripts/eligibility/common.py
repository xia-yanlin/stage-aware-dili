from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
ANALYSES = REPO_ROOT / "revision_r1/analyses"
MODULE = ANALYSES / "04_lowcount_mapping"
RESULTS = MODULE / "results/eligibility"
CONFIG = Path(__file__).with_name("spec.json")
import sys
sys.path.insert(0, str(REPO_ROOT / "revision_r1"))
from raw_inputs import raw_data_dir

import json

import numpy as np
import pandas as pd

WP = MODULE
OUT = RESULTS
CACHE = WP/'cache/eligibility'
WP4 = MODULE
REPO = REPO_ROOT
WORK = REPO/'02_REPRODUCIBILITY_PROJECT/work'
MAIN = WORK/'cohort_812_264_full_feature_upgrade_v2'
FROZEN = MAIN/'outputs'
LEGACY = WORK/'report_only_cohort_rebuild_v1'
SPEC = json.loads((CONFIG).read_text(encoding='utf-8'))
ID = SPEC['id']
PROB = [f'raw_probability_state_{i}' for i in range(3)]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def target():
    frame = pd.read_parquet(FROZEN/'target_evaluated_predictions.parquet', columns=[ID, 'state', *PROB])
    features = pd.read_parquet(FROZEN/'target_feature_matrix.parquet', columns=[ID, 'state', 'log_observed_dili', 'ic025'])
    frame = frame.merge(features, on=[ID, 'state'], validate='one_to_one').sort_values(ID).reset_index(drop=True)
    assert len(frame) == len(features) == SPEC['cohorts']['target']['locked_members']
    return frame


def rps(y, p):
    return float(np.square(p.cumsum(axis=1)[:, :2] - (y[:, None] <= np.arange(2))).mean())


def ranked_hits(y, score):
    return np.cumsum(y[np.argsort(-score, kind='stable')] == 2)


def gate():
    expected = SPEC['gate']
    frame = target()
    y = frame.state.to_numpy()
    score = rps(y, frame[PROB].to_numpy())
    rows = []
    for method, column in {'full': PROB[2], **expected['comparator_columns']}.items():
        hits = ranked_hits(y, frame[column].to_numpy())
        actual = [int(hits[i-1]) for i in (10, 20, 40)]
        actual.append(int(np.flatnonzero(hits >= (expected['state2'] + 1)//2)[0] + 1))
        rows.append(dict(method=method, top10=actual[0], top20=actual[1], top40=actual[2],
                         k50=actual[3], expected=expected[method], passed=actual == expected[method]))
    passed = abs(score - expected['rps']) <= expected['absolute_tolerance'] and all(r['passed'] for r in rows)
    passed = bool(passed and (y == 2).sum() == expected['state2'])
    write_json(OUT/'gate.json', dict(passed=passed, n=len(y), state2=int((y == 2).sum()),
                                    rps=score, expected_rps=expected['rps'], tolerance=expected['absolute_tolerance'], rows=rows))
    if not passed:
        raise RuntimeError('Frozen replication gate failed')
    return frame


def require_gate():
    if not json.loads((OUT/'gate.json').read_text(encoding='utf-8'))['passed']:
        raise RuntimeError('Frozen replication gate failed')


if __name__ == '__main__':
    gate()
