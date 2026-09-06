"""Build a local resource specimen from frozen existing study artifacts; no fitting."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import evaluate

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'cohort_812_264_full_feature_upgrade_v2' / 'outputs'
OUT = ROOT / 'preview'
ID = 'analysis_active_moiety_id'


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.out.resolve()
    OUT.mkdir(parents=True, exist_ok=False)
    names = ['target_feature_matrix.parquet', 'source_feature_matrix.parquet',
             'target_evaluated_predictions.parquet', 'pv_univariate_target_predictions.parquet',
             'target_strict_snapshot_analysis.parquet', 'feature_matrix_manifest.json',
             'source_catboost_block_ablation.csv']
    origin = {name: hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() for name in names}
    target = pd.read_parquet(SOURCE / names[0]).set_index(ID)
    source = pd.read_parquet(SOURCE / names[1])
    model = pd.read_parquet(SOURCE / names[2]).set_index(ID).loc[target.index]
    base = pd.read_parquet(SOURCE / names[3])
    snapshot = pd.read_parquet(SOURCE / names[4]).set_index(ID).loc[target.index]
    manifest = json.loads((SOURCE / names[5]).read_text(encoding='utf-8'))
    assert len(target) == 264 and len(source) == 812
    assert not set(target.index).intersection(source[ID])
    assert np.array_equal(model.state, target.state)
    target[['state']].reset_index().to_csv(OUT / 'target_reference.csv', index=False)
    result = {}
    exports = {}
    for name, feature in [('full_model', None), ('case_count', 'log_observed_dili'), ('ic025', 'ic025')]:
        if feature is None:
            values = model[[f'raw_probability_state_{k}' for k in range(3)]].copy()
            score = values.iloc[:, 2].to_numpy()
        else:
            values = base.loc[base.feature.eq(feature)].set_index(ID).loc[target.index, [f'probability_state_{k}' for k in range(3)]].copy()
            score = target[feature].to_numpy()
        values.columns = ['p0', 'p1', 'p2']
        values['ranking_score'] = score
        values.reset_index().to_csv(OUT / f'{name}_predictions.csv', index=False)
        result[name] = evaluate(OUT / f'{name}_predictions.csv', OUT / 'target_reference.csv')
        exports[name] = values
    cards = target[['compound_names', 'state', 'explicit_dili_cases', 'explicit_dili_fraction',
                    'severe_dili_cases', 'severe_dili_fraction', 'hepatic_distinct_pt',
                    'hcp_fraction_all', 'sex_known_fraction_all']].copy()
    cards['total_ps_cases'] = snapshot['cumulative_total_ps_cases']
    cards['hepatic_ps_cases'] = snapshot['cumulative_dili_ps_cases']
    cards['report_cutoff'] = '2022Q4'
    cards['prediction_role'] = 'source_frozen_target_evaluation'
    for name, values in exports.items():
        ordered = values.reset_index().sort_values(['ranking_score', ID], ascending=[False, True])
        rank = pd.Series(np.arange(1, 265), index=ordered[ID])
        cards[f'rank_{name}'] = rank.loc[cards.index].to_numpy()
    cards['model_p2'] = exports['full_model']['p2']
    cards['top40_membership'] = np.select([
        (cards.rank_full_model <= 40) & (cards.rank_case_count <= 40),
        (cards.rank_full_model <= 40) & (cards.rank_case_count > 40),
        (cards.rank_full_model > 40) & (cards.rank_case_count <= 40)],
        ['both', 'model_only', 'count_only'], default='neither')
    cards.sort_values('rank_full_model').reset_index().to_csv(OUT / 'drug_evidence_264.csv', index=False)
    exchange = cards.loc[cards.top40_membership.isin(['model_only', 'count_only'])]
    exchange.reset_index().to_csv(OUT / 'complete_top40_exchange_24.csv', index=False)
    assert len(exchange) == 24
    counts = pd.crosstab(exchange.top40_membership, exchange.state)
    assert counts.loc['model_only', 2] == 5 and counts.loc['count_only', 2] == 3
    # A feature index is not a complete extraction dictionary; the README makes this explicit.
    (OUT / 'feature_block_index.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    assert np.isclose(result['full_model']['rps'], 0.170954, atol=1e-6, rtol=0)
    for name, hits, half in [('full_model', [9,16,27],35), ('case_count',[6,13,25],37), ('ic025',[3,7,12],82)]:
        assert [result[name][f'hits_at_{k}'] for k in [10,20,40]] == hits
        assert result[name]['reviews_for_half_established'] == half
    (OUT / 'reproduced_metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    (OUT / 'provenance.json').write_text(json.dumps({
        'status': 'LOCAL_DESIGN_PREVIEW_NOT_PUBLIC_RELEASE',
        'source_directory': str(SOURCE), 'input_sha256': origin,
        'target_n':264, 'source_n':812, 'overlap':0,
        'feature_n':196, 'prediction_role':'frozen source model, no new fit or selection',
        'new_validation':False, 'exchange_state_counts':counts.to_dict(),
        'source_cutoff':'2015Q4', 'target_cutoff':'2022Q4',
    }, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
