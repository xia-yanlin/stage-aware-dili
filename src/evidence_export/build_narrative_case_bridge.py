"""Connect existing queue exchanges to frozen feature values and model explanations."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ID = 'analysis_active_moiety_id'
cases = pd.read_csv(ROOT / 'preview/complete_top40_exchange_24.csv', float_precision='round_trip')
cases = cases.loc[cases.state.eq(2)].copy()
shap = pd.read_parquet(ROOT / 'data/modeling_outputs/target_frozen_tree_shap.parquet')
assert len(cases) == 8 and cases[ID].is_unique
assert cases.top40_membership.value_counts().to_dict() == {'model_only': 5, 'count_only': 3}
assert np.allclose(cases.explicit_dili_fraction, cases.explicit_dili_cases / cases.hepatic_ps_cases, atol=1e-12, rtol=0)
for ix, row in cases.iterrows():
    detail = shap.loc[shap[ID].eq(row[ID])].set_index('feature')
    assert len(detail) == 196 and detail.index.is_unique
    for col in ['explicit_dili_cases', 'explicit_dili_fraction', 'severe_dili_fraction']:
        assert np.isclose(detail.loc[col, 'feature_value'], row[col], atol=1e-12, rtol=0)
    positive = detail.loc[detail.shap_state_2_logit.gt(0)].nlargest(3, 'shap_state_2_logit')
    negative = detail.loc[detail.shap_state_2_logit.lt(0)].nsmallest(3, 'shap_state_2_logit')
    cases.loc[ix, 'largest_positive_contributions'] = '; '.join(f'{f} ({v:+.3f})' for f, v in positive.shap_state_2_logit.items())
    cases.loc[ix, 'largest_negative_contributions'] = '; '.join(f'{f} ({v:+.3f})' for f, v in negative.shap_state_2_logit.items())
cases.sort_values(['top40_membership', 'rank_full_model']).to_csv(ROOT / 'data/evidence_exports/narrative_case_bridge_8.csv', index=False)
summary = {'scope':'All eight State-2 drugs exchanged at the existing Top-40 budget: five entering, three leaving',
           'new_experiment':False, 'selection':'Post hoc explanatory presentation of a complete, already reported exchange category; not validation',
           'feature_values_match_frozen_shap_input':True, 'fraction_denominator_checked':'hepatic_ps_cases',
           'explanation_scale':'State-2 raw-logit SHAP from frozen ensemble, not a causal contribution or probability change',
           'clinical_causality_adjudication':False}
(ROOT / 'narrative_case_bridge_provenance.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(cases[['compound_names','rank_case_count','rank_full_model','explicit_dili_cases','hepatic_ps_cases','explicit_dili_fraction','largest_positive_contributions','largest_negative_contributions']].to_string(index=False))
