"""Recompute metrics and evidence exports using only this extracted companion."""
from pathlib import Path
import argparse,importlib.util,json,sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss

ROOT=Path(__file__).resolve().parent
INPUT=ROOT/'work/cohort_812_264_full_feature_upgrade_v2/outputs'
RESOURCE=ROOT/'work/narrative_resource_exploration_20260905'
EXPERIMENT=ROOT/'work/knowledge_upgrade_content_20260905'
ID='analysis_active_moiety_id'

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    out=args.out.resolve()
    if out.exists():raise FileExistsError('Choose a new output directory; existing results are preserved: '+str(out))
    out.mkdir(parents=True)
    checks={}
    source=pd.read_parquet(INPUT/'source_feature_matrix.parquet');target=pd.read_parquet(INPUT/'target_feature_matrix.parquet')
    feature_manifest=json.loads((INPUT/'feature_matrix_manifest.json').read_text())
    features=sorted(set(sum(feature_manifest['blocks'].values(),[])))
    checks['cohorts_812_264']=len(source)==812 and len(target)==264
    checks['no_identity_overlap']=not bool(set(source[ID])&set(target[ID]))
    checks['196_features_finite']=len(features)==196 and bool(np.isfinite(source[features]).all().all() and np.isfinite(target[features]).all().all())
    checks['state_counts']=source.state.value_counts().sort_index().tolist()==[209,175,428] and target.state.value_counts().sort_index().tolist()==[98,118,48]
    sys.path.insert(0,str(RESOURCE))
    spec=importlib.util.spec_from_file_location('companion_export',RESOURCE/'build_preview.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    mod.SOURCE=INPUT;mod.OUT=out/'drug_evidence';mod.main()
    for name in ['drug_evidence_264.csv','complete_top40_exchange_24.csv','full_model_predictions.csv','case_count_predictions.csv','ic025_predictions.csv']:
        actual=pd.read_csv(mod.OUT/name,float_precision='round_trip');expected=pd.read_csv(RESOURCE/'preview'/name,float_precision='round_trip')
        pd.testing.assert_frame_equal(actual,expected,check_exact=False,rtol=0,atol=1e-12)
        checks['export_matches_frozen:'+name]=True
    blind=pd.read_parquet(INPUT/'target_label_blind_predictions.parquet').set_index(ID)
    evaluated=pd.read_parquet(INPUT/'target_evaluated_predictions.parquet').set_index(ID)
    pc=[f'raw_probability_state_{i}' for i in range(3)]
    checks['evaluated_predictions_match_blind_checkpoint']=bool(np.allclose(blind.loc[target[ID],pc],evaluated.loc[target[ID],pc],rtol=0,atol=1e-14))
    cases=pd.read_csv(RESOURCE/'narrative_case_bridge_8.csv');shap=pd.read_parquet(INPUT/'target_frozen_tree_shap.parquet')
    checks['complete_eight_established_exchange']=len(cases)==8 and cases.state.eq(2).all() and cases.top40_membership.value_counts().to_dict()=={'model_only':5,'count_only':3}
    for _,r in cases.iterrows():
        d=shap[shap[ID].eq(r[ID])].set_index('feature')
        checks['case_values:'+r.compound_names]=len(d)==196 and bool(np.isclose(r.explicit_dili_fraction,r.explicit_dili_cases/r.hepatic_ps_cases,rtol=0,atol=1e-12)) and all(np.isclose(d.loc[f,'feature_value'],r[f],rtol=0,atol=1e-12) for f in ['explicit_dili_cases','explicit_dili_fraction'])
        if r.top40_membership=='model_only':checks['two_largest_positive:'+r.compound_names]=set(d.nlargest(2,'shap_state_2_logit').index)=={'explicit_dili_cases','explicit_dili_fraction'}
    result=json.loads((EXPERIMENT/'results/results.json').read_text())
    predictions=pd.read_parquet(EXPERIMENT/'results/mean_oof_predictions.parquet');new_metrics={}
    for name,df in predictions.groupby('model'):
        y=df.upward_revision;score=df.probability;ordered=df.sort_values(['probability',ID],ascending=[False,True])
        values={'auroc':float(roc_auc_score(y,score)),'auprc':float(average_precision_score(y,score)),'brier':float(brier_score_loss(y,score)),**{f'hits_at_{k}':int(ordered.head(k).upward_revision.sum()) for k in [10,20,40]}}
        new_metrics[name]=values
        checks['experiment_cohort:'+name]=len(df)==430 and int(y.sum())==46 and df.oof_count.eq(5).all()
        for metric,value in values.items():checks[f'experiment_metric:{name}:{metric}']=bool(np.isclose(value,result['metrics'][name][metric],rtol=0,atol=1e-13))
    checks['three_experimental_models']=len(new_metrics)==3
    report={'all_pass':all(checks.values()),'check_count':len(checks),'checks':{k:bool(v) for k,v in checks.items()},'later_upgrade_metrics':new_metrics,'scope':'Frozen-prediction re-evaluation and evidence export; no model fitting and no new validation','python':sys.version}
    (out/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if not report['all_pass']:raise AssertionError([k for k,v in checks.items() if not v])
    print('ALL CHECKS PASSED:',len(checks),'checks; exports:',out)

if __name__=='__main__':main()
