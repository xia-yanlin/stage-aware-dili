from pathlib import Path

CONFIG = Path(__file__).with_name("spec.json")

from common import *
import hashlib,importlib.metadata,sys
def main():
 require_gate();checks={}
 from metrics import auc,delong
 from sklearn.metrics import roc_auc_score
 formula={}
 for cohort in ['source','target']:
  d=read('source_repeated_oof_predictions.parquet') if cohort=='source' else read('target_evaluated_predictions.parquet')
  if cohort=='source':d=d[d.model=='catboost_full_d5']
  y=d.state.to_numpy(int);p=probs(d,'' if cohort=='source' else 'raw_');a=p[:,1:].sum(axis=1);mask=y>=1;c=p[mask,2]/a[mask]
  formula[cohort+'_any_auc_max_difference']=abs(auc((y>=1).astype(int),a)-roc_auc_score(y>=1,a))
  formula[cohort+'_conditional_auc_max_difference']=abs(auc((y[mask]==2).astype(int),c)-roc_auc_score(y[mask]==2,c))
  formula[cohort+'_delong_self_p']=delong((y>=1).astype(int),a,a)
  expected=np.eye(3)[y];formula[cohort+'_rps_formula_max_difference']=abs(losses(y,p).mean()-np.mean(np.sum((np.cumsum(p,axis=1)[:,:-1]-np.cumsum(expected,axis=1)[:,:-1])**2,axis=1)/2))
 savej(formula,'metric_formula_crosschecks.json')
 checks['metric_formulas_crosschecked']=all(v==1 if k.endswith('_p') else v<1e-12 for k,v in formula.items())
 source=read('source_feature_matrix.parquet');target=read('target_feature_matrix.parquet')
 checks['cohorts_disjoint']=not bool(set(source[ID])&set(target[ID]))
 p=pd.read_csv(O/'permutation_repeated.csv');g=pd.read_csv(O/'permutation_grouped.csv');clusters=json.loads((O/'feature_clusters.json').read_text())['clusters']
 checks['all_features_permuted']=len(p)==len(COLS) and set(p.feature)==set(COLS)
 checks['cluster_partition']=sorted(sum(clusters.values(),[]))==sorted(COLS)
 checks['original_single_reproduced']=p.single_difference.abs().max()<1e-10
 checks['permutation_intervals_ordered']=bool((p.q025<=p.q975).all() and (g.q025<=g.q975).all())
 sh=pd.read_csv(O/'remdesivir_shap.csv');ent=pd.read_csv(O/'entrants_comparison.csv');sc=pd.read_csv(O/'shap_crosschecks.csv')
 checks['shap_all_features']=set(sh.feature)==set(COLS)
 checks['shap_top10_each_sign']=int(sum(sh.selected_direction=='positive'))==10 and int(sum(sh.selected_direction=='negative'))==10
 checks['shap_six_drugs_twenty_features']=len(ent)==120 and ent.groupby('drug').size().eq(20).all().item()
 checks['shap_signed_group_agreement']=sc.difference.abs().max()<1e-10
 rank=pd.read_csv(O/'candidate_rank_stability.csv');sel=json.loads((O/'selection_optimism.json').read_text())
 checks['all_twenty_candidates']=len(rank)==20
 checks['selection_frequencies_sum_one']=abs(rank.selected_fraction.sum()-1)<1e-12
 checks['selection_nonnegative']=sel['optimism_as_requested']>=0
 for file in ['l1_target_predictions.parquet','l1_source_oof_predictions.parquet','reduced_target_predictions.parquet']:
  d=pd.read_parquet(O/file);pp=probs(d);ref=source if 'source' in file else target
  checks[file+'_valid']=bool(len(d)==len(ref) and set(d[ID])==set(ref[ID]) and np.isfinite(pp).all() and (pp>=0).all() and np.max(np.abs(pp.sum(axis=1)-1))<1e-10)
 cv=pd.read_csv(O/'l1_cv_selection.csv')
 checks['nested_cv_coverage']=len(cv)==130 and int(cv.selected.sum())==26
 checks['one_C_per_outer_fold']=bool(cv.groupby(['repeat','fold']).selected.sum().eq(1).all())
 old=pd.read_csv(O/'l1_cv_selection_resume.csv') if (O/'l1_cv_selection_resume.csv').exists() else cv
 joined=old.merge(cv,on=['repeat','fold','C'],suffixes=('_old','_final'),validate='one_to_one')
 checks['resumed_inner_scores_preserved']=len(joined)==len(old) and bool(np.allclose(joined.inner_rps_old,joined.inner_rps_final,atol=1e-14,rtol=0))
 total=np.zeros((len(source),3));count=np.zeros(len(source),int)
 for rep in range(5):
  for fold in range(5):
   z=np.load(O/f'l1_outer_repeat_{rep}_fold_{fold}.npz');ix=z['indices'];total[ix]+=z['probabilities'];count[ix]+=1
 final=pd.read_parquet(O/'l1_source_oof_predictions.parquet').sort_values(ID)
 checks['five_held_out_predictions_per_drug']=bool((count==5).all() and np.allclose(total/5,probs(final),atol=1e-14,rtol=0))
 import joblib
 model=joblib.load(O/'l1_model.joblib')
 target_sorted=target.sort_values(ID)
 final=pd.read_parquet(O/'l1_target_predictions.parquet').sort_values(ID)
 checks['final_l1_prediction_replay']=bool(np.allclose(model.predict_proba(target_sorted[COLS].to_numpy(float)),probs(final),atol=1e-14,rtol=0))
 checks['final_l1_penalty']=model[-1].l1_ratio==1 and model[-1].solver=='saga'
 met=pd.read_csv(O/'reduced_models_metrics.csv')
 checks['metrics_complete']=len(met)==90 and not met[['estimate','ci_low','ci_high','delta_minus_locked','delta_ci_low','delta_ci_high']].isna().any().any()
 checks['metric_intervals_ordered']=bool((met.ci_low<=met.ci_high).all() and (met.delta_ci_low<=met.delta_ci_high).all())
 checks['locked_target_rps']=abs(met[(met.cohort=='target')&(met.model=='locked')&(met.metric=='RPS')].estimate.iloc[0]-S['gate']['rps'])<1e-9
 checks={k:bool(v) for k,v in checks.items()}
 savej({'passed':all(checks.values()),'checks':checks},'validation.json')
 savej(S,'analysis_settings.json')
 files=['source_feature_matrix.parquet','target_feature_matrix.parquet','target_evaluated_predictions.parquet','pv_univariate_target_predictions.parquet','source_repeated_oof_predictions.parquet','source_reduced_selected_model.joblib','source_catboost_block_ablation_oof.parquet','source_catboost_oof_permutation_importance.csv','target_frozen_tree_shap.parquet']
 provenance={'python':sys.version,'packages':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','catboost','joblib','pyarrow']},'inputs_sha256':{str(D/f):hashlib.sha256((D/f).read_bytes()).hexdigest() for f in files},'spec_sha256':hashlib.sha256((CONFIG).read_bytes()).hexdigest(),'scripts_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (W/'scripts').glob('*.py')}}
 savej(provenance,'provenance.json')
 print(json.dumps(checks,indent=2));assert all(checks.values())
if __name__=='__main__':main()
