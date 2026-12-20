from common import *
from scipy.stats import rankdata
import ast
require_gate()
t=read('target_feature_matrix.parquet').set_index(ID)
sh=read('target_frozen_tree_shap.parquet')
bridge=pd.read_csv(R/'data/supplementary_tables/Table_S8B_Case_Bridge.csv')
signed=pd.read_csv(R/'data/supplementary_tables/Table_S8B_Signed_SHAP.csv')
blocks=json.loads((D/'feature_matrix_manifest.json').read_text())['blocks']
membership={f:b for b,fs in blocks.items() for f in fs}
frames=[];checks=[]
for drug in S['shap']['drugs']:
 hit=bridge[bridge.compound_names.str.contains(drug,case=False,regex=False)];assert len(hit)==1
 row=hit.iloc[0];ident=row[ID];f=sh.loc[sh[ID]==ident].copy();assert len(f)==len(COLS)
 f['drug']=drug;f['target_percentile']=[float(t[col].rank(method='average',pct=True).loc[ident]*100) for col in f.feature]
 assert np.allclose(f.feature_value,[t.loc[ident,col] for col in f.feature])
 f['group']=[col if col in ['explicit_dili_cases','explicit_dili_fraction'] else ('other_phenotype' if membership[col]=='phenotype' else membership[col]) for col in f.feature]
 sums=f.groupby('group').shap_state_2_logit.sum()
 for _,r in signed[signed.drug==row.compound_names].iterrows():
  checks.append({'drug':drug,'group':r.feature_group,'frozen_sum':r.state2_signed_shap_sum,'recomputed_sum':float(sums[r.feature_group]),'difference':float(sums[r.feature_group]-r.state2_signed_shap_sum)})
 for k in ['state','rank_full_model','rank_case_count','rank_ic025','model_p2']:f[k]=row[k]
 frames.append(f)
allf=pd.concat(frames,ignore_index=True)
rem=allf[allf.drug=='remdesivir'].copy()
pos=rem[rem.shap_state_2_logit>0].nlargest(10,'shap_state_2_logit').feature.tolist()
neg=rem[rem.shap_state_2_logit<0].nsmallest(10,'shap_state_2_logit').feature.tolist()
rem['selected_direction']=rem.feature.map({**{c:'positive' for c in pos},**{c:'negative' for c in neg}}).fillna('other')
rem.sort_values('shap_state_2_logit',ascending=False).to_csv(O/'remdesivir_shap.csv',index=False)
f=allf[allf.feature.isin(pos+neg)].copy();f['selected_direction']=f.feature.map({**{c:'positive' for c in pos},**{c:'negative' for c in neg}})
f.to_csv(O/'entrants_comparison.csv',index=False)
wide=f.pivot(index='feature',columns='drug',values=['feature_value','target_percentile','shap_state_2_logit']);wide=wide.reindex(pos+neg);wide.columns=['__'.join(c) for c in wide.columns];wide.to_csv(O/'entrants_comparison_wide.csv')
pd.DataFrame(checks).to_csv(O/'shap_crosschecks.csv',index=False)
bridge.to_csv(O/'case_bridge_reference.csv',index=False)
# Read original declared candidate order without importing any original scripts.
tree=ast.parse((D.parent/'scripts/run_model_benchmark.py').read_text(encoding='utf-8'))
names=next([ast.literal_eval(e.args[0]) for e in n.value.elts] for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANDIDATES' for t in n.targets))
d=read('source_repeated_oof_predictions.parquet')
assert len(names)==20 and set(names)==set(d.model.unique())
ref=d[d.model==names[0]].sort_values(ID);y=ref.state.to_numpy(int)
ls=[]
for name in names:
 f=d[d.model==name].sort_values(ID);assert np.array_equal(f[ID],ref[ID]);assert np.array_equal(f.state,ref.state)
 ls.append(losses(y,probs(f)))
ls=np.array(ls); orig=ls.mean(axis=1); ranks=[];winners=[];regrets=[]
rng=np.random.default_rng(S['seed']);strata=[np.flatnonzero(y==k) for k in range(3)]
for i in range(2000):
 ix=np.concatenate([rng.choice(a,len(a),replace=True) for a in strata]);risk=ls[:,ix].mean(axis=1)
 order=np.argsort(risk,kind='stable');rr=np.empty(len(names),int);rr[order]=np.arange(1,len(names)+1)
 winner=order[0];ranks.append(rr);winners.append(winner);regrets.append(orig[winner]-orig.min())
ranks=np.array(ranks);winners=np.array(winners);regrets=np.array(regrets)
rows=[]
for j,name in enumerate(names):
 rows.append({'model':name,'original_rps':orig[j],'original_rank':int(rankdata(orig,method='min')[j]),'selected_fraction':float(np.mean(winners==j)),'bootstrap_rank_mean':float(ranks[:,j].mean()),'rank_q025':float(np.quantile(ranks[:,j],.025)),'rank_q975':float(np.quantile(ranks[:,j],.975))})
pd.DataFrame(rows).sort_values('original_rank').to_csv(O/'candidate_rank_stability.csv',index=False)
pd.DataFrame({'bootstrap':np.arange(2000),'selected_model':[names[j] for j in winners],'original_sample_excess_rps':regrets}).to_csv(O/'selection_bootstrap.csv',index=False)
savej({'status':'COMPLETE','candidate_count':20,'drug_count':len(y),'bootstrap_replicates':2000,'seed':S['seed'],'definition':S['selection']['quantity'],'original_best_model':names[int(orig.argmin())],'original_best_rps':float(orig.min()),'optimism_as_requested':float(regrets.mean()),'bootstrap_regret_q025':float(np.quantile(regrets,.025)),'bootstrap_regret_q975':float(np.quantile(regrets,.975)),'monte_carlo_standard_error_of_mean':float(regrets.std(ddof=1)/np.sqrt(2000)),'locked_rank_first_fraction':float(np.mean(winners==names.index('catboost_full_d5'))),'limitation':'Fixed averaged OOF predictions are bootstrapped without refitting. User-defined quantity is selection regret; percentile range is the bootstrap regret distribution, not a confidence interval for its mean or an independently validated generalization correction.'},'selection_optimism.json')
print('SHAP and selection completed')
