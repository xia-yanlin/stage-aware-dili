from common import *

def main():
    assert json.loads((OUT/'baseline_verification.json').read_text())['all_pass']
    shap=pd.read_parquet(DATA/'target_frozen_tree_shap.parquet')
    s=shap.pivot(index=ID,columns='feature',values='shap_state_2_logit').sort_index().abs()
    target=align(pd.read_parquet(DATA/'target_feature_matrix.parquet'),s.index)
    dyn=SPEC['feature_sets']['F3']['removed'];mask=s.columns.isin(dyn);x=s.to_numpy()
    means=x.mean(axis=0);idx=np.argsort(-means,kind='stable'); share=means[mask].sum()/means.sum();top=int(mask[idx[:30]].sum())
    draws=[]
    for ix in strata_draws(target.state.to_numpy(int),2000):
        m=x[ix].mean(axis=0);draws.append([m[mask].sum()/m.sum(),int(mask[np.argsort(-m,kind='stable')[:30]].sum())])
    ci=np.quantile(draws,[.025,.975],axis=0)
    fig=pd.read_csv(REPO/'revision_r1/figures/data/Figure7_panelC_block_shares.csv')
    ref=fig.loc[fig.dataset.eq('target_frozen_ensemble')&fig.block.eq('dynamic')].iloc[0]
    assert abs(share-ref.state_2_mean_abs_shap_share)<1e-12
    pd.DataFrame([{'quantity':'dynamic_share','estimate':share,'ci_low':ci[0,0],'ci_high':ci[1,0],'panelC_reference':ref.state_2_mean_abs_shap_share,'dynamic_mean_abs_sum':means[mask].sum(),'all_mean_abs_sum':means.sum(),'n_drugs':len(s),'dynamic_features':int(mask.sum()),'total_features':len(mask)}, {'quantity':'dynamic_count_in_top30','estimate':top,'ci_low':ci[0,1],'ci_high':ci[1,1],'n_drugs':len(s),'dynamic_features':int(mask.sum()),'total_features':len(mask)}]).to_csv(OUT/'dynamics_shap_share.csv',index=False)
    pd.DataFrame({'feature':s.columns[idx],'mean_abs_state2_shap':means[idx],'dynamic':mask[idx],'rank':np.arange(1,len(mask)+1)}).to_csv(OUT/'shap_feature_ranking.csv',index=False)
    fig.to_csv(OUT/'figure7_panelC_reference.csv',index=False)
    print('SHAP',share,top,ci,flush=True)

if __name__=='__main__':main()
