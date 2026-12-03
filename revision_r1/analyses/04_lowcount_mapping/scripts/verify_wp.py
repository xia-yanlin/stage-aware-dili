from pathlib import Path

CONFIG = Path(__file__).with_name("spec.json")

import sqlite3
from sklearn.metrics import roc_auc_score, average_precision_score
from common_wp import *

def verify():
    gate()
    p=pd.read_parquet(OUT/'lowcount_predictions.parquet').sort_values(ID)
    f=pd.read_parquet(OUT/'lowcount_features.parquet').sort_values(ID)
    spec=json.loads((CONFIG).read_text(encoding='utf-8-sig'))
    assert list(f[ID])==list(p[ID]) and p[ID].is_unique
    assert len(spec['features'])==196 and np.isfinite(f[spec['features']]).all().all()
    m=pd.read_csv(OUT/'lowcount_metrics.csv').set_index(['group','method','metric'])
    audit={}
    for name,g in [('pooled',p),*p.groupby('cohort')]:
        y=g.state.to_numpy()
        for method in ['full','count','ic025']:
            prob=g[[f'{method}_p{i}' for i in range(3)]].to_numpy()
            np.testing.assert_allclose(prob.sum(axis=1),1,rtol=0,atol=1e-12)
            for task in ['any','conditional']:
                use=y>=1 if task=='conditional' else np.ones(len(y),bool)
                score=prob[:,1:].sum(axis=1)
                z=y>=1
                if task=='conditional':
                    z=y==2
                    score=prob[:,2]/score
                for metric,fn in [('auc',roc_auc_score),('ap',average_precision_score)]:
                    np.testing.assert_allclose(fn(z[use],score[use]),m.loc[(name,method,task+'_'+metric),'estimate'],atol=1e-12)
        for method,score in [('full','full_p2'),('count','log_observed_dili'),('ic025','ic025'),('hepatic','cumulative_dili_ps_cases')]:
            hits=g.sort_values([score,ID],ascending=[False,True]).state.eq(2).cumsum().to_numpy()
            for pc in [10,20]:
                assert hits[int(np.ceil(pc*len(g)/100))-1]==m.loc[(name,method,f'hits_{pc}pct'),'estimate']
            assert np.flatnonzero(hits>=hits[-1]/2)[0]+1==m.loc[(name,method,'k50'),'estimate']
    maps=pd.read_csv(OUT/'mapping_exclusion_summary.csv')
    combo=pd.read_csv(OUT/'combination_top20.csv')
    for name in ['source','target']:
        with sqlite3.connect((WP/'cache'/f'{name}.sqlite').as_uri()+'?mode=ro',uri=True) as c:
            selected,=c.execute('select count(*) from snapshot_cases').fetchone()
        frozen=json.loads((FROZEN/f'{name}_snapshot_report.json').read_text())
        assert selected==frozen['case_selection']['selected_cases']
        g=maps[maps.cohort.eq(name)]
        assert g.rows.sum()==g.total.iloc[0] and np.isclose(g.fraction.sum(),1)
        t=combo[combo.cohort.eq(name)]
        assert len(t)==20 and t.excluded.is_monotonic_decreasing and t[ID].is_unique
        np.testing.assert_allclose(t.excluded/t.included,t.ratio)
        audit[name]={'asof_selected_cases':selected,'S6_recovery_scan_ps_rows':frozen['recovered_mapping']['ps_rows_scanned'],'full_asof_ps_rows':int(g.rows.sum()),'scored':int(p.cohort.eq(name).sum())}
    audit.update(features=len(spec['features']),seed=20261126,performance_draws=2000,ranking_draws=5000,confidence=.95,cohort_n=len(p),metric_and_rank_checks_pass=True)
    (OUT/'verification.json').write_text(json.dumps(audit,indent=2))

if __name__=='__main__':
    verify()
