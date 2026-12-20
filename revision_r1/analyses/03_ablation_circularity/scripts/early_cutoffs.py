"""Strict historical reconstruction. All SQLite input attachments are mode=ro.

The missing prior mapping cache is replaced by applying the identical frozen
identity lexicon to every latest-visible PS observation, as the original prior
mapping and snapshot-recovery functions did on their disjoint report subsets.
Post-2015 reactions are read from official packages, matching the original repair.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
import sys
sys.path.insert(0, str(REPO_ROOT / "revision_r1"))
from raw_inputs import raw_data_dir

from common import *
import sys,sqlite3,os,functools,traceback
from catboost import CatBoostClassifier
from scipy.stats import spearmanr

PROJECT=raw_data_dir("dynamic_model_v1/faers_2016_2025/faers_2004_2025_target.sqlite")
RP=REPO
LOCAL=RP/'src/modeling'
for path in [RP/'src/faers',RP/'src/cohort',LOCAL]:sys.path.insert(0,str(path))
import build_snapshot_panels as snap
import build_faers_2004_2025_dynamic_panel as term_source
term_source.CONFIG = PROJECT / "configs/faers_ic025_feature_v1.json"
term_source.JATS = PROJECT / "dynamic_model_v1/sources/frontiers_2026_dili_smq47.xml"
import extract_report_context as context
import repair_target_reactions as repair
import build_feature_matrices as features
import build_target_identity_and_faers_panel as identity

CACHE=WP/'cache';CACHE.mkdir(exist_ok=True)
os.environ['TMP']=str(CACHE);os.environ['TEMP']=str(CACHE)
DB=PROJECT/'dynamic_model_v1/faers_2016_2025/faers_2004_2025_target.sqlite'
identity.PROJECT_ROOT=PROJECT
identity.TEMPORAL=PROJECT/'data/processed/dilirank_temporal_benchmark.parquet'
identity.HISTORY_CONFIG=PROJECT/'configs/faers_history_evidence_protocol_v1.json'
context.PROJECT=PROJECT
context.SOURCE_MANIFEST=PROJECT/'data/raw/faers_history/source_manifest_v1.json'
context.LATER_MANIFEST=PROJECT/'dynamic_model_v1/faers_2016_2025/manifest.json'

def connect(path):
    c=sqlite3.connect(path,timeout=600,uri=True)
    c.execute('PRAGMA journal_mode=WAL');c.execute('PRAGMA synchronous=NORMAL')
    c.execute('PRAGMA temp_store=FILE');c.execute('PRAGMA temp_store_directory='+"'"+str(CACHE).replace("'","''")+"'")
    c.execute('PRAGMA cache_size=-262144')
    c.execute('ATTACH DATABASE ? AS src',(DB.as_uri()+'?mode=ro',))
    return c

def remap(c,lexicon,cutoff):
    allowed={r[0] for r in c.execute('SELECT analysis_active_moiety_id FROM cohort_identity')}
    match=functools.lru_cache(maxsize=500000)(lexicon.map_row)
    logs=[]
    for qi in range(cutoff+1):
        q=context.quarter_name(qi)
        query='''SELECT p.source_quarter,p.report_id,s.case_id,s.first_source_quarter,s.first_source_ordinal,p.raw_drugname,p.raw_prod_ai
                 FROM src.ps_drug_observations p JOIN snapshot_cases s
                 ON p.source_quarter=s.source_quarter AND p.report_id=s.report_id
                 WHERE p.source_quarter=? ORDER BY p.source_row_ordinal'''
        batch=[];seen=0;before=c.total_changes
        for quarter,report,case,firstq,firstord,drug,ingredient in c.execute(query,(q,)):
            seen+=1;m=match(drug,ingredient)
            if len(m.parents)==1 and m.component_count==1 and m.unmapped_component_count==0 and str(m.parents[0]) in allowed:
                batch.append((quarter,report,case,firstq,firstord,str(m.parents[0]),str(m.method),'remapped_identical_lexicon'))
                if len(batch)>=25000:c.executemany('INSERT OR IGNORE INTO drug_cases VALUES (?,?,?,?,?,?,?,?)',batch);batch=[]
        if batch:c.executemany('INSERT OR IGNORE INTO drug_cases VALUES (?,?,?,?,?,?,?,?)',batch)
        c.commit();logs.append({'quarter':q,'ps_rows_seen':seen,'drug_cases':c.total_changes-before})
        print('mapping',q,logs[-1],flush=True)
    return logs

def snapshot(q,lexicon,packages):
    cutoff=(int(q[:4])-2004)*4+int(q[-1])-1
    path=CACHE/f'target_asof_{q.lower()}.sqlite';folder=OUT/q;folder.mkdir(exist_ok=True)
    endpoint=snap.load_fixed_endpoint(snap.TARGET_ENDPOINT,264);ids=endpoint[ID].tolist()
    c=connect(path)
    try:
        if not (folder/'snapshot_ready.json').exists():
            tables={r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if 'snapshot_cases' not in tables:
                audit=snap.materialize_snapshot_cases(c,'target_'+q,cutoff)
                (folder/'case_selection.json').write_text(json.dumps(audit,indent=2))
            future=c.execute('SELECT COUNT(*) FROM snapshot_cases WHERE fda_dt>?',(q[:4]+'-12-31',)).fetchone()[0]
            if future:raise RuntimeError(f'{q}: {future} selected versions have FDA receipt date beyond cutoff; original selection convention cannot meet strict receipt constraint unchanged')
            if 'drug_cases' not in tables:snap.initialize_mapping_tables(c,ids)
            if not (folder/'mapping_audit.json').exists():
                audit=remap(c,lexicon,cutoff);(folder/'mapping_audit.json').write_text(json.dumps(audit,indent=2))
            terms=frozenset(snap.normalize_match_text(v) for v in snap.load_terms());assert len(terms)==47
            c.execute('CREATE TABLE IF NOT EXISTS frozen_term(pt TEXT PRIMARY KEY) WITHOUT ROWID')
            c.executemany('INSERT OR IGNORE INTO frozen_term VALUES (?)',[(v,) for v in sorted(terms)]);c.commit()
            if not c.execute("SELECT 1 FROM sqlite_master WHERE name='case_phenotype'").fetchone():snap.materialize_case_phenotype(c,set(terms))
            if not (folder/'reaction_repair.json').exists():
                c.execute('DELETE FROM case_pt WHERE case_id IN (SELECT case_id FROM snapshot_cases WHERE source_ordinal>=48)');c.commit()
                audits=[]
                for qi in range(48,cutoff+1):
                    quarter=context.quarter_name(qi);audits.append(repair.scan_quarter(c,quarter,packages[quarter][0],terms));print('reactions',q,quarter,flush=True)
                c.execute('DROP TABLE case_phenotype')
                c.executescript('''CREATE TABLE case_phenotype AS SELECT s.case_id,CASE WHEN p.case_id IS NULL THEN 0 ELSE 1 END AS is_dili,COUNT(p.pt) AS hepatic_pt_breadth FROM snapshot_cases s LEFT JOIN case_pt p ON p.case_id=s.case_id GROUP BY s.case_id; CREATE UNIQUE INDEX case_phenotype_id ON case_phenotype(case_id);''')
                c.commit();earlier=repair.pre2016_background(c)
                background={'background_N':earlier['background_N']+sum(a['background_cases_with_ps_and_reaction'] for a in audits),'background_hepatic_events':earlier['background_hepatic_events']+sum(a['background_hepatic_cases_with_ps_and_reaction'] for a in audits)}
                (folder/'reaction_repair.json').write_text(json.dumps({'audits':audits,'background':background},indent=2))
            background=json.loads((folder/'reaction_repair.json').read_text())['background']
            panel=snap.build_quarter_panel(c,ids,cutoff)
            final=endpoint.drop(columns=['quarter','total_ps_cases','dili_ps_cases','quarter_index','cumulative_total_ps_cases','cumulative_dili_ps_cases','log_total_cases','log_observed_dili','raw_dili_log_rate'],errors='ignore').merge(panel.loc[panel.quarter_index.eq(cutoff)],on=ID,validate='one_to_one')
            final=final.merge(snap.disproportionality_table(c,ids,background),on=ID,validate='one_to_one').merge(snap.phenotype_composition(c,ids),on=ID,validate='one_to_one')
            panel.to_parquet(folder/'target_strict_snapshot_quarter_panel.parquet',index=False)
            final.to_parquet(folder/'target_strict_snapshot_analysis.parquet',index=False)
            (folder/'snapshot_ready.json').write_text(json.dumps({'quarter':q,'future_fda_dates':future,'n':len(final),'background':background},indent=2))
        return c
    except Exception:c.close();raise

def contexts(connections,packages):
    for qi in range(68):
        q=context.quarter_name(qi);active={}
        for name,c in connections.items():
            if q<=name and not (OUT/name/f'context_{q}.parquet').exists():
                df=context.selected_mapping(c,q)
                if len(df):active[name]=df
        if not active:continue
        pairs,by_report=context.selected_pairs(active.values());ctx,audit=context.scan_context(*packages[q],pairs,by_report)
        for name,mapping in active.items():
            merged=mapping.merge(ctx,on=['report_id','case_id'],how='left',validate='many_to_one')
            cols=[c for c in ctx if c not in ('report_id','case_id')];merged[cols]=merged[cols].fillna(0)
            first=context.aggregate_axis(merged,'first_source_ordinal');first['time_axis']='first_case_visibility'
            version=context.aggregate_axis(merged,'version_source_ordinal');version['time_axis']='selected_version_arrival'
            pd.concat([first,version],ignore_index=True).to_parquet(OUT/name/f'context_{q}.parquet',index=False)
        print('context',q,audit,flush=True)
    for q,c in connections.items():
        folder=OUT/q;panel=pd.concat([pd.read_parquet(p) for p in sorted(folder.glob('context_*.parquet'))],ignore_index=True)
        panel=panel.groupby([ID,'time_axis','quarter_index'],as_index=False)[context.BASE_SUMS].sum();panel['quarter']=panel.quarter_index.map(context.quarter_name)
        panel=panel.sort_values([ID,'time_axis','quarter_index'])
        analysis=pd.read_parquet(folder/'target_strict_snapshot_analysis.parquet');eligible=analysis.loc[analysis.cumulative_total_ps_cases.ge(20),ID]
        # Compute only eligible drugs; all 264 remain recorded in eligibility output.
        analysis.assign(eligible=analysis[ID].isin(eligible))[[ID,'state','cumulative_total_ps_cases','eligible']].to_csv(folder/'eligibility.csv',index=False)
        panel=panel.loc[panel[ID].isin(eligible)]
        frame=context.finalize_context_features(panel,len(eligible)).merge(context.phenotype_subsets(c),on=ID,validate='one_to_one')
        panel.to_parquet(folder/'target_report_context_quarter_panel.parquet',index=False);frame.to_parquet(folder/'target_report_context_features.parquet',index=False)
        features.OUTPUT=folder;prior=json.loads((DATA/'feature_matrix_manifest.json').read_text())['source_smoothing_prior']
        matrix,blocks=features.build('target',prior)
        assert set(sum(blocks.values(),[]))==set(SPEC['feature_sets']['F0']['included'])
        assert set(matrix[ID])==set(eligible)
        matrix.to_parquet(folder/'target_feature_matrix.parquet',index=False)

def evaluate_early(quarters):
    from evaluate_ablations import evaluate
    allmetrics=[];allpairs=[];correlations=[]
    meta=json.loads((REPO/'models/metadata.json').read_text());late=pd.read_parquet(DATA/'target_evaluated_predictions.parquet')
    for q in quarters:
        frame=pd.read_parquet(OUT/q/'target_feature_matrix.parquet').sort_values(ID).reset_index(drop=True)
        ps=[]
        for j in range(1,6):
            model=CatBoostClassifier();model.load_model(str(REPO/f'models/source_model_{j}.cbm'));ps.append(model.predict_proba(frame[meta['feature_columns']].to_numpy(float)))
        p=np.mean(ps,axis=0);y=frame.state.to_numpy(int);pred=frame[[ID,'state','log_observed_dili','ic025']].copy();pred[PC]=p;pred.to_parquet(OUT/q/'predictions.parquet',index=False)
        methods={'F0':{'y':y,'p':p},'case_count':{'y':y,'p':p,'raw':frame.log_observed_dili.to_numpy()},'IC025':{'y':y,'p':p,'raw':frame.ic025.to_numpy()}}
        met,pairs=evaluate(q,methods,('case_count','IC025'))
        # Raw comparators have no as-of calibrated probabilities: remove proxy RPS.
        met=met.loc[~(met.method.isin(['case_count','IC025'])&met.metric.eq('rps'))];pairs=pairs.loc[~pairs.metric.eq('rps')]
        allmetrics.append(met);allpairs.append(pairs)
        ref=align(late,frame[ID]);score_ref=ref.raw_probability_state_2.to_numpy()
        for name,score in [('F0',p[:,2]),('case_count',frame.log_observed_dili.to_numpy()),('IC025',frame.ic025.to_numpy())]:
            val=spearmanr(score,score_ref).statistic;draw=[spearmanr(score[ix],score_ref[ix]).statistic for ix in strata_draws(y,2000)];ci=np.quantile(draw,[.025,.975])
            correlations.append({'quarter':q,'method':name,'reference':'2022Q4 frozen p2 on same eligible subset','n':len(y),'rho':val,'ci_low':ci[0],'ci_high':ci[1],'status':'DONE'})
    pd.concat(allmetrics).assign(status='DONE').to_csv(OUT/'early_cutoff_metrics.csv',index=False);pd.concat(allpairs).to_csv(OUT/'early_cutoff_paired_differences.csv',index=False);pd.DataFrame(correlations).to_csv(OUT/'early_cutoff_rank_correlation.csv',index=False)

def main():
    assert json.loads((OUT/'baseline_verification.json').read_text())['all_pass']
    connections={};status=[]
    try:
        packages=context.package_paths();master,lexicon,audit=identity.build_identity_master()
        savejson({'missing_prior_mapping':str(snap.TARGET_PRIOR_MAP),'prior_mapping_exists':snap.TARGET_PRIOR_MAP.exists(),'replacement':'Same lexicon eligibility on all latest-visible PS rows; no label-based mappings','identity_alias_audit':audit,'database':str(DB),'mode':'ro','packages_available':len(packages)},'early_cutoff_input_audit.json')
        for q in SPEC['early_cutoff']['quarters']:
            try:connections[q]=snapshot(q,lexicon,packages);status.append({'quarter':q,'status':'snapshot_complete'})
            except Exception as e:status.append({'quarter':q,'status':'BLOCKED','reason':str(e)});traceback.print_exc()
        savejson(status,'early_cutoff_status.json')
        if connections:contexts(connections,packages);evaluate_early(list(connections))
        blocked=[s for s in status if s['status']=='BLOCKED']
        if blocked:
            for name in ['early_cutoff_metrics.csv','early_cutoff_rank_correlation.csv']:
                path=OUT/name;df=pd.read_csv(path) if path.exists() else pd.DataFrame();pd.concat([df,pd.DataFrame(blocked)]).to_csv(path,index=False)
    except Exception as e:
        savejson({'status':'BLOCKED','reason':str(e),'traceback':traceback.format_exc()},'early_cutoff_failure.json');raise
    finally:
        for c in connections.values():c.close()

if __name__=='__main__':main()
