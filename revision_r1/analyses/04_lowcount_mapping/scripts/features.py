from pathlib import Path

CONFIG = Path(__file__).with_name("spec.json")

import csv
import io
import zipfile
from rebuild import *
import build_faers_2004_2025_dynamic_panel as term_source
from catboost import CatBoostClassifier

def selected_rows(archive,member,audit,table,report_ids):
    # Keep the formal CSV parser and header rules, materialize only selected records.
    with archive.open(member) as raw:
        first=raw.readline()
        delim=ctx.detect_delimiter(first)
        headers=[ctx.normalize_header(v) for v in next(csv.reader([first.decode('latin-1').rstrip('\r\n')],delimiter=delim))]
        key=headers.index('primaryid' if 'primaryid' in headers else 'isr')
        with io.TextIOWrapper(raw,encoding='latin-1',newline='') as file:
            for values in csv.reader(file,delimiter=delim):
                if len(values)<=key or values[key].strip() not in report_ids:
                    continue
                while len(values)>len(headers) and not values[-1]:
                    values.pop()
                if len(values)>len(headers):
                    if table=='reac':
                        raise ValueError(member)
                    continue
                yield dict(zip(headers,[v.strip() for v in values]+['']*(len(headers)-len(values))))

def run(name):
    low,_=candidates(name)
    cutoff={'source':47,'target':75}[name]
    packages=ctx.package_paths()
    term_source.CONFIG=PROJECT/'configs/faers_ic025_feature_v1.json'
    term_source.JATS=PROJECT/'dynamic_model_v1/sources/frontiers_2026_dili_smq47.xml'
    terms={snap.normalize_match_text(x) for x in term_source.load_terms()}
    assert len(terms)==47
    c=sqlite3.connect(CACHE/f'{name}.sqlite',uri=True)
    c.execute('ATTACH DATABASE ? AS src',(DB.as_uri()+'?mode=ro&immutable=1',))
    ids=[r[0] for r in c.execute('select distinct analysis_active_moiety_id from drug_cases order by 1')]
    c.execute('create table if not exists frozen_term(pt text primary key)')
    c.executemany('insert or ignore into frozen_term values (?)',[(x,) for x in terms])
    c.execute('create table if not exists case_pt(case_id text,pt text,primary key(case_id,pt))')
    c.execute('create table if not exists case_phenotype(case_id text primary key,is_dili int,hepatic_pt_breadth int)')
    # Include all mapped cases in the context selector, then replace hepatic flags from REAC.
    c.execute('insert or ignore into case_phenotype select distinct case_id,0,0 from drug_cases')
    frames=[]
    for i in range(cutoff+1):
        quarter=ctx.quarter_name(i)
        m=ctx.selected_mapping(c,quarter)
        if m.empty:
            continue
        pairs,by_report=ctx.selected_pairs([m])
        path,schema=packages[quarter]
        pts=set()
        if i<=47:
            for report,cases in by_report.items():
                for (pt,) in c.execute('select pt from src.reactions where source_quarter=? and report_id=?',(quarter,report)):
                    pt=snap.normalize_match_text(pt)
                    if pt in terms:
                        pts.update((case,pt) for case in cases)
        else:
            with zipfile.ZipFile(path) as archive:
                member=ctx.find_table_member(archive,'reac')
                for row in selected_rows(archive,member,{},'reac',by_report):
                    pt=snap.normalize_match_text(row['pt'])
                    if pt in terms:
                        pts.update((case,pt) for case in by_report[row['primaryid']])
        c.executemany('insert or ignore into case_pt values (?,?)',pts)
        m['is_dili']=m.case_id.isin({case for case,pt in pts}).astype(int)
        ctx.iter_context_rows=lambda archive,member,audit,table:selected_rows(archive,member,audit,table,by_report)
        context,_=ctx.scan_context(path,schema,pairs,by_report)
        merged=m.merge(context,on=['report_id','case_id'],validate='many_to_one')
        assert len(merged)==len(m)
        for axis,label in [('first_source_ordinal','first_case_visibility'),('version_source_ordinal','selected_version_arrival')]:
            frames.append(ctx.aggregate_axis(merged,axis).assign(time_axis=label))
    c.execute('update case_phenotype set hepatic_pt_breadth=(select count(*) from case_pt where case_pt.case_id=case_phenotype.case_id)')
    c.execute('update case_phenotype set is_dili=(hepatic_pt_breadth>0)')
    c.commit()
    panel=snap.build_quarter_panel(c,ids,cutoff)
    bfile='target_reaction_repair_report.json' if name=='target' else 'source_snapshot_report.json'
    bg=json.loads((FROZEN/bfile).read_text())['background']
    dis=snap.disproportionality_table(c,ids,bg)
    comp=snap.phenotype_composition(c,ids)
    last=panel[panel.quarter_index.eq(cutoff)]
    static=low.drop(columns=low.columns.intersection(last.columns).difference([ID])).merge(last,on=ID,validate='one_to_one').merge(dis,on=ID).merge(comp,on=ID)
    context_panel=pd.concat(frames).groupby([ID,'time_axis','quarter_index'],as_index=False)[ctx.BASE_SUMS].sum()
    context_panel['quarter']=context_panel.quarter_index.map(ctx.quarter_name)
    context=ctx.finalize_context_features(context_panel,len(ids)).merge(ctx.phenotype_subsets(c),on=ID)
    for suffix,df in [('strict_snapshot_analysis',static),('strict_snapshot_quarter_panel',panel),('report_context_features',context),('report_context_quarter_panel',context_panel)]:
        df.to_parquet(CACHE/f'{name}_{suffix}.parquet',index=False)
    feature.OUTPUT=CACHE
    prior=json.loads((FROZEN/'feature_matrix_manifest.json').read_text())['source_smoothing_prior']
    mat,_=feature.build(name,prior)
    cols=json.loads((CONFIG).read_text(encoding='utf-8-sig'))['features']
    assert mat[cols].shape==(len(ids),196)
    counts=last[[ID,'cumulative_total_ps_cases','cumulative_dili_ps_cases']].merge(low[[ID,'cumulative_total_ps_cases']].rename(columns={'cumulative_total_ps_cases':'eligibility_cases'}),on=ID)
    mat=mat.merge(counts,on=ID).assign(cohort=name)
    mat.to_parquet(CACHE/f'{name}_low.parquet',index=False)
    c.close()

def combine():
    mat=pd.concat([pd.read_parquet(CACHE/f'{name}_low.parquet') for name in ['source','target']],ignore_index=True)
    assert mat[ID].is_unique
    mat.to_parquet(OUT/'lowcount_features.parquet',index=False)
    pred=mat[[ID,'compound_names','cohort','state','eligibility_cases','cumulative_total_ps_cases','cumulative_dili_ps_cases','ic025','log_observed_dili']].copy()
    ref,check,_=target()
    cols=json.loads((CONFIG).read_text(encoding='utf-8-sig'))['features']
    all_x=pd.concat([ref[cols],mat[cols]]).to_numpy(float)
    ps=[]
    for f in sorted((REPO/'models').glob('source_model_*.cbm')):
        model=CatBoostClassifier()
        model.load_model(str(f))
        ps.append(model.predict_proba(all_x,thread_count=2))
    assert len(ps)==5
    p=np.mean(ps,axis=0)
    np.testing.assert_allclose(p[:len(ref)],check['full'],atol=1e-12,rtol=0)
    for j in range(3):
        pred[f'full_p{j}']=p[len(ref):,j]
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    source=pd.read_parquet(FROZEN/'source_feature_matrix.parquet')
    for name,col,j in [('count','log_observed_dili',1),('ic025','ic025',6)]:
        model=make_pipeline(StandardScaler(),LogisticRegression(C=0.3,max_iter=5000,random_state=20260826+1800+j))
        model.fit(source[[col]],source.state)
        np.testing.assert_allclose(model.predict_proba(ref[[col]]),check[name],atol=1e-12,rtol=0)
        v=model.predict_proba(mat[[col]])
        for j in range(3):
            pred[f'{name}_p{j}']=v[:,j]
    pred.to_parquet(OUT/'lowcount_predictions.parquet',index=False)
    for short,full in [('mapping','mapping_exclusion_summary'),('combo','combination_top20')]:
        pd.concat([pd.read_csv(CACHE/f'{name}_{short}.csv') for name in ['source','target']]).to_csv(OUT/f'{full}.csv',index=False)

if __name__=='__main__':
    if sys.argv[1]=='combine':
        combine()
    else:
        run(sys.argv[1])
