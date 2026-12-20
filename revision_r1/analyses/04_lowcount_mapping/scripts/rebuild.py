import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import os
import sqlite3
import sys
from common_wp import *

PROJECT = raw_data_dir("dynamic_model_v1/faers_2016_2025/faers_2004_2025_target.sqlite")

CACHE = WP/'cache'
CACHE.mkdir(exist_ok=True)
os.environ.update(TMP=str(CACHE), TEMP=str(CACHE), SQLITE_TMPDIR=str(CACHE))
sys.path[:0] = [str(REPO/'src/modeling'),str(REPO/'src/cohort'),str(REPO/'src/faers')]
import build_snapshot_panels as snap
import build_feature_matrices as feature
import extract_report_context as ctx
from faers_drug_identity import normalize_name, split_active_ingredients, cleaned_product_name

DB = PROJECT/'dynamic_model_v1/faers_2016_2025/faers_2004_2025_target.sqlite'
ctx.PROJECT = PROJECT
ctx.SOURCE_MANIFEST = PROJECT/'data/raw/faers_history/source_manifest_v1.json'
ctx.LATER_MANIFEST = PROJECT/'dynamic_model_v1/faers_2016_2025/manifest.json'

def candidates(name):
    cutoff = {'source':'2015q4','target':'2022q4'}[name]
    f = pd.read_csv(REPO/'data/cohort_panels'/f'{name}_{cutoff}_analysis_table.csv')
    ok = f.loc[~f.label_v2_conflict & f.state.ge(0)].copy()
    low = ok.loc[ok.cumulative_total_ps_cases.between(1,19)].copy()
    mature = ok.loc[ok.cumulative_total_ps_cases.ge(20)]
    assert set(mature[ID]) == set(pd.read_parquet(FROZEN/f'{name}_feature_matrix.parquet',columns=[ID])[ID])
    assert not set(low[ID]) & set(pd.read_parquet(FROZEN/'source_feature_matrix.parquet',columns=[ID])[ID])
    ok.assign(eligibility=np.select([ok.cumulative_total_ps_cases.eq(0),ok.cumulative_total_ps_cases.lt(20)],['zero','low'],default='included'))[[ID,'compound_names','state','cumulative_total_ps_cases','eligibility']].to_csv(OUT/f'{name}_membership.csv',index=False)
    return low, mature

def get_lex(name):
    builder = getattr(snap,name+'_builder')
    builder.TEMPORAL = PROJECT/'data/processed/dilirank_temporal_benchmark.parquet'
    builder.PROJECT_ROOT = PROJECT
    builder.HISTORY_CONFIG = PROJECT/'configs/faers_history_evidence_protocol_v1.json'
    _, lex, _ = builder.build_identity_master()
    cross = json.loads(builder.HISTORY_CONFIG.read_text())['drugs_at_fda_identity_crosswalk']['input']
    products = pd.read_csv(PROJECT/cross,sep='\t',dtype=str,keep_default_na=False)
    formulations = defaultdict(set)
    for row in products.itertuples():
        formulations[normalize_name(row.DrugName)].add(tuple(sorted(split_active_ingredients(row.ActiveIngredient))))
    # A name is affirmative evidence only when every listed formulation is a combination.
    brands = {}
    for brand, forms in formulations.items():
        if brand and all(len(f)>1 for f in forms):
            confirmed = [{m[0] for ingredient in f if len(m:=lex.exact_component(ingredient)[0])==1} for f in forms]
            brands[brand] = set.intersection(*confirmed)
    return lex, brands

def mapping(c,name,low,mature,cutoff,audit_only=False):
    lex, brands = get_lex(name)
    @lru_cache(maxsize=200000)
    def classify(drug, ai):
        m = lex.map_row(drug,ai)
        if len(m.parents)==1 and m.component_count==1 and m.unmapped_component_count==0:
            return 'unique',m.parents,(),m.method
        combo = None
        parts=split_active_ingredients(ai.replace(chr(92),';'))
        partial=False
        if len(parts)>1:
            matches=[lex.exact_component(s)[0] for s in parts]
            combo = {v[0] for v in matches if len(v)==1}
            partial=bool(combo) and any(len(v)!=1 for v in matches)
        elif not ai.strip():
            combo = brands.get(normalize_name(drug),brands.get(cleaned_product_name(drug)))
        if combo is not None:
            category = 'partial' if partial else 'combination'
            return category,(),tuple(combo),m.method
        if 'prefix' in m.method:
            return 'prefix',(),(),m.method
        return ('partial' if m.parents else 'unmapped'),(),(),m.method
    ids = set(low[ID])
    if not audit_only:
        snap.initialize_mapping_tables(c,ids)
    counts, included, excluded = Counter(),Counter(),Counter()
    for index in range(cutoff+1):
        quarter = ctx.quarter_name(index)
        batch = []
        query = '''SELECT p.raw_drugname,p.raw_prod_ai,p.report_id,s.case_id,s.first_source_quarter,s.first_source_ordinal
          FROM src.ps_drug_observations p CROSS JOIN snapshot_cases s INDEXED BY snapshot_report
          ON s.source_quarter=p.source_quarter AND s.report_id=p.report_id WHERE p.source_quarter=?'''
        for drug,ai,report,case,first,ordinal in c.execute(query,(quarter,)):
            category,parents,combo,method = classify(drug,ai)
            counts[category]+=1
            excluded.update(combo)
            if parents:
                parent=parents[0]
                included[parent]+=1
                if parent in ids and not audit_only:
                    batch.append((quarter,report,case,first,ordinal,parent,method,'asof'))
        c.executemany('INSERT OR IGNORE INTO drug_cases VALUES (?,?,?,?,?,?,?,?)',batch)
        c.commit()
    total=sum(counts.values())
    pd.DataFrame([dict(cohort=name,category=k,rows=counts[k],total=total,fraction=counts[k]/total) for k in ('unique','combination','partial','prefix','unmapped')]).to_csv(CACHE/f'{name}_mapping.csv',index=False)
    t=mature[[ID,'compound_names']].assign(cohort=name)
    t['excluded']=t[ID].map(lambda v:excluded[v])
    t['included']=t[ID].map(lambda v:included[v])
    t['ratio']=t.excluded/t.included.replace(0,np.nan)
    t.sort_values(['excluded',ID],ascending=[False,True]).head(20).to_csv(CACHE/f'{name}_combo.csv',index=False)

def prepare(name):
    cutoff = {'source':47,'target':75}[name]
    low,mature=candidates(name)
    path=CACHE/f'{name}.sqlite'
    c=sqlite3.connect(path,uri=True)
    c.execute('ATTACH DATABASE ? AS src',(DB.as_uri()+'?mode=ro&immutable=1',))
    if not c.execute("select count(*) from sqlite_master where name='snapshot_report'").fetchone()[0]:
        snap.materialize_snapshot_cases(c,name,cutoff)
    if 'audit' in sys.argv[2:]:
        mapping(c,name,low,mature,cutoff,audit_only=True)
    elif not (CACHE/f'{name}_combo.csv').exists():
        mapping(c,name,low,mature,cutoff)
    c.close()

if __name__=='__main__':
    gate()
    prepare(sys.argv[1])
