import contextlib
from functools import lru_cache
import os
import sqlite3
import sys

from common import *

PROJECT = raw_data_dir("dynamic_model_v1/faers_2016_2025/faers_2004_2025_target.sqlite")

os.environ.update(TEMP=str(CACHE), TMP=str(CACHE), SQLITE_TMPDIR=str(CACHE))
DB = PROJECT/'dynamic_model_v1/faers_2016_2025/faers_2004_2025_target.sqlite'
SOURCE_DB = PROJECT/'work/faers_history_evidence/staging/faers_history_evidence_v1_formal_attempt_002/faers_history_normalized.sqlite'
sys.path[:0] = [str(REPO/'src/cohort'), str(REPO/'src/faers')]


def readonly(path):
    return path.resolve().as_uri()+'?mode=ro&immutable=1'


def candidates(cohort):
    cutoff = SPEC['cohorts'][cohort]['cutoff'].lower()
    f = pd.read_csv(REPO/'data/cohort_panels'/f'{cohort}_{cutoff}_analysis_table.csv')
    f = f.loc[~f.label_v2_conflict & f.state.ge(0)].copy()
    assert f[ID].is_unique and len(f) == SPEC['cohorts'][cohort]['candidates']
    return f


def builder(cohort):
    module = __import__(f'build_{cohort}_identity_and_faers_panel')
    module.PROJECT_ROOT = PROJECT
    module.TEMPORAL = PROJECT/'data/processed/dilirank_temporal_benchmark.parquet'
    module.HISTORY_CONFIG = PROJECT/'configs/faers_history_evidence_protocol_v1.json'
    return module


def quarter(index):
    return f'{2004 + index//4}Q{1 + index%4}'


def attach(c, alias, path):
    c.execute(f'ATTACH DATABASE ? AS {alias}', (readonly(path),))
    c.execute(f'PRAGMA {alias}.cache_size=-65536')


def scan(cohort):
    require_gate()
    CACHE.mkdir(parents=True, exist_ok=True)
    limit = SPEC['cohorts'][cohort]['ordinal']
    wp4 = WP4/'cache'/f'{cohort}.sqlite'
    path = CACHE/f'{cohort}_case_membership.sqlite'
    assert not path.exists(), path
    master, lex, alias_audit = builder(cohort).build_identity_master()
    population = candidates(cohort).set_index(ID)
    frozen_master = master.set_index(ID).loc[population.index]
    assert (frozen_master.label_v2 == population.label_v2).all()
    allowed = set(population.index)
    source_direct = cohort == 'source' and SOURCE_DB.is_file()

    @lru_cache(maxsize=200000)
    def remap(drug, ai):
        m = lex.map_row(drug, ai)
        if len(m.parents)==1 and m.component_count==1 and m.unmapped_component_count==0 and m.parents[0] in allowed:
            return m.parents[0], m.method
        return None

    with contextlib.closing(sqlite3.connect(path, uri=True)) as c:
        c.execute('PRAGMA cache_size=-65536')
        c.execute('PRAGMA synchronous=NORMAL')
        attach(c, 'asof', wp4)
        attach(c, 'src', DB)
        c.executescript("""
        CREATE TABLE mapped(
            identity TEXT NOT NULL, case_id TEXT NOT NULL,
            quarter TEXT NOT NULL, report_id TEXT NOT NULL,
            strict INTEGER NOT NULL, legacy INTEGER NOT NULL,
            method TEXT NOT NULL, raw_drugname TEXT NOT NULL, raw_prod_ai TEXT NOT NULL,
            row_ordinal INTEGER NOT NULL,
            PRIMARY KEY(identity, case_id, quarter, report_id)
        ) WITHOUT ROWID;
        CREATE TABLE scan_summary(quarter TEXT PRIMARY KEY, strict_ps_rows INT, legacy_ps_rows INT);
        """)
        if source_direct:
            attach(c, 'historical', SOURCE_DB)
        if cohort=='source' and not source_direct:
            # The extended builder copies the historical database before adding 2016+.
            # Legacy's extra identity-conflict exclusions are local to source quarter/report.
            c.executescript("""
            CREATE TEMP TABLE source_blocked AS
            SELECT DISTINCT case_id FROM src.case_identity_conflicts WHERE source_quarter <= '2015Q4';
            CREATE UNIQUE INDEX source_blocked_id ON source_blocked(case_id);
            """)
        legacy_table = ('src.latest_cases' if cohort=='target' else
                        'historical.latest_cases' if source_direct else None)
        legacy_source = 'historical' if source_direct else 'src'
        same_input = not source_direct
        extra = (f'LEFT JOIN {legacy_table} l INDEXED BY idx_latest_cases_report_version '
                 'ON l.source_quarter=p.source_quarter AND l.report_id=p.report_id'
                 if legacy_table and same_input else
                 'LEFT JOIN source_blocked c ON c.case_id=s.case_id' if not legacy_table else '')
        legacy_case = ('l.case_id' if legacy_table and same_input else
                       'CASE WHEN c.case_id IS NULL THEN s.case_id END' if not legacy_table else 'NULL')
        query = f"""
            SELECT p.report_id,p.raw_drugname,p.raw_prod_ai,p.source_row_ordinal,s.case_id,{legacy_case}
            FROM src.ps_drug_observations p
            LEFT JOIN asof.snapshot_cases s INDEXED BY snapshot_report
              ON s.source_quarter=p.source_quarter AND s.report_id=p.report_id
            {extra}
            WHERE p.source_quarter=?
        """
        history_query = f"""
            SELECT p.report_id,p.raw_drugname,p.raw_prod_ai,p.source_row_ordinal,NULL,l.case_id
            FROM {legacy_source}.ps_drug_observations p
            CROSS JOIN {legacy_table} l INDEXED BY idx_latest_cases_report_version
              ON l.source_quarter=p.source_quarter AND l.report_id=p.report_id
            WHERE p.source_quarter=?
        """ if source_direct else None
        insert = """
        INSERT INTO mapped VALUES (?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(identity, case_id, quarter, report_id) DO UPDATE SET
            strict=max(strict,excluded.strict), legacy=max(legacy,excluded.legacy),
            method=CASE WHEN excluded.row_ordinal < row_ordinal THEN excluded.method ELSE method END,
            raw_drugname=CASE WHEN excluded.row_ordinal < row_ordinal THEN excluded.raw_drugname ELSE raw_drugname END,
            raw_prod_ai=CASE WHEN excluded.row_ordinal < row_ordinal THEN excluded.raw_prod_ai ELSE raw_prod_ai END,
            row_ordinal=min(row_ordinal,excluded.row_ordinal)
        """
        for index in range(limit+1):
            q = quarter(index)
            counts = [0, 0]
            batch = []
            for sql in (query, history_query):
                if sql is None:
                    continue
                for report, drug, ai, row_ord, strict_case, legacy_id in c.execute(sql, (q,)):
                    counts[0] += strict_case is not None
                    counts[1] += legacy_id is not None
                    if strict_case is None and legacy_id is None:
                        continue
                    match = remap(drug, ai)
                    if match is None:
                        continue
                    key, method = match
                    if strict_case is not None:
                        batch.append((key, strict_case, q, report, 1, int(strict_case == legacy_id), method, drug, ai, row_ord))
                    if legacy_id is not None and legacy_id != strict_case:
                        batch.append((key, legacy_id, q, report, 0, 1, method, drug, ai, row_ord))
                    if len(batch) >= 20000:
                        c.executemany(insert, batch)
                        batch.clear()
            if batch:
                c.executemany(insert, batch)
            c.execute('INSERT INTO scan_summary VALUES (?,?,?)', (q, *counts))
            c.commit()
            if index%8==7 or index==limit:
                print(cohort, q, counts, remap.cache_info(), flush=True)
        totals = list(c.execute('SELECT sum(strict_ps_rows),sum(legacy_ps_rows) FROM scan_summary').fetchone())
        snapshot_meta = json.loads((WP4/'results/verification.json').read_text())[cohort]
        assert totals[0] == snapshot_meta['full_asof_ps_rows'], (cohort, totals, snapshot_meta)
        write_json(CACHE/f'{cohort}_scan_complete.json', dict(
            strict_ps_rows=totals[0], legacy_ps_rows=totals[1],
            historical_source_db_available=SOURCE_DB.is_file(),
            legacy_replay_method=('extended_latest_cases' if cohort=='target' else
                'original_historical_latest_cases' if source_direct else
                'historical_versions_in_extended_database_with_original_quarter_local_conflict_exclusions'),
            alias_crosswalk=alias_audit))


if __name__=='__main__':
    scan(sys.argv[1])
