import contextlib
import hashlib

from scan_counts import *

COUNT = 'cumulative_total_ps_cases'


def observed(cohort):
    f = candidates(cohort)[[ID, 'compound_names', 'label_v2', 'state', COUNT]].rename(columns={COUNT: 'original_eligibility_cases'})
    f['locked_member'] = f.original_eligibility_cases.ge(20)
    mat = pd.read_parquet(FROZEN/f'{cohort}_feature_matrix.parquet', columns=[ID, 'state', 'log_total_cases'])
    mat['final_model_cases'] = np.rint(np.expm1(mat.log_total_cases)).astype('int64')
    np.testing.assert_allclose(np.log1p(mat.final_model_cases), mat.log_total_cases, rtol=0, atol=1e-12)
    static = pd.read_parquet(FROZEN/f'{cohort}_strict_snapshot_analysis.parquet', columns=[ID, COUNT])
    check = mat.merge(static, on=ID, validate='one_to_one')
    assert len(check) == len(static) == len(mat) == SPEC['cohorts'][cohort]['locked_members']
    assert set(mat[ID]) == set(f.loc[f.locked_member, ID])
    assert check.final_model_cases.eq(check[COUNT]).all()
    cached = pd.read_parquet(WP4/'cache'/f'{cohort}_low.parquet', columns=[ID, 'state', COUNT, 'eligibility_cases'])
    assert set(cached[ID]) == set(f.loc[f.original_eligibility_cases.between(1, 19), ID])
    f = f.merge(mat[[ID, 'state', 'final_model_cases']], on=[ID, 'state'], how='left', validate='one_to_one')
    f = f.merge(cached.rename(columns={COUNT:'wp4_cached_cases', 'eligibility_cases':'cached_eligibility'}),
                on=[ID, 'state'], how='left', validate='one_to_one')
    assert f.loc[f.locked_member, 'final_model_cases'].notna().all()
    has_cache = f.wp4_cached_cases.notna()
    assert f.loc[has_cache,'original_eligibility_cases'].eq(f.loc[has_cache,'cached_eligibility']).all()
    return f.drop(columns='cached_eligibility')


def prepare_evidence(c, f, cohort):
    c.execute('CREATE TEMP TABLE locked(identity TEXT PRIMARY KEY) WITHOUT ROWID')
    c.executemany('INSERT INTO locked VALUES (?)', ((v,) for v in f.loc[f.locked_member, ID]))
    cutoff = SPEC['cohorts'][cohort]['cutoff']
    c.executescript(f"""
    CREATE TEMP TABLE copied AS
        SELECT DISTINCT m.case_id FROM locked k CROSS JOIN mapped m
          ON m.identity=k.identity WHERE m.strict=1 AND m.legacy=1;
    CREATE UNIQUE INDEX copied_id ON copied(case_id);
    CREATE TEMP TABLE pairs AS
    SELECT identity,case_id,max(strict) strict,max(legacy) legacy,sum(legacy) legacy_version_rows,
           min(CASE WHEN strict=1 THEN quarter END) strict_quarter,
           min(CASE WHEN strict=1 THEN report_id END) strict_report,
           min(CASE WHEN legacy=1 THEN quarter END) legacy_quarter,
           min(CASE WHEN legacy=1 THEN report_id END) legacy_report,
           max(CASE WHEN strict=1 AND legacy=1 THEN 1 ELSE 0 END) exact_version
    FROM mapped GROUP BY identity,case_id;
    CREATE INDEX pairs_keys ON pairs(identity,case_id);
    CREATE TEMP TABLE lost_from_recovery AS
    SELECT p.identity,p.case_id,
           CASE WHEN x.case_id IS NOT NULL THEN 's6_case_wide_recovery_guard'
                ELSE 's6_global_latest_version_not_rescanned' END AS cause
    FROM pairs p JOIN locked k ON k.identity=p.identity
    LEFT JOIN copied x ON x.case_id=p.case_id
    LEFT JOIN src.latest_cases g ON g.case_id=p.case_id
    WHERE p.strict=1 AND p.exact_version=0
      AND (x.case_id IS NOT NULL OR (g.source_quarter=p.strict_quarter AND g.report_id=p.strict_report));
    CREATE UNIQUE INDEX recovery_keys ON lost_from_recovery(identity,case_id);
    CREATE TEMP TABLE case_changes AS
    SELECT p.*, g.source_quarter global_latest_quarter, g.report_id global_latest_report,
           CASE WHEN p.strict=1 AND p.legacy=0 AND g.source_quarter > '{cutoff}' AND '{cohort}'='target'
                  THEN 'global_latest_after_cutoff'
                WHEN p.strict=1 AND p.legacy=0 AND EXISTS
                     (SELECT 1 FROM version_conflicts v WHERE v.case_id=p.case_id)
                  THEN 'legacy_excludes_identity_conflict'
                WHEN p.strict=1 AND p.legacy=0 AND g.case_id IS NULL AND EXISTS
                     (SELECT 1 FROM global_ties t WHERE t.case_id=p.case_id)
                  THEN 'legacy_excludes_tied_latest'
                WHEN p.strict <> p.legacy AND g.case_id IS NOT NULL
                   AND (p.strict_quarter IS NULL OR g.source_quarter<>p.strict_quarter OR g.report_id<>p.strict_report)
                  THEN 'different_selected_versions_other'
                WHEN p.strict <> p.legacy THEN 'case_membership_difference_unresolved'
                ELSE 'same_case' END AS cause
    FROM pairs p LEFT JOIN src.latest_cases g ON g.case_id=p.case_id
    WHERE p.strict<>p.legacy;
    """.replace("CREATE TEMP TABLE case_changes AS", f"""
    CREATE TEMP TABLE version_conflicts AS
        SELECT DISTINCT case_id FROM src.case_identity_conflicts
        {"WHERE source_quarter <= '2015Q4'" if cohort=='source' else ""};
    CREATE UNIQUE INDEX version_conflict_id ON version_conflicts(case_id);
    CREATE TEMP TABLE global_ties AS SELECT DISTINCT case_id FROM src.latest_tie_conflicts;
    CREATE UNIQUE INDEX global_ties_id ON global_ties(case_id);
    CREATE TEMP TABLE case_changes AS"""))


def read_evidence(c, f, cohort):
    prepare_evidence(c, f, cohort)
    counts = pd.read_sql_query(f"""
        SELECT p.identity AS {ID}, SUM(p.strict) AS all_candidate_strict_cases,
               SUM(p.legacy_version_rows) AS original_replay_cases,
               SUM(p.strict AND NOT p.legacy) AS strict_only_cases,
               SUM(p.legacy AND NOT p.strict) AS original_replay_only_cases,
               SUM(p.legacy_version_rows-p.legacy) AS original_extra_report_rows,
               SUM(CASE WHEN r.case_id IS NULL THEN p.strict ELSE 0 END) AS s6_snapshot_replay_cases
        FROM pairs p LEFT JOIN lost_from_recovery r ON r.identity=p.identity AND r.case_id=p.case_id
        GROUP BY p.identity
        """, c)
    causes = pd.read_sql_query(f"""
        WITH observations AS (
            SELECT p.identity,p.case_id,p.cause,p.strict-p.legacy direction,
                   m.method,m.raw_drugname,m.raw_prod_ai,m.quarter,m.report_id,
                   p.global_latest_quarter,p.global_latest_report
            FROM case_changes p JOIN mapped m ON m.identity=p.identity AND m.case_id=p.case_id
                AND m.quarter=COALESCE(p.strict_quarter,p.legacy_quarter)
                AND m.report_id=COALESCE(p.strict_report,p.legacy_report)
            UNION ALL
            SELECT r.identity,r.case_id,r.cause,1,m.method,m.raw_drugname,m.raw_prod_ai,
                   m.quarter,m.report_id,g.source_quarter,g.report_id
            FROM lost_from_recovery r
            JOIN pairs p ON p.identity=r.identity AND p.case_id=r.case_id
            JOIN mapped m ON m.identity=r.identity AND m.case_id=r.case_id AND m.strict=1
               AND m.quarter=p.strict_quarter AND m.report_id=p.strict_report
            LEFT JOIN src.latest_cases g ON g.case_id=r.case_id
        ),
        ranked AS (
            SELECT *,COUNT(*) OVER w AS affected_case_count,
                ROW_NUMBER() OVER (PARTITION BY identity,cause,direction,method,raw_prod_ai=''
                                    ORDER BY quarter,case_id,report_id) AS sample_rank
            FROM observations
            WINDOW w AS (PARTITION BY identity,cause,direction,method,raw_prod_ai='')
        )
        SELECT identity AS {ID}, cause,direction,method,raw_drugname,raw_prod_ai,
               raw_prod_ai='' AS prod_ai_blank,quarter AS selected_quarter,
               case_id AS example_case_id,report_id AS example_selected_report_id,
               global_latest_quarter AS example_global_latest_quarter,
               global_latest_report AS example_global_latest_report_id,affected_case_count
        FROM ranked WHERE sample_rank=1
        """, c)
    replay_summary = c.execute("""
        SELECT COUNT(p.case_id),SUM(p.exact_version),SUM(p.strict AND NOT p.exact_version AND r.case_id IS NULL)
        FROM locked k JOIN pairs p ON p.identity=k.identity
        LEFT JOIN lost_from_recovery r ON r.identity=p.identity AND r.case_id=p.case_id
        """).fetchone()
    return counts, causes, dict(locked_union_case_drug_rows=replay_summary[0],
                                copied_original_exact=replay_summary[1], recovered_asof_version=replay_summary[2])


def difference_summary(delta):
    actual = delta.dropna()
    return dict(n=len(actual), equal=int(actual.eq(0).sum()), greater=int(actual.gt(0).sum()),
                lower=int(actual.lt(0).sum()), minimum=int(actual.min()), maximum=int(actual.max()),
                net_case_drug_count=int(actual.sum()))


def audit(cohort):
    f = observed(cohort)
    path = CACHE/f'{cohort}_case_membership.sqlite'
    assert (CACHE/f'{cohort}_scan_complete.json').is_file(), cohort
    with contextlib.closing(sqlite3.connect(readonly(path), uri=True)) as c:
        attach(c, 'src', DB)
        c.execute('PRAGMA temp_store=FILE')
        counts, evidence, replay_summary = read_evidence(c, f, cohort)
    f = f.merge(counts, on=ID, how='left', validate='one_to_one')
    for col in counts.columns.drop(ID):
        f[col] = f[col].fillna(0).astype('Int64')
    for col in ('wp4_cached_cases','final_model_cases'):
        f[col] = f[col].astype('Int64')
    f.loc[~f.locked_member,'s6_snapshot_replay_cases'] = pd.NA
    f['final_minus_original'] = f.final_model_cases - f.original_eligibility_cases
    f['strict_minus_original'] = f.all_candidate_strict_cases - f.original_eligibility_cases
    f['strict_minus_final'] = f.all_candidate_strict_cases - f.final_model_cases
    f['strict_minus_wp4_cached'] = f.all_candidate_strict_cases - f.wp4_cached_cases
    f['original_replay_minus_frozen'] = f.original_replay_cases - f.original_eligibility_cases
    f['s6_replay_minus_frozen_final'] = f.s6_snapshot_replay_cases - f.final_model_cases
    np.testing.assert_array_equal(f.all_candidate_strict_cases - f.original_replay_cases,
                                  f.strict_only_cases - f.original_replay_only_cases - f.original_extra_report_rows)
    assert f.strict_minus_wp4_cached.dropna().eq(0).all()
    f['strict_threshold_status'] = np.select(
        [~f.locked_member & f.all_candidate_strict_cases.ge(20), f.locked_member & f.all_candidate_strict_cases.lt(20)],
        ['up', 'down'], default='unchanged')
    f['final_threshold_status'] = np.select(
        [f.locked_member & f.final_model_cases.lt(20).fillna(False), f.locked_member],
        ['down', 'unchanged'], default='not_in_final_matrix')
    f.insert(0,'cohort',cohort)
    f.to_csv(OUT/f'count_comparison_{cohort}.csv', index=False, encoding='utf-8-sig')
    evidence = evidence.merge(f[[ID,'cohort','compound_names','state','label_v2',
                                 'original_eligibility_cases','original_replay_cases','final_model_cases',
                                 'all_candidate_strict_cases']], on=ID, validate='many_to_one')
    for col, code in [('original_replay_minus_frozen','original_frozen_vs_replay_unresolved'),
                      ('s6_replay_minus_frozen_final','s6_frozen_vs_replay_unresolved')]:
        mask = f[col].fillna(0).ne(0)
        add = f.loc[mask,[k for k in evidence if k in f]].copy()
        add['cause'] = code
        add['direction'] = np.sign(f.loc[mask,col])
        add['affected_case_count'] = f.loc[mask,col].abs()
        evidence = pd.concat([evidence,add],ignore_index=True)
    summaries = {k:difference_summary(f[k]) for k in [
        'final_minus_original','strict_minus_original','strict_minus_final','strict_minus_wp4_cached',
        'original_replay_minus_frozen','s6_replay_minus_frozen_final']}
    product_config = json.loads(builder(cohort).HISTORY_CONFIG.read_text(encoding='utf-8'))
    product_path = PROJECT/product_config['drugs_at_fda_identity_crosswalk']['input']
    raw = pd.read_csv(product_path, sep='\t', dtype=str, keep_default_na=False, usecols=['DrugName', 'ActiveIngredient'])
    from faers_drug_identity import normalize_name, cleaned_product_name
    product_keys = raw.DrugName.map(normalize_name)
    lookup = raw.groupby(product_keys, sort=False).ActiveIngredient.agg(lambda s:' | '.join(sorted(set(s)))).to_dict()
    alias_mask = evidence.method.fillna('').str.contains('drugsatfda_product_alias')
    evidence.loc[alias_mask,'drugsatfda_product_active_ingredients'] = evidence.loc[alias_mask,'raw_drugname'].map(
        lambda v:lookup.get(normalize_name(v), lookup.get(cleaned_product_name(v),''))
    )
    summaries.update({
        'candidates':len(f), 'frozen_members':int(f.locked_member.sum()),
        'strict_members':int(f.all_candidate_strict_cases.ge(20).sum()), 'original_count_sum':int(f.original_eligibility_cases.sum()),
        'strict_count_sum':int(f.all_candidate_strict_cases.sum()), 'final_count_sum':int(f.final_model_cases.sum()),
        'strict_threshold_status':{k:int(f.strict_threshold_status.eq(k).sum()) for k in ('up','down','unchanged')},
        'final_threshold_down':int(f.final_threshold_status.eq('down').sum()), 's6_replay_mapping':replay_summary,
        'scan':json.loads((CACHE/f'{cohort}_scan_complete.json').read_text(encoding='utf-8')),
        'products_file':product_config['drugs_at_fda_identity_crosswalk']['input'],
        'products_sha256':hashlib.sha256(product_path.read_bytes()).hexdigest(),
    })
    snapshot = json.loads((FROZEN/f'{cohort}_snapshot_report.json').read_text())
    summaries['s6_frozen_mapping'] = {
        'copied_original_exact':snapshot['prior_mapping']['prior_drug_case_rows'],
        'recovered_asof_version':snapshot['recovered_mapping']['recovered_drug_case_rows']
    }
    if cohort=='target':
        repair = json.loads((FROZEN/'target_reaction_repair_report.json').read_text())
        summaries['target_reaction_repair'] = dict(official_quarters=repair['official_quarters'],
             total_drug_cases_after=repair['total_drug_cases'], total_drug_cases_before=snapshot['drug_case_rows'])
        assert summaries['final_count_sum'] == repair['total_drug_cases'] == snapshot['drug_case_rows']
    return f, evidence, summaries


def main():
    require_gate()
    items = {name:audit(name) for name in SPEC['cohorts']}
    both = pd.concat([val[0] for val in items.values()], ignore_index=True)
    cross = both[both.strict_threshold_status.ne('unchanged') | both.final_threshold_status.eq('down')]
    cross.to_csv(OUT/'threshold_crossers.csv', index=False, encoding='utf-8-sig')
    evidence = pd.concat([val[1] for val in items.values()], ignore_index=True)
    locators = {
        'global_latest_after_cutoff':'build_target_identity_and_faers_panel.py:169–175; build_source_identity_and_faers_panel.py:196–206; build_snapshot_panels.py:121–174',
        'legacy_excludes_identity_conflict':'build_faers_history_evidence.py:1137–1187; build_snapshot_panels.py:121–174',
        'legacy_excludes_tied_latest':'build_faers_history_evidence.py:1188–1232; build_snapshot_panels.py:121–174',
        'different_selected_versions_other':'build_faers_history_evidence.py:1174–1232; build_snapshot_panels.py:121–174',
        'case_membership_difference_unresolved':'Read-only raw report and candidate identity comparison',
        's6_case_wide_recovery_guard':'build_snapshot_panels.py:246–247',
        's6_global_latest_version_not_rescanned':'build_snapshot_panels.py:250–258',
        'original_frozen_vs_replay_unresolved':'Frozen original CSV compared against fresh replay of scan_primary_suspects',
        's6_frozen_vs_replay_unresolved':'Frozen snapshot versus fresh replay of copy_prior_mapping/recover_snapshot_mapping',
    }
    evidence['code_locator'] = evidence.cause.map(locators)
    assert evidence.code_locator.notna().all()
    fields = ['cohort',ID,'compound_names','state','label_v2','cause','direction','affected_case_count']
    evidence = evidence[fields + evidence.columns.drop(fields).tolist()].sort_values(['cohort',ID,'cause','method'])
    evidence.to_csv(OUT/'discrepancy_causes.csv',index=False,encoding='utf-8-sig')
    grouped = evidence.groupby(['cohort','cause','direction'], dropna=False)
    summary = grouped.agg(drugs=(ID,'nunique'),case_drug_rows=('affected_case_count','sum')).reset_index()
    write_json(OUT/'audit_summary.json', {
        'cohorts':{name:val[2] for name,val in items.items()},
        'cause_summary':summary.to_dict('records'),
        'lexicon_findings': {'application':'Both original eligibility builders and the WP4 strict replay use the same cohort-specific identity builders and specified local Drugs@FDA Products snapshot.',
                              'method_locator':'faers_drug_identity.py:178–192,226–293,296–360',
                              'reaction_locator':'repair_target_reactions.py:162–239',
                              'case_count_intervals':'Exact enumeration of the frozen candidate census; intervals apply to performance and review sensitivity.'}
    })


if __name__=='__main__':
    main()
