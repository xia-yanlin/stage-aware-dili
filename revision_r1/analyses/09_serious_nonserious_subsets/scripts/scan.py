"""Replay both strict cutoffs in one pass through each quarterly ZIP."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
ANALYSES = REPO_ROOT / "revision_r1/analyses"
MODULE = ANALYSES / "09_serious_nonserious_subsets"
RESULTS = MODULE / "results"
FROZEN_DATA = REPO_ROOT / "data/modeling_outputs"
import sys
sys.path.insert(0, str(REPO_ROOT / "revision_r1"))
from raw_inputs import raw_data_dir

from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import csv
from functools import lru_cache
import io
import json
import os
import sqlite3
import sys
from time import perf_counter
import zipfile

sys.dont_write_bytecode = True
WP = MODULE
REV = WP.parents[1]
PROJECT = raw_data_dir("dynamic_model_v1/faers_2016_2025/faers_2004_2025_target.sqlite")
OUT = RESULTS
CACHE = WP / "cache" / "seven_code"
WP3 = ANALYSES / '03_ablation_circularity'
UP = json.loads((WP3 / "scripts/spec.json").read_text(encoding="utf-8"))
DATA = FROZEN_DATA
REPO = REPO_ROOT
ID = "analysis_active_moiety_id"
COHORTS = {"source": 47, "target": 75}
SUBSETS = ("serious", "non_serious", "serious_ot_only")
DB = PROJECT / "dynamic_model_v1/faers_2016_2025/faers_2004_2025_target.sqlite"
sys.path[:0] = [str(DATA.parent / "scripts"), str(ANALYSES / '09_serious_nonserious_subsets' / 'scripts/severity')]
import audit_serious_subset as prior_audit
import numpy as np
import pandas as pd
import context_subset as context
from build_faers_ic025_feature_v1 import normalize_match_text

normalize_pt = lru_cache(maxsize=65536)(normalize_match_text)


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def attach(db, alias, path):
    db.execute(f"ATTACH DATABASE ? AS {alias}", (prior_audit.sqlite_readonly(path),))
    db.execute(f"PRAGMA {alias}.cache_size=-24576")


def snapshot(cohort):
    return ANALYSES / '04_lowcount_mapping' / f'cache/{cohort}.sqlite'


def shard_membership(cohort):
    with closing(sqlite3.connect(":memory:", uri=True)) as db:
        attach(db, "snap", snapshot(cohort))
        attach(db, "member", ANALYSES / '04_lowcount_mapping' / f'cache/eligibility/{cohort}_case_membership.sqlite')
        frame = pd.read_sql_query(
            f"""SELECT m.identity AS {ID}, m.quarter, m.report_id, m.case_id,
                       s.first_source_ordinal, s.source_ordinal AS version_source_ordinal
                FROM member.mapped m CROSS JOIN snap.snapshot_cases s
                ON m.case_id=s.case_id AND m.quarter=s.source_quarter AND m.report_id=s.report_id
                WHERE m.strict=1""", db)
        expected = db.execute("SELECT count(*) FROM member.mapped WHERE strict=1").fetchone()[0]
    assert len(frame) == expected
    assert not frame.duplicated([ID, "case_id"]).any()
    frozen = pd.read_parquet(DATA / f"{cohort}_strict_snapshot_analysis.parquet").set_index(ID)
    np.testing.assert_array_equal(frame.groupby(ID).size().reindex(frozen.index), frozen.cumulative_total_ps_cases)
    for quarter, group in frame.groupby("quarter"):
        group.drop(columns="quarter").to_parquet(CACHE / f"{cohort}_{quarter}_mapping.parquet", index=False)
    print(cohort, "membership matched", len(frame), flush=True)


def selected_rows(archive, member, audit, table, schema, reports):
    """Frozen CSV parsing, with dictionary creation restricted to relevant IDs."""
    field = "isr" if schema == "aers" else "primaryid"
    with archive.open(member) as raw:
        first = raw.readline()
        delim = context.detect_delimiter(first)
        names = next(csv.reader([first.decode("latin-1").rstrip("\r\n")], delimiter=delim))
        headers = [context.normalize_header(name) for name in names]
        report_pos = len(headers) - 1 - headers[::-1].index(field)
        strict = table == "reac"
        if strict and len(set(headers)) != len(headers):
            raise ValueError(f"Duplicate normalized REAC column: {member}")
        with io.TextIOWrapper(raw, encoding="latin-1", newline="") as stream:
            for values in csv.reader(stream, delimiter=delim):
                while len(values) > len(headers) and values[-1] == "":
                    values.pop()
                if len(values) > len(headers):
                    if strict:
                        raise ValueError(f"Surplus REAC fields: {member}")
                    key = f"{table}_malformed_rows_excluded"
                    audit[key] = audit.get(key, 0) + 1
                    continue
                if report_pos < len(values) and values[report_pos].strip() in reports:
                    row = dict.fromkeys(headers, "")
                    row.update(zip(headers, map(str.strip, values)))
                    yield row


context.selected_rows = selected_rows


def read_outcomes(archive, schema, by_report, audit):
    outcomes = {}
    member = context.find_table_member(archive, "outc")
    for row in selected_rows(archive, member, audit, "outc", schema, by_report):
        code = context.clean_code(context.first_present(row, "outc_cod", "outc_code"))
        report = context.first_present(row, "isr" if schema == "aers" else "primaryid")
        raw_case = context.first_present(row, "case" if schema == "aers" else "caseid")
        for case in by_report[report]:
            if code and (not raw_case or raw_case == case):
                outcomes.setdefault((report, case), set()).add(code)
    return outcomes


def subset_code(codes):
    return 1 if codes & (context.SERIOUS_CODES - {"OT"}) else 2 if "OT" in codes else 0


def historical_reactions(db, quarter, mapped_pairs, terms):
    """Original pre-2016 SQL background term test, exact matching for mapped PTs."""
    db.execute("CREATE TEMP TABLE wanted(report_id TEXT PRIMARY KEY) WITHOUT ROWID")
    db.executemany("INSERT INTO wanted VALUES (?)", ((r,) for r in {r for r, _ in mapped_pairs}))
    found = {}
    for report, pt in db.execute(
        """SELECT r.report_id,r.pt FROM wanted w CROSS JOIN src.reactions r
           ON r.source_quarter=? AND r.report_id=w.report_id""", (quarter,)
    ):
        pt = normalize_pt(pt)
        if pt in terms:
            found.setdefault(str(report), set()).add(pt)
    return found


def historical_background(db, alias, quarter):
    return db.execute(f"""
        SELECT s.report_id, s.case_id,
               EXISTS(SELECT 1 FROM src.reactions r WHERE r.source_quarter=s.source_quarter
                      AND r.report_id=s.report_id AND upper(trim(r.pt)) IN
                      (SELECT upper(pt) FROM {alias}.frozen_term))
        FROM {alias}.snapshot_cases s CROSS JOIN src.ps_report_presence p
        ON p.source_quarter=s.source_quarter AND p.report_id=s.report_id
        WHERE s.source_quarter=? AND EXISTS
            (SELECT 1 FROM src.reactions r WHERE r.source_quarter=s.source_quarter AND r.report_id=s.report_id)
        """, (quarter,))


def scan_quarter(job):
    quarter, path, schema = job
    dest = CACHE / f"{quarter}_scan.json"
    if dest.is_file():
        return json.loads(dest.read_text(encoding="utf-8"))
    started = perf_counter()
    index = (int(quarter[:4]) - 2004) * 4 + int(quarter[-1]) - 1
    audit = {}
    with closing(sqlite3.connect(":memory:", uri=True)) as db:
        db.execute("PRAGMA temp_store=MEMORY")
        attach(db, "src", DB)
        active = [name for name, cutoff in COHORTS.items() if index <= cutoff]
        mappings = {}
        selected = {}
        all_by_report = {}
        for cohort in active:
            attach(db, cohort, snapshot(cohort))
            mpath = CACHE / f"{cohort}_{quarter}_mapping.parquet"
            mappings[cohort] = pd.read_parquet(mpath) if mpath.is_file() else pd.DataFrame(
                columns=[ID, "report_id", "case_id", "first_source_ordinal", "version_source_ordinal"])
            if index < 48:
                rows = historical_background(db, cohort, quarter)
            else:
                rows = db.execute(
                    f"""SELECT s.report_id,s.case_id,0
                        FROM {cohort}.snapshot_cases s CROSS JOIN src.ps_report_presence p
                        ON p.source_quarter=s.source_quarter AND p.report_id=s.report_id
                        WHERE s.source_quarter=?""", (quarter,))
            selected[cohort] = {(str(report), str(case)): bool(event) for report, case, event in rows}
            for report, case in selected[cohort]:
                all_by_report.setdefault(report, set()).add(case)
        terms = frozenset(row[0] for row in db.execute("SELECT pt FROM target.frozen_term"))
        assert len(terms) == 47
        mapped_pairs, mapped_by_report = context.selected_pairs(mappings.values())
        for report, cases in mapped_by_report.items():
            all_by_report.setdefault(report, set()).update(cases)
        audit["sqlite_background_seconds"] = perf_counter() - started
        with zipfile.ZipFile(path) as archive:
            outcomes = read_outcomes(archive, schema, all_by_report, audit)
            outcome_membership = {pair: subset_code(codes) for pair, codes in outcomes.items()}
            if index < 48:
                mapped_terms = historical_reactions(db, quarter, mapped_pairs, terms)
            else:
                mapped_terms = {}
                reaction = {}
                member = context.find_table_member(archive, "reac")
                for row in selected_rows(archive, member, audit, "reac", schema, all_by_report):
                    report = row["primaryid"]
                    pt = normalize_pt(row.get("pt", ""))
                    event = pt in terms
                    reaction[report] = reaction.get(report, False) or event
                    if event and report in mapped_by_report:
                        mapped_terms.setdefault(report, set()).add(pt)
                selected["target"] = {
                    pair: reaction[pair[0]] for pair in selected["target"] if pair[0] in reaction
                }
            audit["pre_context_seconds"] = perf_counter() - started
            details, context_audit = context.scan_context(archive, schema, mapped_pairs, mapped_by_report, outcomes)
        audit.update(context_audit)
        backgrounds = {}
        for cohort in active:
            counts = np.zeros((3, 2), dtype=np.int64)
            for pair, event in selected[cohort].items():
                code = outcome_membership.get(pair, 0)
                counts[code, 0] += 1
                counts[code, 1] += event
            backgrounds[cohort] = counts.tolist()
            mapping = mappings[cohort].merge(details, on=["report_id", "case_id"], validate="many_to_one")
            assert len(mapping) == len(mappings[cohort])
            mapping["subset_code"] = [outcome_membership.get(pair, 0) for pair in
                                      mapping[["report_id", "case_id"]].itertuples(index=False, name=None)]
            mapping["is_dili"] = mapping.report_id.isin(mapped_terms).astype(int)
            short = mapping[[ID, "case_id", "first_source_ordinal", "version_source_ordinal",
                             "subset_code", "is_dili"]].copy()
            short.to_parquet(CACHE / f"{cohort}_{quarter}_cases.parquet", index=False)
            mapped_for_cohort = mapping.loc[mapping.is_dili.eq(1), ["case_id", "report_id"]].drop_duplicates()
            pts = [(case, pt) for case, report in mapped_for_cohort.itertuples(index=False)
                   for pt in sorted(mapped_terms[report])]
            pd.DataFrame(pts, columns=["case_id", "pt"]).to_parquet(
                CACHE / f"{cohort}_{quarter}_pt.parquet", index=False)
            axes = []
            for subset, keep in (("serious", mapping.subset_code.ne(0)),
                                 ("non_serious", mapping.subset_code.eq(0)),
                                 ("serious_ot_only", mapping.subset_code.eq(2))):
                for axis, tag in (("first_source_ordinal", "first_case_visibility"),
                                  ("version_source_ordinal", "selected_version_arrival")):
                    axes.append(context.aggregate_axis(mapping.loc[keep], axis).assign(time_axis=tag, subset=subset))
            pd.concat(axes, ignore_index=True).to_parquet(CACHE / f"{cohort}_{quarter}_context.parquet", index=False)
        result = dict(quarter=quarter, backgrounds=backgrounds, audit=audit, seconds=perf_counter()-started)
        save_json(dest, result)
    return result


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    baseline, _ = prior_audit.verify_baseline()
    save_json(OUT / "baseline.json", baseline)
    for cohort in COHORTS:
        if len(list(CACHE.glob(f"{cohort}_*_mapping.parquet"))) != COHORTS[cohort] + 1:
            shard_membership(cohort)
    context.PROJECT = PROJECT
    packages = context.package_paths()
    jobs = [(quarter, *packages[quarter]) for quarter in sorted(packages) if quarter <= "2022Q4"]
    assert len(jobs) == 76
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = []
        for result in pool.map(scan_quarter, jobs):
            rows.append(result)
            print(result["quarter"], result["backgrounds"], round(result["seconds"], 2), flush=True)
    save_json(OUT / "quarter_scan.json", rows)


if __name__ == "__main__":
    main()
