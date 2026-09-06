#!/usr/bin/env python
"""Restore complete 2016--2022 target reactions from official FAERS files.

The normalized all-history database has complete pre-2016 reactions but its
post-2015 reaction table is an earlier target-only subset.  Drug mapping and
case-version selection remain valid.  This script rereads official REAC files,
updates mapped-case hepatic phenotypes, rebuilds the all-FAERS as-of background,
and regenerates target outputs without changing the frozen 264 identities.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any
import zipfile

import pandas as pd


WORKSPACE = next(
    p for p in [*Path(__file__).resolve().parents]
    if (p / "02_REPRODUCIBILITY_PROJECT/scripts").is_dir()
)
PROJECT = WORKSPACE / "02_REPRODUCIBILITY_PROJECT"
LOCAL = PROJECT / "work/cohort_812_264_full_feature_upgrade_v2/scripts"
for candidate in (PROJECT / "scripts", LOCAL):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from build_faers_2004_2025_dynamic_panel import load_terms
from build_faers_ic025_feature_v1 import normalize_match_text
from faers_history_common import find_table_member, first_present, iter_ascii_rows
from build_snapshot_panels import (
    FAERS,
    OUTPUT,
    CACHE,
    TARGET_ENDPOINT,
    atomic_json,
    atomic_parquet,
    build_quarter_panel,
    disproportionality_table,
    load_fixed_endpoint,
    phenotype_composition,
)


MANIFEST = PROJECT / "dynamic_model_v1/faers_2016_2025/manifest.json"
CACHE_PATH = CACHE / "target_asof_2022q4.sqlite"


def package_paths() -> dict[str, Path]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    result: dict[str, Path] = {}
    for row in manifest["packages"]:
        quarter = str(row["period"]).upper()
        if "2016Q1" <= quarter <= "2022Q4":
            path = Path(str(row["path"]))
            if not path.is_absolute():
                path = PROJECT / path
            if not path.is_file():
                raise FileNotFoundError(path)
            result[quarter] = path
    expected = [f"{year}Q{quarter}" for year in range(2016, 2023) for quarter in range(1, 5)]
    if sorted(result) != expected:
        raise RuntimeError("Incomplete 2016Q1--2022Q4 package sequence")
    return result


def scan_quarter(
    connection: sqlite3.Connection,
    quarter: str,
    path: Path,
    terms: frozenset[str],
) -> dict[str, int | str]:
    selected = {
        str(report): (str(case), int(has_ps))
        for report, case, has_ps in connection.execute(
            """
            SELECT s.report_id, s.case_id,
                   CASE WHEN p.report_id IS NULL THEN 0 ELSE 1 END AS has_ps
            FROM snapshot_cases s
            LEFT JOIN src.ps_report_presence p
              ON p.source_quarter=s.source_quarter AND p.report_id=s.report_id
            WHERE s.source_quarter=?
            """,
            (quarter,),
        )
    }
    mapped = {
        str(report): str(case)
        for report, case in connection.execute(
            "SELECT DISTINCT report_id, case_id FROM drug_cases WHERE source_quarter=?",
            (quarter,),
        )
    }
    reaction_cases: set[str] = set()
    event_cases: set[str] = set()
    mapped_terms: set[tuple[str, str]] = set()
    raw_rows = selected_rows = 0
    with zipfile.ZipFile(path) as archive:
        member = find_table_member(archive, "reac")
        _, rows = iter_ascii_rows(archive, member)
        for row in rows:
            raw_rows += 1
            report_id = first_present(row, "primaryid")
            selected_value = selected.get(report_id)
            if selected_value is None:
                continue
            selected_rows += 1
            case_id, _ = selected_value
            reaction_cases.add(case_id)
            pt = normalize_match_text(first_present(row, "pt"))
            if pt in terms:
                event_cases.add(case_id)
                mapped_case = mapped.get(report_id)
                if mapped_case is not None:
                    mapped_terms.add((mapped_case, pt))
    background_reaction = sum(selected[report][1] for report, (case, _) in selected.items() if case in reaction_cases)
    background_event = sum(selected[report][1] for report, (case, _) in selected.items() if case in event_cases)
    connection.executemany("INSERT OR IGNORE INTO case_pt VALUES (?,?)", sorted(mapped_terms))
    connection.commit()
    return {
        "quarter": quarter,
        "selected_cases": len(selected),
        "mapped_reports": len(mapped),
        "raw_reaction_rows": raw_rows,
        "selected_reaction_rows": selected_rows,
        "background_cases_with_ps_and_reaction": int(background_reaction),
        "background_hepatic_cases_with_ps_and_reaction": int(background_event),
        "mapped_hepatic_cases": len({case for case, _ in mapped_terms}),
        "mapped_case_pt_rows": len(mapped_terms),
    }


def pre2016_background(connection: sqlite3.Connection) -> dict[str, int]:
    row = connection.execute(
        """
        SELECT COUNT(*),
               SUM(CASE WHEN EXISTS (
                   SELECT 1 FROM src.reactions r
                   WHERE r.source_quarter=s.source_quarter AND r.report_id=s.report_id
                     AND upper(trim(r.pt)) IN (SELECT upper(pt) FROM frozen_term)
               ) THEN 1 ELSE 0 END)
        FROM snapshot_cases s
        JOIN src.ps_report_presence p
          ON p.source_quarter=s.source_quarter AND p.report_id=s.report_id
        WHERE s.source_ordinal<=47
          AND EXISTS (
              SELECT 1 FROM src.reactions r
              WHERE r.source_quarter=s.source_quarter AND r.report_id=s.report_id
          )
        """
    ).fetchone()
    return {"background_N": int(row[0]), "background_hepatic_events": int(row[1])}


def main() -> int:
    if not CACHE_PATH.is_file():
        raise FileNotFoundError(CACHE_PATH)
    connection = sqlite3.connect(CACHE_PATH, timeout=600)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("ATTACH DATABASE ? AS src", (str(FAERS.resolve()),))
    try:
        terms = frozenset(normalize_match_text(value) for value in load_terms())
        if len(terms) != 47:
            raise RuntimeError("Frozen hepatic term count changed")
        connection.execute(
            """
            DELETE FROM case_pt WHERE case_id IN (
                SELECT case_id FROM snapshot_cases WHERE source_ordinal>=48
            )
            """
        )
        connection.commit()
        audits = [
            scan_quarter(connection, quarter, path, terms)
            for quarter, path in sorted(package_paths().items())
        ]
        connection.execute("DROP TABLE case_phenotype")
        connection.executescript(
            """
            CREATE TABLE case_phenotype AS
            SELECT s.case_id,
                   CASE WHEN p.case_id IS NULL THEN 0 ELSE 1 END AS is_dili,
                   COUNT(p.pt) AS hepatic_pt_breadth
            FROM snapshot_cases s
            LEFT JOIN case_pt p ON p.case_id=s.case_id
            GROUP BY s.case_id;
            CREATE UNIQUE INDEX case_phenotype_id ON case_phenotype(case_id);
            """
        )
        connection.commit()
        earlier = pre2016_background(connection)
        background = {
            "background_N": earlier["background_N"]
            + sum(int(row["background_cases_with_ps_and_reaction"]) for row in audits),
            "background_hepatic_events": earlier["background_hepatic_events"]
            + sum(int(row["background_hepatic_cases_with_ps_and_reaction"]) for row in audits),
            "pre2016_background_N": earlier["background_N"],
            "pre2016_background_hepatic_events": earlier["background_hepatic_events"],
            "post2015_background_N": sum(int(row["background_cases_with_ps_and_reaction"]) for row in audits),
            "post2015_background_hepatic_events": sum(int(row["background_hepatic_cases_with_ps_and_reaction"]) for row in audits),
        }
        endpoint = load_fixed_endpoint(TARGET_ENDPOINT, 264)
        identities = endpoint["analysis_active_moiety_id"].astype(str).tolist()
        panel = build_quarter_panel(connection, identities, 75)
        disproportionality = disproportionality_table(connection, identities, background)
        composition = phenotype_composition(connection, identities)
        final = panel.loc[panel["quarter_index"].eq(75)].copy()
        final = endpoint.drop(
            columns=[
                "quarter", "total_ps_cases", "dili_ps_cases", "quarter_index",
                "cumulative_total_ps_cases", "cumulative_dili_ps_cases",
                "log_total_cases", "log_observed_dili", "raw_dili_log_rate",
            ], errors="ignore"
        ).merge(final, on="analysis_active_moiety_id", validate="one_to_one")
        final = final.merge(disproportionality, on="analysis_active_moiety_id", validate="one_to_one")
        final = final.merge(composition, on="analysis_active_moiety_id", validate="one_to_one")
        atomic_parquet(panel, OUTPUT / "target_strict_snapshot_quarter_panel.parquet")
        atomic_parquet(final, OUTPUT / "target_strict_snapshot_analysis.parquet")
        atomic_parquet(disproportionality, OUTPUT / "target_strict_disproportionality.parquet")
        atomic_parquet(composition, OUTPUT / "target_hepatic_phenotype_composition.parquet")
        report = {
            "repair": "official post-2015 REAC restoration",
            "official_quarters": len(audits),
            "quarter_audit": audits,
            "background": background,
            "mapped_dili_cases": int(connection.execute(
                "SELECT COUNT(DISTINCT d.case_id) FROM drug_cases d JOIN case_phenotype p ON p.case_id=d.case_id WHERE p.is_dili=1"
            ).fetchone()[0]),
            "mapped_case_pt_rows": int(connection.execute("SELECT COUNT(*) FROM case_pt").fetchone()[0]),
            "fixed_members": len(final),
            "total_drug_cases": int(final["cumulative_total_ps_cases"].sum()),
            "total_dili_drug_cases": int(final["cumulative_dili_ps_cases"].sum()),
        }
        atomic_json(report, OUTPUT / "target_reaction_repair_report.json")
        print(json.dumps({key: report[key] for key in ["background", "mapped_dili_cases", "mapped_case_pt_rows", "fixed_members", "total_drug_cases", "total_dili_drug_cases"]}, ensure_ascii=False, indent=2))
    finally:
        connection.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
