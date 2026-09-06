#!/usr/bin/env python
"""Build strict as-of FAERS snapshots for the frozen 812/264 cohorts.

The previous expanded panels selected cases from an all-history ``latest_cases``
table.  That is appropriate for a present-day database but not for temporal
validation: a case updated after a historical cutoff disappears from the old
snapshot.  This builder retains the frozen drug membership while selecting the
unique report version that was visible at each cohort's information cutoff.

The output deliberately contains no model fitting and never changes cohort
membership.  It emits two time axes: first case visibility and arrival of the
selected latest-visible version.  Standard all-FAERS ROR, PRR and BCPNN IC025
are computed against the same as-of background.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any, Iterable

import numpy as np
import pandas as pd


WORKSPACE = next(
    p for p in [*Path(__file__).resolve().parents]
    if (p / "02_REPRODUCIBILITY_PROJECT/scripts").is_dir()
)
PROJECT = WORKSPACE / "02_REPRODUCIBILITY_PROJECT"
LEGACY_SCRIPTS = PROJECT / "work/report_only_cohort_rebuild_v1/scripts"
for candidate in (PROJECT / "scripts", LEGACY_SCRIPTS):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from build_faers_2004_2025_dynamic_panel import load_terms
from build_faers_ic025_feature_v1 import bcpnn_ic025, normalize_match_text
import build_source_identity_and_faers_panel as source_builder
import build_target_identity_and_faers_panel as target_builder


ROOT = PROJECT / "work/cohort_812_264_full_feature_upgrade_v2"
OUTPUT = ROOT / "outputs"
CACHE = ROOT / "cache"
REBUILD = PROJECT / "work/report_only_cohort_rebuild_v1/outputs"
SOURCE_ENDPOINT = REBUILD / "source_2015q4_analysis_table.csv"
TARGET_ENDPOINT = REBUILD / "target_2022q4_analysis_table.csv"
SOURCE_PRIOR_MAP = REBUILD / "source_faers_mapping.sqlite"
TARGET_PRIOR_MAP = REBUILD / "target_faers_mapping.sqlite"
FAERS = PROJECT / "dynamic_model_v1/faers_2016_2025/faers_2004_2025_target.sqlite"

SNAPSHOTS = {
    "source": {
        "cutoff": "2015Q4",
        "cutoff_ordinal": 47,
        "endpoint": SOURCE_ENDPOINT,
        "prior_map": SOURCE_PRIOR_MAP,
        "expected": 812,
    },
    "target": {
        "cutoff": "2022Q4",
        "cutoff_ordinal": 75,
        "endpoint": TARGET_ENDPOINT,
        "prior_map": TARGET_PRIOR_MAP,
        "expected": 264,
    },
}


def atomic_json(value: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def load_fixed_endpoint(path: Path, expected: int) -> pd.DataFrame:
    frame = pd.read_csv(path)
    conflict = frame["label_v2_conflict"].astype(str).str.casefold().eq("true")
    eligible = frame.loc[
        ~conflict & frame["state"].ge(0) & frame["cumulative_total_ps_cases"].ge(20)
    ].copy()
    eligible["analysis_active_moiety_id"] = eligible["analysis_active_moiety_id"].astype(str)
    eligible["state"] = eligible["state"].astype(int)
    if len(eligible) != expected or eligible["analysis_active_moiety_id"].duplicated().any():
        raise RuntimeError(f"Frozen cohort mismatch for {path}: {len(eligible)} != {expected}")
    return eligible.sort_values("analysis_active_moiety_id").reset_index(drop=True)


def connect_cache(path: Path, force: bool) -> sqlite3.Connection:
    if force:
        for candidate in (path, Path(str(path) + "-wal"), Path(str(path) + "-shm")):
            if candidate.exists():
                candidate.unlink()
    if path.exists():
        raise FileExistsError(f"Cache exists; use --force to rebuild: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=600)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute("PRAGMA cache_size=-524288")
    connection.execute("ATTACH DATABASE ? AS src", (str(FAERS.resolve()),))
    return connection


def materialize_snapshot_cases(
    connection: sqlite3.Connection, name: str, cutoff_ordinal: int
) -> dict[str, int]:
    print(f"[{name}] selecting unique case versions through ordinal {cutoff_ordinal}", flush=True)
    connection.executescript(
        f"""
        CREATE TEMP TABLE normalized_versions AS
        SELECT source_quarter, source_ordinal, source_schema, case_id, report_id,
               case_version, report_number, fda_dt, period_end,
               COUNT(*) AS exact_duplicate_count
        FROM src.case_versions
        WHERE source_ordinal <= {int(cutoff_ordinal)}
        GROUP BY source_quarter, source_ordinal, source_schema, case_id, report_id,
                 case_version, report_number, fda_dt, period_end;
        CREATE INDEX normalized_case ON normalized_versions(case_id);

        CREATE TEMP TABLE ranked_versions AS
        SELECT n.*,
               DENSE_RANK() OVER (
                   PARTITION BY case_id
                   ORDER BY fda_dt DESC, report_number DESC, source_ordinal DESC
               ) AS frozen_key_rank
        FROM normalized_versions n;
        CREATE INDEX ranked_case_rank ON ranked_versions(case_id, frozen_key_rank);

        CREATE TEMP TABLE snapshot_ties AS
        SELECT case_id, COUNT(*) AS tied_rows
        FROM ranked_versions
        WHERE frozen_key_rank=1
        GROUP BY case_id
        HAVING COUNT(*)>1;
        CREATE UNIQUE INDEX snapshot_tie_case ON snapshot_ties(case_id);

        CREATE TABLE snapshot_cases AS
        SELECT r.case_id, r.report_id, r.source_schema, r.case_version,
               r.report_number, r.fda_dt, r.source_quarter, r.source_ordinal,
               f.first_source_ordinal,
               printf('%04dQ%d', 2004 + f.first_source_ordinal/4,
                      (f.first_source_ordinal % 4)+1) AS first_source_quarter
        FROM ranked_versions r
        JOIN (
            SELECT case_id, MIN(source_ordinal) AS first_source_ordinal
            FROM normalized_versions GROUP BY case_id
        ) f ON f.case_id=r.case_id
        WHERE r.frozen_key_rank=1
          AND NOT EXISTS (SELECT 1 FROM snapshot_ties t WHERE t.case_id=r.case_id);
        CREATE UNIQUE INDEX snapshot_case_id ON snapshot_cases(case_id);
        CREATE INDEX snapshot_report ON snapshot_cases(source_quarter, report_id);
        """
    )
    connection.commit()
    return {
        "normalized_versions": int(connection.execute("SELECT COUNT(*) FROM normalized_versions").fetchone()[0]),
        "selected_cases": int(connection.execute("SELECT COUNT(*) FROM snapshot_cases").fetchone()[0]),
        "tied_cases_excluded": int(connection.execute("SELECT COUNT(*) FROM snapshot_ties").fetchone()[0]),
    }


def initialize_mapping_tables(connection: sqlite3.Connection, identities: Iterable[str]) -> None:
    connection.executescript(
        """
        CREATE TABLE cohort_identity (
            analysis_active_moiety_id TEXT PRIMARY KEY
        ) WITHOUT ROWID;
        CREATE TABLE drug_cases (
            source_quarter TEXT NOT NULL,
            report_id TEXT NOT NULL,
            case_id TEXT NOT NULL,
            first_source_quarter TEXT NOT NULL,
            first_source_ordinal INTEGER NOT NULL,
            analysis_active_moiety_id TEXT NOT NULL,
            mapping_method TEXT NOT NULL,
            mapping_origin TEXT NOT NULL,
            PRIMARY KEY(case_id, analysis_active_moiety_id)
        ) WITHOUT ROWID;
        CREATE INDEX drug_cases_report ON drug_cases(source_quarter, report_id);
        CREATE INDEX drug_cases_identity ON drug_cases(analysis_active_moiety_id, case_id);
        """
    )
    connection.executemany(
        "INSERT INTO cohort_identity VALUES (?)", [(str(value),) for value in sorted(identities)]
    )
    connection.commit()


def copy_prior_mapping(connection: sqlite3.Connection, prior_path: Path) -> dict[str, int]:
    connection.execute("ATTACH DATABASE ? AS prior", (str(prior_path.resolve()),))
    before = connection.total_changes
    connection.execute(
        """
        INSERT OR IGNORE INTO drug_cases
        SELECT m.source_quarter, m.report_id, m.case_id,
               s.first_source_quarter, s.first_source_ordinal,
               m.analysis_active_moiety_id, m.mapping_method, 'prior_exact_snapshot'
        FROM prior.mapped_drug_cases m
        JOIN snapshot_cases s
          ON s.case_id=m.case_id
         AND s.source_quarter=m.source_quarter
         AND s.report_id=m.report_id
        JOIN cohort_identity i
          ON i.analysis_active_moiety_id=m.analysis_active_moiety_id
        """
    )
    inserted = connection.total_changes - before
    connection.commit()
    matched_reports = int(
        connection.execute("SELECT COUNT(DISTINCT report_id) FROM drug_cases").fetchone()[0]
    )
    connection.execute("DETACH DATABASE prior")
    return {"prior_drug_case_rows": int(inserted), "prior_mapped_reports": matched_reports}


def recover_snapshot_mapping(
    connection: sqlite3.Connection,
    lexicon: Any,
) -> dict[str, int]:
    print("recovering PS mappings for report versions absent from the all-history map", flush=True)
    query = """
        SELECT p.source_quarter, p.report_id, s.case_id,
               s.first_source_quarter, s.first_source_ordinal,
               p.raw_drugname, p.raw_prod_ai
        FROM src.ps_drug_observations p
        JOIN snapshot_cases s
          ON s.source_quarter=p.source_quarter AND s.report_id=p.report_id
        WHERE NOT EXISTS (
            SELECT 1 FROM drug_cases d
            WHERE d.case_id=s.case_id
        )
          AND (
            NOT EXISTS (
                SELECT 1 FROM src.latest_cases l WHERE l.case_id=s.case_id
            )
            OR NOT EXISTS (
                SELECT 1 FROM src.latest_cases l
                WHERE l.case_id=s.case_id
                  AND l.source_quarter=s.source_quarter
                  AND l.report_id=s.report_id
            )
          )
        ORDER BY p.source_quarter, p.source_row_ordinal
    """
    allowed = {str(row[0]) for row in connection.execute("SELECT analysis_active_moiety_id FROM cohort_identity")}
    insert = """
        INSERT OR IGNORE INTO drug_cases VALUES (?,?,?,?,?,?,?,?)
    """
    audit: Counter[str] = Counter()
    batch: list[tuple[Any, ...]] = []
    cursor = connection.execute(query)
    while True:
        rows = cursor.fetchmany(50_000)
        if not rows:
            break
        for quarter, report_id, case_id, first_q, first_ord, drug_name, prod_ai in rows:
            audit["ps_rows_scanned"] += 1
            match = lexicon.map_row(drug_name, prod_ai)
            audit[f"mapping_status__{match.status}"] += 1
            if not (
                len(match.parents) == 1
                and match.component_count == 1
                and match.unmapped_component_count == 0
                and str(match.parents[0]) in allowed
            ):
                continue
            batch.append(
                (
                    str(quarter), str(report_id), str(case_id), str(first_q), int(first_ord),
                    str(match.parents[0]), str(match.method), "recovered_asof_version",
                )
            )
            if len(batch) >= 25_000:
                connection.executemany(insert, batch)
                batch.clear()
        if batch:
            connection.executemany(insert, batch)
            batch.clear()
        connection.commit()
        print(f"  recovered scan rows={audit['ps_rows_scanned']:,}", flush=True)
    audit["recovered_drug_case_rows"] = int(
        connection.execute("SELECT COUNT(*) FROM drug_cases WHERE mapping_origin='recovered_asof_version'").fetchone()[0]
    )
    return dict(audit)


def materialize_case_phenotype(connection: sqlite3.Connection, terms: set[str]) -> dict[str, int]:
    connection.executescript(
        """
        CREATE TABLE mapped_reports AS
        SELECT DISTINCT source_quarter, report_id FROM drug_cases;
        CREATE UNIQUE INDEX mapped_report_key ON mapped_reports(source_quarter, report_id);
        CREATE TABLE case_pt (
            case_id TEXT NOT NULL,
            pt TEXT NOT NULL,
            PRIMARY KEY(case_id, pt)
        ) WITHOUT ROWID;
        """
    )
    normalized = {normalize_match_text(value) for value in terms}
    insert: list[tuple[str, str]] = []
    cursor = connection.execute(
        """
        SELECT s.case_id, r.pt
        FROM src.reactions r
        JOIN mapped_reports m
          ON m.source_quarter=r.source_quarter AND m.report_id=r.report_id
        JOIN snapshot_cases s
          ON s.source_quarter=r.source_quarter AND s.report_id=r.report_id
        ORDER BY s.case_id
        """
    )
    reaction_rows = 0
    for case_id, pt in cursor:
        reaction_rows += 1
        normalized_pt = normalize_match_text(pt)
        if normalized_pt in normalized:
            insert.append((str(case_id), normalized_pt))
            if len(insert) >= 50_000:
                connection.executemany("INSERT OR IGNORE INTO case_pt VALUES (?,?)", insert)
                insert.clear()
    if insert:
        connection.executemany("INSERT OR IGNORE INTO case_pt VALUES (?,?)", insert)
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
    return {
        "mapped_reaction_rows": int(reaction_rows),
        "mapped_dili_cases": int(connection.execute("SELECT SUM(is_dili) FROM case_phenotype").fetchone()[0] or 0),
        "mapped_case_pt_rows": int(connection.execute("SELECT COUNT(*) FROM case_pt").fetchone()[0]),
    }


def compute_background(connection: sqlite3.Connection) -> dict[str, int]:
    values = connection.execute(
        """
        SELECT COUNT(*) AS N,
               SUM(CASE WHEN EXISTS (
                   SELECT 1 FROM src.reactions r
                   WHERE r.source_quarter=s.source_quarter AND r.report_id=s.report_id
               ) THEN 1 ELSE 0 END) AS with_reaction,
               SUM(CASE WHEN EXISTS (
                   SELECT 1 FROM src.ps_report_presence p
                   WHERE p.source_quarter=s.source_quarter AND p.report_id=s.report_id
               ) THEN 1 ELSE 0 END) AS with_ps,
               SUM(CASE WHEN EXISTS (
                   SELECT 1 FROM src.ps_report_presence p
                   WHERE p.source_quarter=s.source_quarter AND p.report_id=s.report_id
               ) AND EXISTS (
                   SELECT 1 FROM src.reactions r
                   WHERE r.source_quarter=s.source_quarter AND r.report_id=s.report_id
               ) THEN 1 ELSE 0 END) AS eligible
        FROM snapshot_cases s
        """
    ).fetchone()
    # Match the established IC contract: all latest-visible cases with at
    # least one PS drug and at least one reaction are the denominator.
    event = connection.execute(
        """
        SELECT COUNT(*) FROM snapshot_cases s
        WHERE EXISTS (
            SELECT 1 FROM src.ps_report_presence p
            WHERE p.source_quarter=s.source_quarter AND p.report_id=s.report_id
        )
          AND EXISTS (
            SELECT 1 FROM src.reactions r
            WHERE r.source_quarter=s.source_quarter AND r.report_id=s.report_id
              AND upper(trim(r.pt)) IN (
                  SELECT upper(pt) FROM frozen_term
              )
        )
        """
    ).fetchone()[0]
    return {
        "all_selected_cases": int(values[0]),
        "cases_with_reaction": int(values[1]),
        "cases_with_ps": int(values[2]),
        "background_N": int(values[3]),
        "background_hepatic_events": int(event),
    }


def disproportionality_table(
    connection: sqlite3.Connection,
    identities: list[str],
    background: dict[str, int],
) -> pd.DataFrame:
    counts = pd.read_sql_query(
        """
        SELECT d.analysis_active_moiety_id,
               COUNT(DISTINCT d.case_id) AS exposed_total,
               COUNT(DISTINCT CASE WHEN p.is_dili=1 THEN d.case_id END) AS exposed_dili
        FROM drug_cases d
        JOIN case_phenotype p ON p.case_id=d.case_id
        GROUP BY d.analysis_active_moiety_id
        """,
        connection,
    ).set_index("analysis_active_moiety_id")
    N = int(background["background_N"])
    E = int(background["background_hepatic_events"])
    rows: list[dict[str, Any]] = []
    for identity in identities:
        if identity in counts.index:
            n = int(counts.loc[identity, "exposed_total"])
            a = int(counts.loc[identity, "exposed_dili"])
        else:
            n = a = 0
        b, c, d = n - a, E - a, N - n - E + a
        if min(a, b, c, d) < 0:
            raise ArithmeticError(f"Invalid contingency for {identity}: {(a,b,c,d,N)}")
        aa, bb, cc, dd = (value + 0.5 for value in (a, b, c, d))
        log_ror = math.log(aa * dd / (bb * cc))
        se_log_ror = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
        prr = (aa / (aa + bb)) / (cc / (cc + dd))
        score = bcpnn_ic025(a, b, c, d)
        expected = n * E / N if N else 0.0
        rows.append(
            {
                "analysis_active_moiety_id": identity,
                "a_dili_exposed": a,
                "b_other_exposed": b,
                "c_dili_unexposed": c,
                "d_other_unexposed": d,
                "background_N": N,
                "background_dili": E,
                "ror_haldane": float(math.exp(log_ror)),
                "log_ror_haldane": float(log_ror),
                "log_ror_lower95": float(log_ror - 1.96 * se_log_ror),
                "prr_haldane": float(prr),
                "log_prr_haldane": float(math.log(prr)),
                "ic_expected": float(score["expected_ic"]),
                "ic025": float(score["ic025"]),
                "observed_expected_shrunk": float((a + 0.5) / (expected + 0.5)),
            }
        )
    return pd.DataFrame(rows)


def build_quarter_panel(
    connection: sqlite3.Connection,
    identities: list[str],
    cutoff_ordinal: int,
) -> pd.DataFrame:
    first = pd.read_sql_query(
        """
        SELECT d.analysis_active_moiety_id, d.first_source_ordinal AS quarter_index,
               COUNT(DISTINCT d.case_id) AS total_ps_cases,
               COUNT(DISTINCT CASE WHEN p.is_dili=1 THEN d.case_id END) AS dili_ps_cases,
               AVG(p.hepatic_pt_breadth) AS mean_hepatic_pt_breadth
        FROM drug_cases d JOIN case_phenotype p ON p.case_id=d.case_id
        GROUP BY d.analysis_active_moiety_id, d.first_source_ordinal
        """,
        connection,
    )
    version = pd.read_sql_query(
        """
        SELECT d.analysis_active_moiety_id, s.source_ordinal AS quarter_index,
               COUNT(DISTINCT d.case_id) AS version_total_ps_cases,
               COUNT(DISTINCT CASE WHEN p.is_dili=1 THEN d.case_id END) AS version_dili_ps_cases
        FROM drug_cases d
        JOIN snapshot_cases s ON s.case_id=d.case_id
        JOIN case_phenotype p ON p.case_id=d.case_id
        GROUP BY d.analysis_active_moiety_id, s.source_ordinal
        """,
        connection,
    )
    term = pd.read_sql_query(
        """
        SELECT d.analysis_active_moiety_id, d.first_source_ordinal AS quarter_index,
               COUNT(DISTINCT cp.pt) AS quarterly_hepatic_pt_diversity
        FROM drug_cases d JOIN case_pt cp ON cp.case_id=d.case_id
        GROUP BY d.analysis_active_moiety_id, d.first_source_ordinal
        """,
        connection,
    )
    grid = pd.MultiIndex.from_product(
        [identities, np.arange(cutoff_ordinal + 1, dtype=int)],
        names=["analysis_active_moiety_id", "quarter_index"],
    ).to_frame(index=False)
    frame = grid.merge(first, how="left", on=["analysis_active_moiety_id", "quarter_index"])
    frame = frame.merge(version, how="left", on=["analysis_active_moiety_id", "quarter_index"])
    frame = frame.merge(term, how="left", on=["analysis_active_moiety_id", "quarter_index"])
    count_columns = [
        "total_ps_cases", "dili_ps_cases", "version_total_ps_cases",
        "version_dili_ps_cases", "quarterly_hepatic_pt_diversity",
    ]
    frame[count_columns] = frame[count_columns].fillna(0).astype(np.int64)
    frame["mean_hepatic_pt_breadth"] = frame["mean_hepatic_pt_breadth"].fillna(0.0)
    frame["quarter"] = frame["quarter_index"].map(
        lambda value: f"{2004 + int(value)//4:04d}Q{int(value)%4 + 1}"
    )
    grouped = frame.groupby("analysis_active_moiety_id", sort=False)
    frame["cumulative_total_ps_cases"] = grouped["total_ps_cases"].cumsum()
    frame["cumulative_dili_ps_cases"] = grouped["dili_ps_cases"].cumsum()
    frame["log_total_cases"] = np.log1p(frame["cumulative_total_ps_cases"])
    frame["log_observed_dili"] = np.log1p(frame["cumulative_dili_ps_cases"])
    frame["raw_dili_log_rate"] = np.log(
        (frame["cumulative_dili_ps_cases"].to_numpy(float) + 0.5)
        / (frame["cumulative_total_ps_cases"].to_numpy(float) + 1.0)
    )
    return frame[
        ["analysis_active_moiety_id", "quarter", "quarter_index", *count_columns,
         "mean_hepatic_pt_breadth", "cumulative_total_ps_cases",
         "cumulative_dili_ps_cases", "log_total_cases", "log_observed_dili",
         "raw_dili_log_rate"]
    ]


def phenotype_composition(connection: sqlite3.Connection, identities: list[str]) -> pd.DataFrame:
    counts = pd.read_sql_query(
        """
        SELECT d.analysis_active_moiety_id, cp.pt, COUNT(DISTINCT d.case_id) AS case_count
        FROM drug_cases d JOIN case_pt cp ON cp.case_id=d.case_id
        GROUP BY d.analysis_active_moiety_id, cp.pt
        """,
        connection,
    )
    records: list[dict[str, Any]] = []
    for identity in identities:
        group = counts.loc[counts["analysis_active_moiety_id"].eq(identity)]
        values = group["case_count"].to_numpy(float)
        total = float(values.sum())
        if total:
            shares = values / total
            entropy = float(-(shares * np.log(shares)).sum())
            hhi = float(np.square(shares).sum())
            top_share = float(shares.max())
        else:
            entropy, hhi, top_share = 0.0, 1.0, 0.0
        records.append(
            {
                "analysis_active_moiety_id": identity,
                "hepatic_distinct_pt": int(len(group)),
                "hepatic_term_case_mentions": int(total),
                "hepatic_term_entropy": entropy,
                "hepatic_term_effective_diversity": float(math.exp(entropy)),
                "hepatic_term_hhi": hhi,
                "hepatic_top_term_share": top_share,
            }
        )
    return pd.DataFrame(records)


def run_snapshot(name: str, spec: dict[str, Any], force: bool) -> dict[str, Any]:
    endpoint = load_fixed_endpoint(Path(spec["endpoint"]), int(spec["expected"]))
    identities = endpoint["analysis_active_moiety_id"].astype(str).tolist()
    cache_path = CACHE / f"{name}_asof_{str(spec['cutoff']).lower()}.sqlite"
    connection = connect_cache(cache_path, force)
    started = datetime.now(timezone.utc)
    try:
        case_audit = materialize_snapshot_cases(connection, name, int(spec["cutoff_ordinal"]))
        initialize_mapping_tables(connection, identities)
        prior_audit = copy_prior_mapping(connection, Path(spec["prior_map"]))
        if name == "source":
            _, lexicon, _ = source_builder.build_identity_master()
        else:
            _, lexicon, _ = target_builder.build_identity_master()
        recovery_audit = recover_snapshot_mapping(connection, lexicon)
        terms = {normalize_match_text(value) for value in load_terms()}
        if len(terms) != 47:
            raise RuntimeError(f"Frozen hepatic term set has {len(terms)} terms, expected 47")
        connection.execute("CREATE TABLE frozen_term(pt TEXT PRIMARY KEY) WITHOUT ROWID")
        connection.executemany("INSERT INTO frozen_term VALUES (?)", [(value,) for value in sorted(terms)])
        phenotype_audit = materialize_case_phenotype(connection, terms)
        background = compute_background(connection)
        panel = build_quarter_panel(connection, identities, int(spec["cutoff_ordinal"]))
        disproportionality = disproportionality_table(connection, identities, background)
        composition = phenotype_composition(connection, identities)
        final = panel.loc[panel["quarter_index"].eq(int(spec["cutoff_ordinal"]))].copy()
        final = endpoint.drop(
            columns=[
                "quarter", "total_ps_cases", "dili_ps_cases", "quarter_index",
                "cumulative_total_ps_cases", "cumulative_dili_ps_cases",
                "log_total_cases", "log_observed_dili", "raw_dili_log_rate",
            ], errors="ignore"
        ).merge(final, on="analysis_active_moiety_id", validate="one_to_one")
        final = final.merge(disproportionality, on="analysis_active_moiety_id", validate="one_to_one")
        final = final.merge(composition, on="analysis_active_moiety_id", validate="one_to_one")
        if len(final) != int(spec["expected"]):
            raise RuntimeError(f"Final snapshot row mismatch: {len(final)}")
        mapped_identity_count = int(
            connection.execute("SELECT COUNT(DISTINCT analysis_active_moiety_id) FROM drug_cases").fetchone()[0]
        )
        zero_mapped = int((final["cumulative_total_ps_cases"] == 0).sum())
        report = {
            "snapshot": name,
            "cutoff": spec["cutoff"],
            "fixed_cohort_members": int(len(endpoint)),
            "fixed_state_counts": {str(k): int(v) for k, v in endpoint["state"].value_counts().sort_index().items()},
            "case_selection": case_audit,
            "prior_mapping": prior_audit,
            "recovered_mapping": recovery_audit,
            "phenotype": phenotype_audit,
            "background": background,
            "mapped_identities": mapped_identity_count,
            "identities_with_zero_asof_ps_cases": zero_mapped,
            "drug_case_rows": int(connection.execute("SELECT COUNT(*) FROM drug_cases").fetchone()[0]),
            "elapsed_seconds": (datetime.now(timezone.utc) - started).total_seconds(),
            "outputs": {
                "panel": str(OUTPUT / f"{name}_strict_snapshot_quarter_panel.parquet"),
                "analysis": str(OUTPUT / f"{name}_strict_snapshot_analysis.parquet"),
                "disproportionality": str(OUTPUT / f"{name}_strict_disproportionality.parquet"),
                "phenotype_composition": str(OUTPUT / f"{name}_hepatic_phenotype_composition.parquet"),
                "cache": str(cache_path),
            },
        }
        atomic_parquet(panel, OUTPUT / f"{name}_strict_snapshot_quarter_panel.parquet")
        atomic_parquet(final, OUTPUT / f"{name}_strict_snapshot_analysis.parquet")
        atomic_parquet(disproportionality, OUTPUT / f"{name}_strict_disproportionality.parquet")
        atomic_parquet(composition, OUTPUT / f"{name}_hepatic_phenotype_composition.parquet")
        atomic_json(report, OUTPUT / f"{name}_snapshot_report.json")
        return report
    finally:
        connection.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", choices=["source", "target", "all"], default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    selected = list(SNAPSHOTS) if args.snapshot == "all" else [args.snapshot]
    reports = {name: run_snapshot(name, SNAPSHOTS[name], args.force) for name in selected}
    if args.snapshot == "all":
        source_ids = set(load_fixed_endpoint(SOURCE_ENDPOINT, 812)["analysis_active_moiety_id"])
        target_ids = set(load_fixed_endpoint(TARGET_ENDPOINT, 264)["analysis_active_moiety_id"])
        if source_ids & target_ids:
            raise RuntimeError("Frozen source and target identity sets overlap")
        reports["combined"] = {
            "source_members": len(source_ids),
            "target_members": len(target_ids),
            "all_members": len(source_ids | target_ids),
            "identity_overlap": 0,
        }
    atomic_json(
        {"created_utc": datetime.now(timezone.utc).isoformat(), "reports": reports},
        OUTPUT / "snapshot_build_summary.json",
    )
    print(json.dumps(reports, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
