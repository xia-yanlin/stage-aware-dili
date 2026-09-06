#!/usr/bin/env python
"""Build an isolated, structure-independent legacy DILIrank FAERS panel.

The program remaps the normalized historical FAERS primary-suspect drug rows
to every DILIrank 1.0 active-moiety identity. It reads the frozen normalized
SQLite database but writes only inside the isolated rebuild output directory.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd


WORKSPACE_ROOT = next(
    candidate
    for candidate in [*Path(__file__).resolve().parents]
    if (candidate / "02_REPRODUCIBILITY_PROJECT/scripts").exists()
)
PROJECT_ROOT = WORKSPACE_ROOT / "02_REPRODUCIBILITY_PROJECT"
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from build_faers_2004_2025_dynamic_panel import load_terms
from build_faers_ic025_feature_v1 import normalize_match_text
from faers_drug_identity import (
    TARGET_SAFE_COLUMNS,
    TargetLexicon,
    build_drugsatfda_aliases,
    target_parent_id,
)


WORK_ROOT = PROJECT_ROOT / "work/report_only_cohort_rebuild_v1"
OUTPUT = WORK_ROOT / "outputs"
TEMPORAL = PROJECT_ROOT / "data/processed/dilirank_temporal_benchmark.parquet"
HISTORY_CONFIG = PROJECT_ROOT / "configs/faers_history_evidence_protocol_v1.json"
NORMALIZED = PROJECT_ROOT / (
    "work/faers_history_evidence/staging/"
    "faers_history_evidence_v1_formal_attempt_002/faers_history_normalized.sqlite"
)
OLD_PANEL = PROJECT_ROOT / "dynamic_model_v1/data/faers_dili_visibility_quarter_panel.parquet"

LABEL_TO_STATE = {
    "no-dili-concern": 0,
    "ambiguous-dili-concern": 1,
    "less-dili-concern": 2,
    "most-dili-concern": 2,
}


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def atomic_json(payload: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def joined(values: pd.Series) -> str:
    return "|".join(sorted({str(value).strip() for value in values if str(value).strip()}))


def unique_label(values: pd.Series) -> str:
    labels = sorted({str(value).strip() for value in values if str(value).strip()})
    return labels[0] if len(labels) == 1 else ""


def build_identity_master() -> tuple[pd.DataFrame, TargetLexicon, dict[str, int]]:
    temporal = pd.read_parquet(TEMPORAL)
    legacy = temporal.loc[temporal["cohort"].astype(str).eq("development")].copy()
    if len(legacy) != 1036:
        raise RuntimeError(f"Expected 1,036 legacy rows, found {len(legacy)}")

    safe = legacy[TARGET_SAFE_COLUMNS].fillna("").astype(str)
    legacy["analysis_active_moiety_id"] = [
        target_parent_id(row) for row in safe.to_dict(orient="records")
    ]
    rows: list[dict[str, object]] = []
    for identity, group in legacy.groupby("analysis_active_moiety_id", sort=True):
        v1 = unique_label(group["label_v1"])
        v2 = unique_label(group["label_v2"])
        rows.append(
            {
                "analysis_active_moiety_id": str(identity),
                "identity_type": str(identity).split(":", 1)[0],
                "parent_structure_id": joined(group["parent_structure_id"]),
                "registry_drug_ids": joined(group["registry_drug_id"]),
                "ltkb_ids": joined(group["ltkb_id"]),
                "compound_names": joined(group["compound_name"]),
                "label_v1": v1,
                "label_v2": v2,
                "label_v1_conflict": not bool(v1),
                "label_v2_conflict": not bool(v2),
                "state": LABEL_TO_STATE.get(v2, -1),
                "alias_rows": int(len(group)),
            }
        )
    master = pd.DataFrame(rows)
    if len(master) != 1029:
        raise RuntimeError(f"Expected 1,029 collapsed identities, found {len(master)}")
    if int(master["label_v2_conflict"].sum()) != 1:
        raise RuntimeError("Expected exactly one v2 label-conflicting identity")

    lexicon = TargetLexicon(safe)
    config = json.loads(HISTORY_CONFIG.read_text(encoding="utf-8"))
    product_path = PROJECT_ROOT / str(
        config["drugs_at_fda_identity_crosswalk"]["input"]
    )
    products = pd.read_csv(
        product_path,
        sep="\t",
        dtype=str,
        keep_default_na=False,
        usecols=["DrugName", "ActiveIngredient"],
    )[["DrugName", "ActiveIngredient"]]
    aliases, alias_audit = build_drugsatfda_aliases(products, lexicon)
    lexicon.install_product_aliases(aliases)
    return master, lexicon, alias_audit


def initialize_mapping_database(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path, timeout=300)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.executescript(
        """
        CREATE TABLE mapped_drug_cases (
            source_quarter TEXT NOT NULL,
            report_id TEXT NOT NULL,
            case_id TEXT NOT NULL,
            analysis_active_moiety_id TEXT NOT NULL,
            mapping_method TEXT NOT NULL,
            PRIMARY KEY (
                source_quarter, report_id, case_id, analysis_active_moiety_id
            )
        );
        CREATE INDEX idx_mapped_quarter_report
            ON mapped_drug_cases(source_quarter, report_id);
        CREATE TABLE dili_reports (
            source_quarter TEXT NOT NULL,
            report_id TEXT NOT NULL,
            PRIMARY KEY (source_quarter, report_id)
        );
        """
    )
    return connection


def quarter_values() -> list[str]:
    return [
        f"{year}Q{quarter}"
        for year in range(2004, 2016)
        for quarter in range(1, 5)
    ]


def scan_primary_suspects(
    source: sqlite3.Connection,
    destination: sqlite3.Connection,
    lexicon: TargetLexicon,
    quarters: list[str] | None = None,
) -> dict[str, object]:
    audit: Counter[str] = Counter()
    quarterly: list[dict[str, int | str]] = []
    insert_sql = """
        INSERT OR IGNORE INTO mapped_drug_cases
        (source_quarter, report_id, case_id, analysis_active_moiety_id, mapping_method)
        VALUES (?, ?, ?, ?, ?)
    """
    query = """
        SELECT p.report_id, l.case_id, p.raw_drugname, p.raw_prod_ai
        FROM ps_drug_observations AS p
        JOIN latest_cases AS l
          ON l.source_quarter = p.source_quarter
         AND l.report_id = p.report_id
        WHERE p.source_quarter = ?
        ORDER BY p.source_row_ordinal
    """
    for quarter in quarters or quarter_values():
        before = destination.total_changes
        rows_seen = 0
        eligible_rows = 0
        batch: list[tuple[str, str, str, str, str]] = []
        cursor = source.execute(query, (quarter,))
        while True:
            records = cursor.fetchmany(50_000)
            if not records:
                break
            for report_id, case_id, drug_name, product_active_ingredient in records:
                rows_seen += 1
                match = lexicon.map_row(drug_name, product_active_ingredient)
                audit[f"status:{match.status}"] += 1
                audit[f"method:{match.method}"] += 1
                if not (
                    len(match.parents) == 1
                    and match.component_count == 1
                    and match.unmapped_component_count == 0
                ):
                    continue
                eligible_rows += 1
                batch.append(
                    (
                        quarter,
                        str(report_id),
                        str(case_id),
                        str(match.parents[0]),
                        str(match.method),
                    )
                )
                if len(batch) >= 20_000:
                    destination.executemany(insert_sql, batch)
                    batch.clear()
            if batch:
                destination.executemany(insert_sql, batch)
                batch.clear()
        destination.commit()
        inserted = destination.total_changes - before
        quarterly.append(
            {
                "quarter": quarter,
                "latest_primary_suspect_rows_seen": rows_seen,
                "identity_eligible_rows": eligible_rows,
                "unique_drug_case_mappings_inserted": inserted,
            }
        )
        print(
            f"identity {quarter}: seen={rows_seen:,} eligible={eligible_rows:,} "
            f"inserted={inserted:,}",
            flush=True,
        )
    return {"aggregate": dict(sorted(audit.items())), "quarterly": quarterly}


def identify_dili_reports(
    source: sqlite3.Connection,
    destination: sqlite3.Connection,
    terms: frozenset[str],
    quarters: list[str] | None = None,
) -> list[dict[str, int | str]]:
    quarterly: list[dict[str, int | str]] = []
    insert_sql = "INSERT OR IGNORE INTO dili_reports VALUES (?, ?)"
    for quarter in quarters or quarter_values():
        report_ids = [
            str(row[0])
            for row in destination.execute(
                "SELECT DISTINCT report_id FROM mapped_drug_cases "
                "WHERE source_quarter = ? ORDER BY report_id",
                (quarter,),
            )
        ]
        positive: set[str] = set()
        for start in range(0, len(report_ids), 800):
            chunk = report_ids[start : start + 800]
            placeholders = ",".join("?" for _ in chunk)
            query = (
                "SELECT report_id, pt FROM reactions WHERE source_quarter = ? "
                f"AND report_id IN ({placeholders})"
            )
            for report_id, pt in source.execute(query, [quarter, *chunk]):
                if normalize_match_text(pt) in terms:
                    positive.add(str(report_id))
        destination.executemany(
            insert_sql, [(quarter, report_id) for report_id in sorted(positive)]
        )
        destination.commit()
        quarterly.append(
            {
                "quarter": quarter,
                "mapped_reports": len(report_ids),
                "dili_reports": len(positive),
            }
        )
        print(
            f"reaction {quarter}: mapped_reports={len(report_ids):,} "
            f"dili_reports={len(positive):,}",
            flush=True,
        )
    return quarterly


def build_panel(
    destination: sqlite3.Connection,
    master: pd.DataFrame,
    quarters: list[str] | None = None,
) -> pd.DataFrame:
    selected_quarters = quarters or quarter_values()
    counts = pd.read_sql_query(
        """
        SELECT m.analysis_active_moiety_id,
               m.source_quarter AS quarter,
               COUNT(DISTINCT m.case_id) AS total_ps_cases,
               COUNT(DISTINCT CASE WHEN d.report_id IS NOT NULL THEN m.case_id END)
                   AS dili_ps_cases
        FROM mapped_drug_cases AS m
        LEFT JOIN dili_reports AS d
          ON d.source_quarter = m.source_quarter
         AND d.report_id = m.report_id
        GROUP BY m.analysis_active_moiety_id, m.source_quarter
        """,
        destination,
    )
    grid = pd.MultiIndex.from_product(
        [master["analysis_active_moiety_id"].tolist(), selected_quarters],
        names=["analysis_active_moiety_id", "quarter"],
    ).to_frame(index=False)
    panel = grid.merge(
        counts,
        on=["analysis_active_moiety_id", "quarter"],
        how="left",
        validate="one_to_one",
    )
    panel[["total_ps_cases", "dili_ps_cases"]] = panel[
        ["total_ps_cases", "dili_ps_cases"]
    ].fillna(0).astype(np.int64)
    if (panel["dili_ps_cases"] > panel["total_ps_cases"]).any():
        raise RuntimeError("DILI case count exceeds total primary-suspect count")
    panel["quarter_index"] = panel["quarter"].map(
        {quarter: index for index, quarter in enumerate(selected_quarters)}
    )
    grouped = panel.groupby("analysis_active_moiety_id", sort=False)
    panel["cumulative_total_ps_cases"] = grouped["total_ps_cases"].cumsum()
    panel["cumulative_dili_ps_cases"] = grouped["dili_ps_cases"].cumsum()
    panel["log_total_cases"] = np.log1p(panel["cumulative_total_ps_cases"])
    panel["log_observed_dili"] = np.log1p(panel["cumulative_dili_ps_cases"])
    panel["raw_dili_log_rate"] = np.log(
        (panel["cumulative_dili_ps_cases"].to_numpy(float) + 0.5)
        / (panel["cumulative_total_ps_cases"].to_numpy(float) + 1.0)
    )
    return panel


def overlap_validation(panel: pd.DataFrame) -> dict[str, object]:
    if not OLD_PANEL.exists():
        return {"status": "OLD_PANEL_NOT_FOUND"}
    old = pd.read_parquet(OLD_PANEL)[
        ["analysis_active_moiety_id", "quarter", "total_ps_cases", "dili_ps_cases"]
    ]
    joined = old.merge(
        panel[
            ["analysis_active_moiety_id", "quarter", "total_ps_cases", "dili_ps_cases"]
        ],
        on=["analysis_active_moiety_id", "quarter"],
        suffixes=("_old479", "_full1029"),
        validate="one_to_one",
    )
    total_difference = (
        joined["total_ps_cases_full1029"] - joined["total_ps_cases_old479"]
    )
    dili_difference = (
        joined["dili_ps_cases_full1029"] - joined["dili_ps_cases_old479"]
    )
    return {
        "overlap_rows": int(len(joined)),
        "overlap_identities": int(joined["analysis_active_moiety_id"].nunique()),
        "total_cells_equal": int(total_difference.eq(0).sum()),
        "dili_cells_equal": int(dili_difference.eq(0).sum()),
        "total_net_difference": int(total_difference.sum()),
        "dili_net_difference": int(dili_difference.sum()),
        "note": (
            "Differences are expected when adding the full DILIrank lexicon makes an "
            "alias non-unique; they must be audited rather than forced to zero."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--identity-only",
        action="store_true",
        help="write the identity master and stop before scanning FAERS",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace outputs only inside the isolated rebuild directory",
    )
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    master, lexicon, alias_audit = build_identity_master()
    master_path = OUTPUT / "source_identity_master_1029.csv"
    atomic_csv(master, master_path)
    identity_summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "raw_legacy_rows": 1036,
        "collapsed_identities": int(len(master)),
        "v2_label_conflicts": int(master["label_v2_conflict"].sum()),
        "modeling_candidates": int((~master["label_v2_conflict"]).sum()),
        "identity_type_counts": master["identity_type"].value_counts().to_dict(),
        "v2_state_counts_nonconflicting": master.loc[
            ~master["label_v2_conflict"], "state"
        ].value_counts().sort_index().to_dict(),
        "v1_label_counts_nonconflicting": master.loc[
            ~master["label_v1_conflict"], "label_v1"
        ].value_counts().to_dict(),
        "v2_label_counts_nonconflicting": master.loc[
            ~master["label_v2_conflict"], "label_v2"
        ].value_counts().to_dict(),
        "drugsatfda_alias_audit": alias_audit,
    }
    atomic_json(identity_summary, OUTPUT / "source_identity_summary.json")
    print(json.dumps(identity_summary, ensure_ascii=False, indent=2), flush=True)
    if args.identity_only:
        return 0

    mapping_path = OUTPUT / "source_faers_mapping.sqlite"
    temporary_mapping = OUTPUT / "source_faers_mapping.building.sqlite"
    if mapping_path.exists() and not args.force:
        raise FileExistsError(f"Output exists; rerun with --force: {mapping_path}")
    for sidecar in (
        temporary_mapping,
        temporary_mapping.with_name(temporary_mapping.name + "-shm"),
        temporary_mapping.with_name(temporary_mapping.name + "-wal"),
    ):
        if sidecar.exists():
            sidecar.unlink()

    source = sqlite3.connect(
        NORMALIZED.resolve().as_uri() + "?mode=ro", uri=True, timeout=300
    )
    destination = initialize_mapping_database(temporary_mapping)
    try:
        mapping_audit = scan_primary_suspects(source, destination, lexicon)
        reaction_audit = identify_dili_reports(source, destination, load_terms())
        panel = build_panel(destination, master)
        validation = overlap_validation(panel)
    finally:
        source.close()
        destination.close()

    if mapping_path.exists():
        mapping_path.unlink()
    os.replace(temporary_mapping, mapping_path)
    atomic_parquet(panel, OUTPUT / "source_faers_panel_2004q1_2015q4.parquet")
    final = panel.loc[panel["quarter"].eq("2015Q4")].merge(
        master,
        on="analysis_active_moiety_id",
        validate="one_to_one",
    )
    atomic_csv(final, OUTPUT / "source_2015q4_analysis_table.csv")

    eligible = final.loc[
        ~final["label_v2_conflict"] & final["cumulative_total_ps_cases"].ge(20)
    ]
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "ISOLATED_REBUILD_NOT_AUTHORITATIVE",
        "identity": identity_summary,
        "mapping_audit": mapping_audit,
        "reaction_audit": reaction_audit,
        "panel": {
            "identities": int(panel["analysis_active_moiety_id"].nunique()),
            "rows": int(len(panel)),
            "quarters": int(panel["quarter"].nunique()),
            "modeling_candidates_nonconflicting": int((~final["label_v2_conflict"]).sum()),
            "primary_report_eligible_n": int(len(eligible)),
            "primary_report_eligible_state_counts": eligible["state"]
            .value_counts()
            .sort_index()
            .to_dict(),
            "zero_report_nonconflicting_n": int(
                ((~final["label_v2_conflict"]) & final["cumulative_total_ps_cases"].eq(0)).sum()
            ),
        },
        "old479_overlap_validation": validation,
        "outputs": {
            "identity_master": str(master_path),
            "mapping_database": str(mapping_path),
            "quarter_panel": str(OUTPUT / "source_faers_panel_2004q1_2015q4.parquet"),
            "analysis_table": str(OUTPUT / "source_2015q4_analysis_table.csv"),
        },
    }
    atomic_json(report, OUTPUT / "source_faers_rebuild_report.json")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
