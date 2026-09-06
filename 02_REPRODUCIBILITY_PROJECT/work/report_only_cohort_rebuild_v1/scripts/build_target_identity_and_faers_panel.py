#!/usr/bin/env python
"""Build the isolated, structure-independent DILIrank 2.0 new-drug panel."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import sys

import pandas as pd


WORKSPACE_ROOT = next(
    candidate
    for candidate in [*Path(__file__).resolve().parents]
    if (candidate / "02_REPRODUCIBILITY_PROJECT/scripts").exists()
)
PROJECT_ROOT = WORKSPACE_ROOT / "02_REPRODUCIBILITY_PROJECT"
LOCAL_SCRIPTS = PROJECT_ROOT / "work/report_only_cohort_rebuild_v1/scripts"
for path in (PROJECT_ROOT / "scripts", LOCAL_SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from faers_drug_identity import (
    TARGET_SAFE_COLUMNS,
    TargetLexicon,
    build_drugsatfda_aliases,
    target_parent_id,
)
from build_faers_2004_2025_dynamic_panel import load_terms
from build_source_identity_and_faers_panel import (
    LABEL_TO_STATE,
    atomic_csv,
    atomic_json,
    atomic_parquet,
    build_panel,
    identify_dili_reports,
    initialize_mapping_database,
    joined,
    scan_primary_suspects,
    unique_label,
)


WORK_ROOT = PROJECT_ROOT / "work/report_only_cohort_rebuild_v1"
OUTPUT = WORK_ROOT / "outputs"
TEMPORAL = PROJECT_ROOT / "data/processed/dilirank_temporal_benchmark.parquet"
HISTORY_CONFIG = PROJECT_ROOT / "configs/faers_history_evidence_protocol_v1.json"
EXTENDED = PROJECT_ROOT / "dynamic_model_v1/faers_2016_2025/faers_2004_2025_target.sqlite"
SOURCE_MASTER = OUTPUT / "source_identity_master_1029.csv"


def quarter_values() -> list[str]:
    return [
        f"{year}Q{quarter}"
        for year in range(2004, 2023)
        for quarter in range(1, 5)
    ]


def build_identity_master() -> tuple[pd.DataFrame, TargetLexicon, dict[str, int]]:
    temporal = pd.read_parquet(TEMPORAL)
    target = temporal.loc[
        temporal["cohort"].astype(str).eq("temporal_holdout")
    ].copy()
    if len(target) != 300:
        raise RuntimeError(f"Expected 300 new-drug rows, found {len(target)}")
    safe = target[TARGET_SAFE_COLUMNS].fillna("").astype(str)
    target["analysis_active_moiety_id"] = [
        target_parent_id(row) for row in safe.to_dict(orient="records")
    ]
    rows: list[dict[str, object]] = []
    for identity, group in target.groupby("analysis_active_moiety_id", sort=True):
        label = unique_label(group["label_v2"])
        rows.append(
            {
                "analysis_active_moiety_id": str(identity),
                "identity_type": str(identity).split(":", 1)[0],
                "parent_structure_id": joined(group["parent_structure_id"]),
                "registry_drug_ids": joined(group["registry_drug_id"]),
                "ltkb_ids": joined(group["ltkb_id"]),
                "compound_names": joined(group["compound_name"]),
                "label_v2": label,
                "label_v2_conflict": not bool(label),
                "state": LABEL_TO_STATE.get(label, -1),
                "alias_rows": int(len(group)),
            }
        )
    master = pd.DataFrame(rows)
    if len(master) != 296:
        raise RuntimeError(f"Expected 296 collapsed target identities, found {len(master)}")
    if int(master["label_v2_conflict"].sum()) != 2:
        raise RuntimeError("Expected exactly two target label-conflicting identities")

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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--identity-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    master, lexicon, alias_audit = build_identity_master()
    master_path = OUTPUT / "target_identity_master_296.csv"
    atomic_csv(master, master_path)
    source = pd.read_csv(SOURCE_MASTER)
    overlap = sorted(
        set(source["analysis_active_moiety_id"])
        & set(master["analysis_active_moiety_id"])
    )
    if overlap:
        raise RuntimeError(f"Source-target identity overlap: {overlap[:10]}")
    identity_summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "raw_new_rows": 300,
        "collapsed_identities": int(len(master)),
        "v2_label_conflicts": int(master["label_v2_conflict"].sum()),
        "modeling_candidates": int((~master["label_v2_conflict"]).sum()),
        "identity_type_counts": master["identity_type"].value_counts().to_dict(),
        "v2_state_counts_nonconflicting": master.loc[
            ~master["label_v2_conflict"], "state"
        ].value_counts().sort_index().to_dict(),
        "source_target_identity_overlap": 0,
        "drugsatfda_alias_audit": alias_audit,
    }
    atomic_json(identity_summary, OUTPUT / "target_identity_summary.json")
    print(json.dumps(identity_summary, ensure_ascii=False, indent=2), flush=True)
    if args.identity_only:
        return 0

    mapping_path = OUTPUT / "target_faers_mapping.sqlite"
    temporary_mapping = OUTPUT / "target_faers_mapping.building.sqlite"
    if mapping_path.exists() and not args.force:
        raise FileExistsError(f"Output exists; rerun with --force: {mapping_path}")
    for sidecar in (
        temporary_mapping,
        temporary_mapping.with_name(temporary_mapping.name + "-shm"),
        temporary_mapping.with_name(temporary_mapping.name + "-wal"),
    ):
        if sidecar.exists():
            sidecar.unlink()

    quarters = quarter_values()
    source_db = sqlite3.connect(
        EXTENDED.resolve().as_uri() + "?mode=ro", uri=True, timeout=300
    )
    destination = initialize_mapping_database(temporary_mapping)
    try:
        mapping_audit = scan_primary_suspects(
            source_db, destination, lexicon, quarters=quarters
        )
        reaction_audit = identify_dili_reports(
            source_db, destination, load_terms(), quarters=quarters
        )
        panel = build_panel(destination, master, quarters=quarters)
    finally:
        source_db.close()
        destination.close()

    if mapping_path.exists():
        mapping_path.unlink()
    os.replace(temporary_mapping, mapping_path)
    atomic_parquet(panel, OUTPUT / "target_faers_panel_2004q1_2022q4.parquet")
    final = panel.loc[panel["quarter"].eq("2022Q4")].merge(
        master, on="analysis_active_moiety_id", validate="one_to_one"
    )
    atomic_csv(final, OUTPUT / "target_2022q4_analysis_table.csv")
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
        "outputs": {
            "identity_master": str(master_path),
            "mapping_database": str(mapping_path),
            "quarter_panel": str(OUTPUT / "target_faers_panel_2004q1_2022q4.parquet"),
            "analysis_table": str(OUTPUT / "target_2022q4_analysis_table.csv"),
        },
    }
    atomic_json(report, OUTPUT / "target_faers_rebuild_report.json")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

