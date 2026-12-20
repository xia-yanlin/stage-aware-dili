#!/usr/bin/env python3
"""Build the result-blind 2004Q1-2015Q4 AERS/FAERS evidence store.

The builder performs only identity normalization, case-version resolution and
raw MedDRA PT retention.  It neither reads DILI outcomes nor constructs a DILI
event flag, a disproportionality statistic, a model feature, or an association.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import sqlite3
import sys
from typing import Any, Iterable, Mapping, Sequence
import unicodedata
import zipfile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.faers.faers_drug_identity import (
    TARGET_SAFE_COLUMNS,
    TargetLexicon,
    build_drugsatfda_aliases,
    normalize_name,
    target_parent_id,
)
from src.faers.faers_history_common import (
    atomic_json,
    canonical_json_sha256,
    digits_or_none,
    find_table_member,
    first_present,
    iter_ascii_rows,
    normalize_fda_date,
    sha256_file,
    validate_zip,
)


DEFAULT_CONFIG = ROOT / "configs/faers_history_evidence_protocol_v1.json"
DEFAULT_RELEASE_CONFIG = ROOT / "configs/faers_history_normalization_release_v1.json"
DEFAULT_TARGET_COHORT_CONFIG = ROOT / "configs/faers_history_target_cohort_v1.json"
PROCESSING_VERSION = "1.1.0"
BATCH_SIZE = 10_000


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def relative_path(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def script_sha256() -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        ROOT / "scripts/faers_history_common.py",
        ROOT / "scripts/faers_drug_identity.py",
        ROOT / "tests/test_faers_history_evidence.py",
    ):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if config.get("status") != "outcome_blind_raw_normalization_only":
        raise ValueError("FAERS history config is not the outcome-blind raw protocol")
    reaction = config["reaction_scope"]
    if reaction.get("blocked_until_pt_freeze") is not True:
        raise ValueError("raw builder must leave event endpoints blocked")
    if reaction.get("frozen_pt_config") is not None:
        raise ValueError("raw builder cannot consume or apply an endpoint PT configuration")
    configured_columns = list(config["dilirank_safe_projection"]["columns"])
    if configured_columns != TARGET_SAFE_COLUMNS:
        raise ValueError("DILIrank projection differs from the source-code whitelist")
    return config


def verify_bound_file(record: Mapping[str, Any], label: str) -> Path:
    path = resolve_path(str(record["path"]))
    if not path.exists():
        raise FileNotFoundError(f"bound {label} is absent: {path}")
    if relative_path(path) != str(record["path"]).replace("\\", "/"):
        raise ValueError(f"bound {label} path is not the frozen workspace path")
    if int(record["bytes"]) != path.stat().st_size:
        raise ValueError(f"bound {label} byte length changed")
    if str(record["sha256"]) != sha256_file(path):
        raise ValueError(f"bound {label} SHA-256 changed")
    return path


def provenance_record(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "path": str(record["path"]).replace("\\", "/"),
        "bytes": int(record["bytes"]),
        "sha256": str(record["sha256"]),
    }


def verify_preserved_acquisition_artifacts(
    source_manifest: Mapping[str, Any],
    ruling: Mapping[str, Any],
    deviation: Mapping[str, Any],
) -> dict[str, Any]:
    bound_inputs = ruling["bound_inputs"]
    ruling_deviation = provenance_record(bound_inputs["deviation_audit"])
    source_deviation = provenance_record(source_manifest["retry_cap_deviation"])
    audit_matches = [
        provenance_record(record)
        for record in source_manifest.get("download_audits", [])
        if str(record.get("path", "")).replace("\\", "/")
        == ruling_deviation["path"]
    ]
    if source_deviation != ruling_deviation or audit_matches != [ruling_deviation]:
        raise ValueError(
            "source manifest, ruling and download-audit record do not bind the same deviation"
        )
    deviation_path = verify_bound_file(ruling_deviation, "retry-cap deviation audit")

    ruling_ledger = provenance_record(bound_inputs["launcher_level_attempt_ledger"])
    source_ledger_raw = source_manifest.get("download_attempt_ledger")
    if source_ledger_raw is None or provenance_record(source_ledger_raw) != ruling_ledger:
        raise ValueError("source manifest launcher ledger differs from the ruling")
    ledger_path = verify_bound_file(ruling_ledger, "launcher-level attempt ledger")

    receipt_records = sorted(
        bound_inputs["terminal_failure_receipts"], key=lambda item: item["quarter"]
    )
    if [item["quarter"] for item in receipt_records] != [
        "2009Q2",
        "2009Q4",
        "2010Q2",
    ]:
        raise ValueError("ruling terminal-receipt quarter universe changed")
    receipt_paths: list[Path] = []
    for receipt in receipt_records:
        quarter = str(receipt["quarter"])
        record = provenance_record(receipt)
        terminal_requests = [
            request
            for request in deviation.get("requests_by_package", {}).get(quarter, [])
            if request.get("terminal_receipt") is not None
        ]
        if len(terminal_requests) != 1:
            raise ValueError(f"{quarter} does not have exactly one terminal receipt record")
        terminal = terminal_requests[0]
        if (
            str(terminal["terminal_receipt"]).replace("\\", "/") != record["path"]
            or str(terminal["terminal_receipt_sha256"]) != record["sha256"]
        ):
            raise ValueError(f"{quarter} terminal receipt differs across audit and ruling")
        receipt_paths.append(
            verify_bound_file(record, f"{quarter} terminal failure receipt")
        )
    return {
        "deviation_path": deviation_path,
        "ledger_path": ledger_path,
        "terminal_receipt_paths": receipt_paths,
        "terminal_receipt_records": [
            {"quarter": item["quarter"], **provenance_record(item)}
            for item in receipt_records
        ],
    }


def load_target_cohort_config(path: Path) -> dict[str, Any]:
    cohort = json.loads(path.read_text(encoding="utf-8"))
    if cohort.get("status") != "outcome_blind_479_parent_stratum_identity_freeze":
        raise ValueError("target cohort is not the frozen outcome-blind 479-unit cohort")
    if cohort.get("prohibited_access", {}).get("post_v1_new_identity_admitted") is not False:
        raise ValueError("target cohort does not explicitly exclude post-v1 New identities")
    return cohort


def load_safe_targets(
    config: Mapping[str, Any], target_cohort: Mapping[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Path, Path, dict[str, Any]]:
    membership_record = target_cohort["membership_source"]
    structure_record = target_cohort["safe_structure_source"]
    membership_path = verify_bound_file(membership_record, "target membership source")
    structure_path = verify_bound_file(structure_record, "safe structure source")
    membership_columns = ["ltkb_id", "parent_structure_id", "old_label_stratum"]
    if list(membership_record["projected_columns"]) != membership_columns:
        raise ValueError("membership projection differs from its three-column whitelist")
    if list(structure_record["projected_columns"]) != TARGET_SAFE_COLUMNS:
        raise ValueError("safe structure projection differs from the seven-column whitelist")

    # Arrow performs both projections before pandas materialization. Risk,
    # revision and later outcome columns are never loaded into this process.
    membership_table = pq.read_table(membership_path, columns=membership_columns)
    structure_table = pq.read_table(structure_path, columns=TARGET_SAFE_COLUMNS)
    if membership_table.column_names != membership_columns:
        raise ValueError("Arrow changed the membership projection contract")
    if structure_table.column_names != TARGET_SAFE_COLUMNS:
        raise ValueError("Arrow changed the safe structure projection contract")
    membership = membership_table.to_pandas()
    safe_structure = structure_table.to_pandas()
    for column in membership_columns:
        membership[column] = membership[column].fillna("").astype(str).str.strip()
    for column in TARGET_SAFE_COLUMNS:
        safe_structure[column] = safe_structure[column].fillna("").astype(str).str.strip()
    if membership[membership_columns].eq("").any().any():
        raise ValueError("target membership contains an empty frozen identifier")
    if membership["ltkb_id"].duplicated().any():
        raise ValueError("target membership contains duplicate ltkb_id rows")
    if len(membership) != int(membership_record["expected_alias_rows"]):
        raise ValueError("target membership row count changed")
    if safe_structure["ltkb_id"].duplicated().any():
        raise ValueError("safe structure source contains duplicate ltkb_id rows")

    aliases = membership.merge(
        safe_structure,
        on=["ltkb_id", "parent_structure_id"],
        how="left",
        validate="one_to_one",
    )
    if aliases[TARGET_SAFE_COLUMNS].eq("").any().any():
        raise ValueError("one or more frozen target IDs lack complete safe structure identity")
    aliases = aliases[membership_columns + [
        column for column in TARGET_SAFE_COLUMNS if column not in {"ltkb_id", "parent_structure_id"}
    ]]
    aliases = aliases[
        ["ltkb_id", "parent_structure_id", "old_label_stratum"]
        + [
            "compound_name",
            "registry_drug_id",
            "standardized_smiles",
            "inchikey",
            "inchikey14",
        ]
    ]
    safe_aliases = aliases[TARGET_SAFE_COLUMNS].copy()

    parent_strata = membership[
        ["parent_structure_id", "old_label_stratum"]
    ].drop_duplicates().sort_values(
        ["parent_structure_id", "old_label_stratum"], ignore_index=True
    )
    cross_stratum = membership.groupby("parent_structure_id")[
        "old_label_stratum"
    ].nunique()
    if int((cross_stratum > 1).sum()) != 0:
        raise ValueError("a frozen parent occurs in more than one old-label stratum")
    if len(parent_strata) != int(membership_record["expected_parent_stratum_units"]):
        raise ValueError("frozen parent-stratum unit count is not 479")

    for field in ("standardized_smiles", "inchikey", "inchikey14"):
        variation = aliases.groupby(
            ["parent_structure_id", "old_label_stratum"]
        )[field].nunique(dropna=False)
        if int((variation > 1).sum()) != 0:
            raise ValueError(f"safe structural field conflicts within parent-stratum: {field}")
    canonical = aliases.sort_values(
        ["parent_structure_id", "old_label_stratum", "ltkb_id"]
    ).drop_duplicates(
        ["parent_structure_id", "old_label_stratum"], keep="first"
    )
    canonical = canonical[TARGET_SAFE_COLUMNS].reset_index(drop=True)
    digests = target_cohort["digests"]
    if canonical_json_sha256(parent_strata.to_dict(orient="records")) != digests[
        "parent_stratum_id_set_sha256"
    ]:
        raise ValueError("frozen parent-stratum ID-set digest changed")
    if canonical_json_sha256(sorted(membership["ltkb_id"].tolist())) != digests[
        "alias_ltkb_id_set_sha256"
    ]:
        raise ValueError("frozen alias ltkb_id-set digest changed")
    if canonical_json_sha256(canonical.to_dict(orient="records")) != digests[
        "canonical_479_seven_column_records_sha256"
    ]:
        raise ValueError("canonical 479-row seven-column projection digest changed")
    audit = {
        "alias_rows": int(len(safe_aliases)),
        "parent_stratum_units": int(len(parent_strata)),
        "unique_parents": int(parent_strata["parent_structure_id"].nunique()),
        "parent_cross_stratum_conflicts": 0,
        "canonical_projection_rows": int(len(canonical)),
        "parent_stratum_id_set_sha256": digests["parent_stratum_id_set_sha256"],
        "alias_ltkb_id_set_sha256": digests["alias_ltkb_id_set_sha256"],
        "canonical_479_seven_column_records_sha256": digests[
            "canonical_479_seven_column_records_sha256"
        ],
        "membership_columns_materialized": membership_columns,
        "structure_columns_materialized": TARGET_SAFE_COLUMNS,
        "risk_or_revision_columns_materialized": False,
        "post_v1_new_identity_admitted": False,
    }
    return (
        safe_aliases,
        canonical,
        parent_strata,
        membership_path,
        structure_path,
        audit,
    )


def build_identity_lexicon(
    config: Mapping[str, Any], target_cohort: Mapping[str, Any]
) -> tuple[
    TargetLexicon,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
    dict[str, int],
    Path,
    Path,
    Path,
]:
    (
        safe_aliases,
        canonical_targets,
        parent_strata,
        membership_path,
        target_path,
        cohort_audit,
    ) = load_safe_targets(config, target_cohort)
    lexicon = TargetLexicon(safe_aliases)
    crosswalk = config["drugs_at_fda_identity_crosswalk"]
    products_path = resolve_path(crosswalk["input"])
    products = pd.read_csv(
        products_path,
        sep="\t",
        dtype=str,
        keep_default_na=False,
        usecols=["DrugName", "ActiveIngredient"],
    )[["DrugName", "ActiveIngredient"]]
    aliases, alias_counts = build_drugsatfda_aliases(products, lexicon)
    lexicon.install_product_aliases(aliases)
    return (
        lexicon,
        canonical_targets,
        parent_strata,
        cohort_audit,
        alias_counts,
        membership_path,
        target_path,
        products_path,
    )


def read_source_manifest(config: Mapping[str, Any]) -> tuple[dict[str, Any], Path]:
    path = resolve_path(config["outputs"]["source_manifest"])
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if int(manifest["expected_package_count"]) != 48:
        raise ValueError("source manifest no longer contains the frozen 48-package universe")
    if len(manifest["packages"]) != 48:
        raise ValueError("source manifest package list length is not 48")
    payload_hash = manifest.pop("manifest_payload_sha256", None)
    computed = canonical_json_sha256(manifest)
    manifest["manifest_payload_sha256"] = payload_hash
    if payload_hash != computed:
        raise ValueError("source manifest payload hash mismatch")
    return manifest, path


def load_normalization_release(
    path: Path, source_manifest: Mapping[str, Any]
) -> dict[str, Any]:
    release = json.loads(path.read_text(encoding="utf-8"))
    if release.get("status") != (
        "INDEPENDENTLY_ACCEPTED_FOR_DETERMINISTIC_NORMALIZATION_ONLY"
    ):
        raise ValueError("normalization release status is not independently accepted")
    if release.get("formal_normalization_authorized") is not True:
        raise ValueError("normalization release does not authorize normalization")
    if release.get("feature_build_authorized") is not False:
        raise ValueError("normalization release must explicitly prohibit feature build")
    required_source_status = str(release["source_manifest_required_status"])
    if source_manifest.get("status") != required_source_status:
        raise ValueError("source manifest status differs from the adjudicated deviation state")
    if source_manifest.get("formal_normalization_release") is not False:
        raise ValueError("source manifest must remain unreleased absent the external ruling")
    if source_manifest.get("formal_feature_release") is not False:
        raise ValueError("source manifest unexpectedly releases feature construction")

    ruling_path = verify_bound_file(release["independent_ruling"], "independent ruling")
    deviation_path = verify_bound_file(
        release["retry_cap_deviation_audit"], "retry-cap deviation audit"
    )
    protocol_lock_path = verify_bound_file(
        release["protocol_lock_context_only_not_termset_input"],
        "final maturity protocol lock",
    )
    ruling = json.loads(ruling_path.read_text(encoding="utf-8"))
    deviation = json.loads(deviation_path.read_text(encoding="utf-8"))
    decision = ruling.get("decision", {})
    if decision.get("formal_normalization_unlocked") is not True:
        raise ValueError("independent ruling does not unlock deterministic normalization")
    if decision.get("feature_build_authorized_by_this_ruling") is not False:
        raise ValueError("independent ruling unexpectedly authorizes feature construction")
    if decision.get("scientific_content_selection_detected") is not False:
        raise ValueError("independent ruling detected scientific content selection")
    if provenance_record(
        ruling.get("bound_inputs", {}).get("deviation_audit", {})
    ) != provenance_record(release["retry_cap_deviation_audit"]):
        raise ValueError("ruling is not bound to the frozen deviation audit")
    lock_context = ruling.get("protocol_lock_context", {})
    final_lock_sha = str(
        release["protocol_lock_context_only_not_termset_input"]["sha256"]
    )
    if lock_context.get("only_allowed_lock_sha256") != final_lock_sha:
        raise ValueError("ruling does not name the final allowed maturity protocol lock")
    if final_lock_sha == str(release["superseded_protocol_lock_sha256_do_not_bind"]):
        raise ValueError("superseded maturity protocol lock was selected")
    source_deviation = source_manifest.get("retry_cap_deviation") or {}
    if source_deviation.get("sha256") != str(
        release["retry_cap_deviation_audit"]["sha256"]
    ):
        raise ValueError("source manifest does not bind the adjudicated deviation audit")
    preserved = verify_preserved_acquisition_artifacts(
        source_manifest, ruling, deviation
    )

    affected = release["affected_packages"]
    if [item["quarter"] for item in affected] != ["2009Q2", "2009Q4", "2010Q2"]:
        raise ValueError("normalization release affected-quarter universe changed")
    manifest_packages = {item["quarter"]: item for item in source_manifest["packages"]}
    ruling_packages = {
        item["quarter"]: item
        for item in ruling["independent_package_verification"]["packages"]
    }
    adjudicated = ruling.get("adjudicated_facts", {})
    if adjudicated.get("known_http_request_count_per_affected_quarter") != 5:
        raise ValueError("ruling no longer records five known requests per affected quarter")
    if deviation.get("deviation", {}).get("known_request_count_per_affected_package") != 5:
        raise ValueError("deviation audit no longer records five known requests")
    for expected in affected:
        quarter = str(expected["quarter"])
        if int(expected["known_http_request_count"]) != 5:
            raise ValueError(f"{quarter} release request count is not five")
        requests = deviation.get("requests_by_package", {}).get(quarter, [])
        if len(requests) != 5 or [item.get("request") for item in requests] != list(
            range(1, 6)
        ):
            raise ValueError(f"{quarter} request-level deviation history changed")
        manifest_package = manifest_packages[quarter]
        ruling_package = ruling_packages[quarter]
        for field in ("bytes", "sha256", "url"):
            if field == "url":
                ruling_value = expected[field]
            else:
                ruling_value = ruling_package[field]
            if manifest_package[field] != expected[field] or ruling_value != expected[field]:
                raise ValueError(f"{quarter} {field} differs across release bindings")
    return {
        "release": release,
        "release_path": path,
        "ruling": ruling,
        "ruling_path": ruling_path,
        "deviation": deviation,
        "deviation_path": deviation_path,
        "protocol_lock_path": protocol_lock_path,
        "ledger_path": preserved["ledger_path"],
        "terminal_receipt_paths": preserved["terminal_receipt_paths"],
        "terminal_receipt_records": preserved["terminal_receipt_records"],
    }


def validate_source_packages(source_manifest: Mapping[str, Any]) -> dict[str, Any]:
    packages = list(source_manifest["packages"])
    expected_quarters = [f"{year}Q{quarter}" for year in range(2004, 2016) for quarter in range(1, 5)]
    if [package["quarter"] for package in packages] != expected_quarters:
        raise ValueError("source package order or quarter universe changed")
    verified = []
    total_bytes = 0
    for index, package in enumerate(packages):
        quarter = str(package["quarter"])
        expected_schema = "aers" if index <= 34 else "faers"
        if package["schema_family"] != expected_schema:
            raise ValueError(f"cross-schema boundary changed at {quarter}")
        path = resolve_path(package["local_path"])
        if not package.get("downloaded") or not path.exists():
            raise FileNotFoundError(f"frozen package is absent: {quarter}")
        if int(package["bytes"]) != path.stat().st_size:
            raise ValueError(f"package byte count changed: {quarter}")
        if package["sha256"] != sha256_file(path):
            raise ValueError(f"package hash changed: {quarter}")
        members = validate_zip(path)
        with zipfile.ZipFile(path) as archive:
            required_members = {
                table: find_table_member(archive, table)
                for table in ("demo", "drug", "reac")
            }
        total_bytes += int(package["bytes"])
        verified.append(
            {
                "quarter": quarter,
                "schema_family": expected_schema,
                "bytes": int(package["bytes"]),
                "sha256": package["sha256"],
                "zip_member_count": len(members),
                "required_members": required_members,
                "coverage_status": package.get("coverage_status", "complete_quarter"),
            }
        )
    if total_bytes != 908835926:
        raise ValueError("48-package total byte length changed")
    q3 = verified[34]
    if q3["quarter"] != "2012Q3" or q3["coverage_status"] != "partial_migration_gap":
        raise ValueError("2012Q3 migration-gap status changed")
    return {
        "verified_package_count": len(verified),
        "verified_total_bytes": total_bytes,
        "zip_crc_failure_count": 0,
        "required_member_failure_count": 0,
        "packages": verified,
    }


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS processed_packages (
    source_quarter TEXT PRIMARY KEY,
    package_sha256 TEXT NOT NULL,
    package_bytes INTEGER NOT NULL,
    audit_json TEXT NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS case_versions (
    source_quarter TEXT NOT NULL,
    source_row_ordinal INTEGER NOT NULL,
    source_ordinal INTEGER NOT NULL,
    source_schema TEXT NOT NULL,
    case_id TEXT NOT NULL,
    report_id TEXT NOT NULL,
    case_version INTEGER NOT NULL,
    report_number INTEGER NOT NULL,
    fda_dt TEXT NOT NULL,
    period_end TEXT NOT NULL,
    PRIMARY KEY (source_quarter, source_row_ordinal)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS demo_identity_observations (
    source_quarter TEXT NOT NULL,
    source_row_ordinal INTEGER NOT NULL,
    report_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    retention_status TEXT NOT NULL,
    PRIMARY KEY (source_quarter, source_row_ordinal)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS reactions (
    source_quarter TEXT NOT NULL,
    report_id TEXT NOT NULL,
    pt TEXT NOT NULL,
    PRIMARY KEY (source_quarter, report_id, pt)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS target_drugs (
    source_quarter TEXT NOT NULL,
    report_id TEXT NOT NULL,
    drug_seq TEXT NOT NULL,
    raw_drugname TEXT NOT NULL,
    raw_prod_ai TEXT NOT NULL,
    normalized_identity TEXT NOT NULL,
    mapping_status TEXT NOT NULL,
    mapping_method TEXT NOT NULL,
    target_parent_id TEXT NOT NULL,
    analysis_active_moiety_id TEXT NOT NULL,
    identity_semantics TEXT NOT NULL,
    target_ltkb_ids TEXT NOT NULL,
    candidate_parent_count INTEGER NOT NULL,
    component_count INTEGER NOT NULL,
    unmapped_component_count INTEGER NOT NULL,
    primary_ic_eligible INTEGER NOT NULL,
    PRIMARY KEY (source_quarter, report_id, drug_seq, target_parent_id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS ps_report_presence (
    source_quarter TEXT NOT NULL,
    report_id TEXT NOT NULL,
    PRIMARY KEY (source_quarter, report_id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS ps_drug_observations (
    source_quarter TEXT NOT NULL,
    source_row_ordinal INTEGER NOT NULL,
    report_id TEXT NOT NULL,
    drug_seq TEXT NOT NULL,
    raw_drugname TEXT NOT NULL,
    raw_prod_ai TEXT NOT NULL,
    normalized_identity TEXT NOT NULL,
    mapping_status TEXT NOT NULL,
    mapping_method TEXT NOT NULL,
    candidate_parent_ids TEXT NOT NULL,
    candidate_parent_count INTEGER NOT NULL,
    component_count INTEGER NOT NULL,
    unmapped_component_count INTEGER NOT NULL,
    initial_primary_ic_eligible INTEGER NOT NULL,
    PRIMARY KEY (source_quarter, source_row_ordinal)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS drug_seq_identity_conflicts (
    source_quarter TEXT NOT NULL,
    report_id TEXT NOT NULL,
    drug_seq TEXT NOT NULL,
    observation_row_count INTEGER NOT NULL,
    distinct_normalized_observation_count INTEGER NOT NULL,
    PRIMARY KEY (source_quarter, report_id, drug_seq)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS drug_name_audit (
    source_quarter TEXT NOT NULL,
    normalized_drugname TEXT NOT NULL,
    raw_drugname_example TEXT NOT NULL,
    mapping_status TEXT NOT NULL,
    mapping_method TEXT NOT NULL,
    candidate_parent_ids TEXT NOT NULL,
    candidate_parent_count INTEGER NOT NULL,
    ps_row_count INTEGER NOT NULL,
    PRIMARY KEY (
        source_quarter, normalized_drugname, mapping_status,
        mapping_method, candidate_parent_ids
    )
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS latest_cases (
    case_id TEXT PRIMARY KEY,
    report_id TEXT NOT NULL,
    source_schema TEXT NOT NULL,
    case_version INTEGER NOT NULL,
    report_number INTEGER NOT NULL,
    fda_dt TEXT NOT NULL,
    source_quarter TEXT NOT NULL,
    source_ordinal INTEGER NOT NULL,
    period_end TEXT NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS case_identity_conflicts (
    conflict_type TEXT NOT NULL,
    case_id TEXT NOT NULL,
    source_quarter TEXT NOT NULL,
    report_id TEXT NOT NULL,
    detail TEXT NOT NULL,
    PRIMARY KEY (conflict_type, case_id, source_quarter, report_id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS latest_tie_conflicts (
    case_id TEXT NOT NULL,
    report_id TEXT NOT NULL,
    source_schema TEXT NOT NULL,
    case_version INTEGER NOT NULL,
    report_number INTEGER NOT NULL,
    fda_dt TEXT NOT NULL,
    source_quarter TEXT NOT NULL,
    source_ordinal INTEGER NOT NULL,
    period_end TEXT NOT NULL,
    exact_duplicate_count INTEGER NOT NULL,
    PRIMARY KEY (
        case_id, source_quarter, report_id, case_version, fda_dt, source_ordinal
    )
) WITHOUT ROWID;
"""


def initialize_database(path: Path, metadata: Mapping[str, str]) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=120)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute("PRAGMA cache_size=-262144")
    connection.executescript(SCHEMA_SQL)
    existing = dict(connection.execute("SELECT key, value FROM metadata"))
    if existing:
        for key, value in metadata.items():
            if existing.get(key) != value:
                raise ValueError(
                    f"existing evidence database metadata mismatch for {key}: "
                    f"{existing.get(key)!r} != {value!r}"
                )
    else:
        connection.executemany(
            "INSERT INTO metadata(key, value) VALUES (?, ?)", sorted(metadata.items())
        )
        connection.commit()
    return connection


def require_headers(headers: Iterable[str], required: Iterable[str], table: str) -> None:
    available = set(headers)
    missing = [column for column in required if column not in available]
    if missing:
        raise ValueError(f"{table} table lacks required normalized headers: {missing}")


def flush_batch(
    connection: sqlite3.Connection, sql: str, batch: list[tuple[Any, ...]]
) -> None:
    if batch:
        connection.executemany(sql, batch)
        batch.clear()


def normalize_pt(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).strip().upper()
    return " ".join(text.split())


def process_demographics(
    connection: sqlite3.Connection,
    archive: zipfile.ZipFile,
    package: Mapping[str, Any],
    cutoff: str,
) -> Counter[str]:
    member = find_table_member(archive, "demo")
    headers, rows = iter_ascii_rows(archive, member)
    schema = str(package["schema_family"])
    report_field = "isr" if schema == "aers" else "primaryid"
    case_field = "case" if schema == "aers" else "caseid"
    required = [report_field, case_field, "fda_dt"]
    require_headers(headers, required, "DEMO")
    counts: Counter[str] = Counter()
    insert = """
        INSERT INTO case_versions(
            source_quarter, source_row_ordinal, source_ordinal, source_schema,
            case_id, report_id, case_version, report_number, fda_dt, period_end
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    observation_insert = """
        INSERT INTO demo_identity_observations(
            source_quarter, source_row_ordinal, report_id, case_id,
            retention_status
        ) VALUES (?, ?, ?, ?, ?)
    """
    batch: list[tuple[Any, ...]] = []
    observation_batch: list[tuple[Any, ...]] = []
    for source_row_ordinal, row in enumerate(rows, start=1):
        counts["demo_rows_total"] += 1
        report_id = first_present(row, report_field)
        case_id = first_present(row, case_field)
        if not report_id or not case_id:
            counts["demo_excluded_invalid_identity"] += 1
            continue
        report_number = digits_or_none(report_id)
        fda_dt = normalize_fda_date(row.get("fda_dt"))
        if report_number is None:
            retention_status = "excluded_nonnumeric_report_id"
        elif fda_dt is None:
            retention_status = "excluded_invalid_fda_dt"
        elif fda_dt > cutoff:
            retention_status = "excluded_after_cutoff"
        else:
            retention_status = "retained"
        observation_batch.append(
            (
                package["quarter"],
                source_row_ordinal,
                report_id,
                case_id,
                retention_status,
            )
        )
        if len(observation_batch) >= BATCH_SIZE:
            flush_batch(connection, observation_insert, observation_batch)
        if report_number is None:
            counts["demo_excluded_invalid_identity"] += 1
            continue
        case_number = digits_or_none(case_id)
        if case_number is None:
            counts["demo_case_id_nonnumeric_retained_exact"] += 1
        elif len(case_id) > 1 and case_id.startswith("0"):
            counts["demo_case_id_leading_zero_retained_exact"] += 1
        if fda_dt is None:
            counts["demo_excluded_invalid_fda_dt"] += 1
            continue
        if fda_dt > cutoff:
            counts["demo_excluded_after_cutoff"] += 1
            continue
        case_version = digits_or_none(row.get("caseversion")) if schema == "faers" else 0
        if schema == "faers" and case_version is None:
            counts["demo_missing_caseversion_defaulted_zero"] += 1
            case_version = 0
        batch.append(
            (
                package["quarter"],
                source_row_ordinal,
                int(package["ordinal"]),
                schema,
                case_id,
                report_id,
                int(case_version or 0),
                report_number,
                fda_dt,
                package["period_end"],
            )
        )
        counts["demo_rows_retained_before_case_dedup"] += 1
        if len(batch) >= BATCH_SIZE:
            flush_batch(connection, insert, batch)
    flush_batch(connection, insert, batch)
    flush_batch(connection, observation_insert, observation_batch)
    counts["demo_member_bytes_uncompressed"] = archive.getinfo(member).file_size
    return counts


def process_drugs(
    connection: sqlite3.Connection,
    archive: zipfile.ZipFile,
    package: Mapping[str, Any],
    lexicon: TargetLexicon,
) -> Counter[str]:
    member = find_table_member(archive, "drug")
    headers, rows = iter_ascii_rows(archive, member)
    schema = str(package["schema_family"])
    report_field = "isr" if schema == "aers" else "primaryid"
    require_headers(headers, [report_field, "role_cod", "drugname"], "DRUG")
    counts: Counter[str] = Counter()
    insert = """
        INSERT OR IGNORE INTO target_drugs(
            source_quarter, report_id, drug_seq, raw_drugname, raw_prod_ai,
            normalized_identity, mapping_status, mapping_method,
            target_parent_id, target_ltkb_ids, candidate_parent_count,
            analysis_active_moiety_id, identity_semantics,
            component_count, unmapped_component_count, primary_ic_eligible
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    presence_insert = """
        INSERT OR IGNORE INTO ps_report_presence(source_quarter, report_id)
        VALUES (?, ?)
    """
    observation_insert = """
        INSERT INTO ps_drug_observations(
            source_quarter, source_row_ordinal, report_id, drug_seq,
            raw_drugname, raw_prod_ai, normalized_identity, mapping_status,
            mapping_method, candidate_parent_ids, candidate_parent_count,
            component_count, unmapped_component_count,
            initial_primary_ic_eligible
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    batch: list[tuple[Any, ...]] = []
    presence_batch: list[tuple[str, str]] = []
    observation_batch: list[tuple[Any, ...]] = []
    name_audit: Counter[tuple[str, str, str, str, int]] = Counter()
    examples: dict[tuple[str, str, str, str, int], str] = {}
    for source_row_ordinal, row in enumerate(rows, start=1):
        counts["drug_rows_total"] += 1
        if first_present(row, "role_cod").upper() != "PS":
            counts["drug_rows_excluded_non_ps"] += 1
            continue
        counts["drug_rows_ps"] += 1
        report_id = first_present(row, report_field)
        if not report_id:
            counts["drug_ps_excluded_missing_report_id"] += 1
            continue
        presence_batch.append((str(package["quarter"]), report_id))
        if len(presence_batch) >= BATCH_SIZE:
            flush_batch(connection, presence_insert, presence_batch)
        drug_seq = first_present(row, "drug_seq") or "0"
        drugname = first_present(row, "drugname")
        prod_ai = first_present(row, "prod_ai")
        match = lexicon.map_row(drugname, prod_ai)
        candidate_ids = "|".join(match.parents)
        key = (
            normalize_name(drugname),
            match.status,
            match.method,
            candidate_ids,
            len(match.parents),
        )
        name_audit[key] += 1
        examples.setdefault(key, drugname)
        counts[f"drug_ps_mapping_status__{match.status}"] += 1
        counts[f"drug_ps_mapping_method__{match.method}"] += 1
        if len(match.parents) > 1:
            counts["drug_ps_multiple_parent_rows"] += 1
        primary_ic_eligible = (
            len(match.parents) == 1
            and match.component_count == 1
            and match.unmapped_component_count == 0
        )
        counts[
            "drug_ps_primary_ic_eligible" if primary_ic_eligible
            else "drug_ps_primary_ic_ineligible"
        ] += 1
        observation_batch.append(
            (
                package["quarter"],
                source_row_ordinal,
                report_id,
                drug_seq,
                drugname,
                prod_ai,
                match.normalized_query,
                match.status,
                match.method,
                candidate_ids,
                len(match.parents),
                match.component_count,
                match.unmapped_component_count,
                int(primary_ic_eligible),
            )
        )
        if len(observation_batch) >= BATCH_SIZE:
            flush_batch(connection, observation_insert, observation_batch)
        for parent in match.parents:
            batch.append(
                (
                    package["quarter"],
                    report_id,
                    drug_seq,
                    drugname,
                    prod_ai,
                    match.normalized_query,
                    match.status,
                    match.method,
                    parent,
                    "|".join(lexicon.parent_to_ltkb[parent]),
                    len(match.parents),
                    parent,
                    "structure_parent_proxy_not_regulatory_active_moiety",
                    match.component_count,
                    match.unmapped_component_count,
                    int(primary_ic_eligible),
                )
            )
            if len(batch) >= BATCH_SIZE:
                flush_batch(connection, insert, batch)
    flush_batch(connection, insert, batch)
    flush_batch(connection, presence_insert, presence_batch)
    flush_batch(connection, observation_insert, observation_batch)

    audit_insert = """
        INSERT OR REPLACE INTO drug_name_audit(
            source_quarter, normalized_drugname, raw_drugname_example,
            mapping_status, mapping_method, candidate_parent_ids,
            candidate_parent_count, ps_row_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """
    audit_batch: list[tuple[Any, ...]] = []
    for key, count in sorted(name_audit.items()):
        normalized, status, method, parents, parent_count = key
        audit_batch.append(
            (
                package["quarter"],
                normalized,
                examples[key],
                status,
                method,
                parents,
                parent_count,
                count,
            )
        )
        if len(audit_batch) >= BATCH_SIZE:
            flush_batch(connection, audit_insert, audit_batch)
    flush_batch(connection, audit_insert, audit_batch)
    counts["drug_distinct_ps_reports"] = connection.execute(
        "SELECT COUNT(*) FROM ps_report_presence WHERE source_quarter = ?",
        (package["quarter"],),
    ).fetchone()[0]
    counts["drug_member_bytes_uncompressed"] = archive.getinfo(member).file_size
    return counts


def process_reactions(
    connection: sqlite3.Connection,
    archive: zipfile.ZipFile,
    package: Mapping[str, Any],
) -> Counter[str]:
    member = find_table_member(archive, "reac")
    headers, rows = iter_ascii_rows(archive, member)
    schema = str(package["schema_family"])
    report_field = "isr" if schema == "aers" else "primaryid"
    require_headers(headers, [report_field, "pt"], "REAC")
    counts: Counter[str] = Counter()
    insert = """
        INSERT OR IGNORE INTO reactions(source_quarter, report_id, pt)
        VALUES (?, ?, ?)
    """
    batch: list[tuple[Any, ...]] = []
    for row in rows:
        counts["reaction_rows_total"] += 1
        report_id = first_present(row, report_field)
        pt = normalize_pt(row.get("pt"))
        if not report_id or not pt:
            counts["reaction_rows_excluded_missing_identity_or_pt"] += 1
            continue
        batch.append((package["quarter"], report_id, pt))
        counts["reaction_rows_valid_before_distinct"] += 1
        if len(batch) >= BATCH_SIZE:
            flush_batch(connection, insert, batch)
    flush_batch(connection, insert, batch)
    counts["reaction_member_bytes_uncompressed"] = archive.getinfo(member).file_size
    return counts


def process_package(
    connection: sqlite3.Connection,
    package: Mapping[str, Any],
    lexicon: TargetLexicon,
    cutoff: str,
) -> dict[str, Any]:
    path = resolve_path(package["local_path"])
    if not package.get("downloaded") or not path.exists():
        raise FileNotFoundError(f"frozen package is absent: {package['quarter']}")
    if int(package["bytes"]) != path.stat().st_size:
        raise ValueError(f"package byte count changed: {package['quarter']}")
    if package["sha256"] != sha256_file(path):
        raise ValueError(f"package hash changed: {package['quarter']}")
    validate_zip(path)
    existing = connection.execute(
        "SELECT package_sha256 FROM processed_packages WHERE source_quarter = ?",
        (package["quarter"],),
    ).fetchone()
    if existing:
        if existing[0] != package["sha256"]:
            raise ValueError(f"processed package hash conflict: {package['quarter']}")
        audit_json = connection.execute(
            "SELECT audit_json FROM processed_packages WHERE source_quarter = ?",
            (package["quarter"],),
        ).fetchone()[0]
        return json.loads(audit_json)

    connection.execute("BEGIN IMMEDIATE")
    try:
        # These deletes make a previously interrupted, uncommitted package a
        # no-op and document the intended per-quarter transaction boundary.
        for table in (
            "case_versions",
            "demo_identity_observations",
            "reactions",
            "target_drugs",
            "ps_report_presence",
            "ps_drug_observations",
            "drug_name_audit",
        ):
            connection.execute(
                f"DELETE FROM {table} WHERE source_quarter = ?", (package["quarter"],)
            )
        with zipfile.ZipFile(path) as archive:
            counts: Counter[str] = Counter()
            counts.update(process_demographics(connection, archive, package, cutoff))
            counts.update(process_drugs(connection, archive, package, lexicon))
            counts.update(process_reactions(connection, archive, package))
        audit: dict[str, Any] = {
            "quarter": package["quarter"],
            "schema_family": package["schema_family"],
            "period_start": package["period_start"],
            "period_end": package["period_end"],
            "period_exception": bool(package["period_exception"]),
            "coverage_status": package.get("coverage_status", "complete_quarter"),
            "package_bytes": int(package["bytes"]),
            "package_sha256": package["sha256"],
            **{key: int(value) for key, value in sorted(counts.items())},
        }
        connection.execute(
            """
            INSERT INTO processed_packages(
                source_quarter, package_sha256, package_bytes, audit_json
            ) VALUES (?, ?, ?, ?)
            """,
            (
                package["quarter"],
                package["sha256"],
                int(package["bytes"]),
                json.dumps(audit, sort_keys=True, separators=(",", ":")),
            ),
        )
        connection.commit()
        return audit
    except BaseException:
        connection.rollback()
        raise


def materialize_latest_cases(connection: sqlite3.Connection) -> dict[str, int]:
    connection.execute("DELETE FROM latest_cases")
    connection.execute("DELETE FROM case_identity_conflicts")
    connection.execute("DELETE FROM latest_tie_conflicts")
    connection.execute("DELETE FROM drug_seq_identity_conflicts")
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_demo_identity_report_version "
        "ON demo_identity_observations(source_quarter, report_id, case_id)"
    )
    connection.execute("DROP VIEW IF EXISTS normalized_case_versions")
    connection.execute("DROP VIEW IF EXISTS ranked_case_versions")
    connection.execute("DROP VIEW IF EXISTS normalized_ps_drug_observations")
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_ps_drug_observation_key "
        "ON ps_drug_observations(source_quarter, report_id, drug_seq)"
    )
    connection.execute("""
        CREATE TEMP VIEW normalized_ps_drug_observations AS
        SELECT source_quarter, report_id, drug_seq, normalized_identity,
               mapping_status, mapping_method, candidate_parent_ids,
               candidate_parent_count, component_count,
               unmapped_component_count, initial_primary_ic_eligible,
               COUNT(*) AS exact_duplicate_count
        FROM ps_drug_observations
        GROUP BY source_quarter, report_id, drug_seq, normalized_identity,
                 mapping_status, mapping_method, candidate_parent_ids,
                 candidate_parent_count, component_count,
                 unmapped_component_count, initial_primary_ic_eligible
    """)
    connection.execute("""
        INSERT INTO drug_seq_identity_conflicts(
            source_quarter, report_id, drug_seq, observation_row_count,
            distinct_normalized_observation_count
        )
        SELECT source_quarter, report_id, drug_seq,
               SUM(exact_duplicate_count), COUNT(*)
        FROM normalized_ps_drug_observations
        GROUP BY source_quarter, report_id, drug_seq
        HAVING COUNT(*) > 1
    """)
    connection.execute("""
        UPDATE target_drugs
        SET primary_ic_eligible = 0
        WHERE EXISTS (
            SELECT 1 FROM drug_seq_identity_conflicts c
            WHERE c.source_quarter = target_drugs.source_quarter
              AND c.report_id = target_drugs.report_id
              AND c.drug_seq = target_drugs.drug_seq
        )
    """)
    connection.execute("""
        CREATE TEMP VIEW normalized_case_versions AS
        SELECT source_quarter, source_ordinal, source_schema, case_id, report_id,
               case_version, report_number, fda_dt, period_end,
               COUNT(*) AS exact_duplicate_count
        FROM case_versions
        GROUP BY source_quarter, source_ordinal, source_schema, case_id, report_id,
                 case_version, report_number, fda_dt, period_end
    """)

    # A report version must identify exactly one case within a source quarter.
    # Every involved case is excluded; DRUG/REAC rows cannot be safely assigned.
    connection.execute("""
        INSERT INTO case_identity_conflicts(
            conflict_type, case_id, source_quarter, report_id, detail
        )
        WITH conflicted_reports AS (
            SELECT source_quarter, report_id,
                   COUNT(DISTINCT case_id) AS distinct_case_ids
            FROM demo_identity_observations
            GROUP BY source_quarter, report_id
            HAVING COUNT(DISTINCT case_id) > 1
        )
        SELECT DISTINCT
            'same_quarter_report_multiple_cases', o.case_id,
            o.source_quarter, o.report_id,
            'distinct_case_ids=' || c.distinct_case_ids
        FROM demo_identity_observations o
        JOIN conflicted_reports c
          ON c.source_quarter = o.source_quarter
         AND c.report_id = o.report_id
    """)

    # Different normalized DEMO metadata under the same report/case key is an
    # input conflict, not a replaceable duplicate. Exact duplicate rows have
    # already been collapsed in normalized_case_versions and remain auditable.
    connection.execute("""
        INSERT INTO case_identity_conflicts(
            conflict_type, case_id, source_quarter, report_id, detail
        )
        SELECT 'same_report_case_metadata_conflict', case_id,
               source_quarter, report_id,
               'distinct_normalized_metadata_rows=' || COUNT(*)
        FROM normalized_case_versions
        GROUP BY source_quarter, report_id, case_id
        HAVING COUNT(*) > 1
    """)

    # CASEVERSION is deliberately absent from the frozen rank key. Cases with
    # more than one distinct row at the three-key maximum are unresolved and
    # excluded in full rather than resolved using an undeclared field.
    connection.execute("""
        CREATE TEMP VIEW ranked_case_versions AS
        SELECT n.*,
               DENSE_RANK() OVER (
                   PARTITION BY n.case_id
                   ORDER BY n.fda_dt DESC,
                            n.report_number DESC,
                            n.source_ordinal DESC
               ) AS frozen_key_rank
        FROM normalized_case_versions n
        WHERE NOT EXISTS (
            SELECT 1 FROM case_identity_conflicts c
            WHERE c.case_id = n.case_id
        )
    """)
    connection.execute("""
        INSERT INTO latest_tie_conflicts(
            case_id, report_id, source_schema, case_version, report_number,
            fda_dt, source_quarter, source_ordinal, period_end,
            exact_duplicate_count
        )
        WITH unresolved AS (
            SELECT case_id
            FROM ranked_case_versions
            WHERE frozen_key_rank = 1
            GROUP BY case_id
            HAVING COUNT(*) > 1
        )
        SELECT r.case_id, r.report_id, r.source_schema, r.case_version,
               r.report_number, r.fda_dt, r.source_quarter, r.source_ordinal,
               r.period_end, r.exact_duplicate_count
        FROM ranked_case_versions r
        JOIN unresolved u ON u.case_id = r.case_id
        WHERE r.frozen_key_rank = 1
    """)
    connection.execute("""
        INSERT INTO latest_cases(
            case_id, report_id, source_schema, case_version, report_number,
            fda_dt, source_quarter, source_ordinal, period_end
        )
        SELECT r.case_id, r.report_id, r.source_schema, r.case_version,
               r.report_number, r.fda_dt, r.source_quarter, r.source_ordinal,
               r.period_end
        FROM ranked_case_versions r
        WHERE r.frozen_key_rank = 1
          AND NOT EXISTS (
              SELECT 1 FROM latest_tie_conflicts t
              WHERE t.case_id = r.case_id
          )
    """)
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_case_versions_case_id "
        "ON case_versions(case_id)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_case_versions_report_version "
        "ON case_versions(source_quarter, report_id)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_latest_cases_report_version "
        "ON latest_cases(source_quarter, report_id)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_reactions_report_version "
        "ON reactions(source_quarter, report_id)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_target_drugs_report_version "
        "ON target_drugs(source_quarter, report_id)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_ps_presence_report_version "
        "ON ps_report_presence(source_quarter, report_id)"
    )
    connection.commit()
    raw_versions = connection.execute("SELECT COUNT(*) FROM case_versions").fetchone()[0]
    normalized_versions = connection.execute(
        "SELECT COUNT(*) FROM normalized_case_versions"
    ).fetchone()[0]
    latest_cases = connection.execute("SELECT COUNT(*) FROM latest_cases").fetchone()[0]
    metrics = {
        "case_versions_before_dedup": raw_versions,
        "normalized_distinct_case_versions": normalized_versions,
        "exact_duplicate_demo_rows_collapsed": raw_versions - normalized_versions,
        "unique_cases_before_conflict_exclusion": connection.execute(
            "SELECT COUNT(DISTINCT case_id) FROM normalized_case_versions"
        ).fetchone()[0],
        "unique_cases_latest": latest_cases,
        "case_versions_removed_by_latest_rule": raw_versions - latest_cases,
        "observed_identity_conflict_case_ids": connection.execute(
            "SELECT COUNT(DISTINCT case_id) FROM case_identity_conflicts"
        ).fetchone()[0],
        "identity_conflict_cases_excluded": connection.execute(
            """
            SELECT COUNT(DISTINCT c.case_id)
            FROM case_identity_conflicts c
            JOIN normalized_case_versions n ON n.case_id = c.case_id
            """
        ).fetchone()[0],
        "same_quarter_report_multiple_case_conflict_reports": connection.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT source_quarter, report_id
                FROM case_identity_conflicts
                WHERE conflict_type = 'same_quarter_report_multiple_cases'
                GROUP BY source_quarter, report_id
            )
            """
        ).fetchone()[0],
        "same_report_case_metadata_conflict_keys": connection.execute(
            """
            SELECT COUNT(*) FROM case_identity_conflicts
            WHERE conflict_type = 'same_report_case_metadata_conflict'
            """
        ).fetchone()[0],
        "latest_three_key_tie_conflict_cases_excluded": connection.execute(
            "SELECT COUNT(DISTINCT case_id) FROM latest_tie_conflicts"
        ).fetchone()[0],
        "latest_three_key_tie_conflict_rows": connection.execute(
            "SELECT COUNT(*) FROM latest_tie_conflicts"
        ).fetchone()[0],
        "distinct_nonnumeric_case_ids_retained_exact": connection.execute(
            """
            SELECT COUNT(DISTINCT case_id) FROM normalized_case_versions
            WHERE case_id GLOB '*[^0-9]*'
            """
        ).fetchone()[0],
        "distinct_leading_zero_case_ids_retained_exact": connection.execute(
            """
            SELECT COUNT(DISTINCT case_id) FROM normalized_case_versions
            WHERE LENGTH(case_id) > 1 AND case_id LIKE '0%'
                  AND case_id NOT GLOB '*[^0-9]*'
            """
        ).fetchone()[0],
        "cross_quarter_report_id_collision_ids": connection.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT report_id
                FROM (
                    SELECT DISTINCT source_quarter, report_id
                    FROM normalized_case_versions
                )
                GROUP BY report_id HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0],
        "ps_drug_observation_rows": connection.execute(
            "SELECT COUNT(*) FROM ps_drug_observations"
        ).fetchone()[0],
        "normalized_distinct_ps_drug_observations": connection.execute(
            "SELECT COUNT(*) FROM normalized_ps_drug_observations"
        ).fetchone()[0],
        "exact_duplicate_ps_drug_observations_collapsed": connection.execute(
            """
            SELECT COALESCE(SUM(exact_duplicate_count - 1), 0)
            FROM normalized_ps_drug_observations
            """
        ).fetchone()[0],
        "drug_seq_identity_conflict_keys": connection.execute(
            "SELECT COUNT(*) FROM drug_seq_identity_conflicts"
        ).fetchone()[0],
        "drug_seq_identity_conflict_observation_rows": connection.execute(
            """
            SELECT COALESCE(SUM(observation_row_count), 0)
            FROM drug_seq_identity_conflicts
            """
        ).fetchone()[0],
        "latest_cases_with_any_ps_target": connection.execute(
            """
            SELECT COUNT(DISTINCT l.case_id)
            FROM latest_cases l JOIN target_drugs d
              ON d.source_quarter = l.source_quarter
             AND d.report_id = l.report_id
            """
        ).fetchone()[0],
        "latest_cases_with_any_primary_ic_eligible_target": connection.execute(
            """
            SELECT COUNT(DISTINCT l.case_id)
            FROM latest_cases l JOIN target_drugs d
              ON d.source_quarter = l.source_quarter
             AND d.report_id = l.report_id
            WHERE d.primary_ic_eligible = 1
            """
        ).fetchone()[0],
        "latest_cases_with_any_ps": connection.execute(
            """
            SELECT COUNT(*) FROM latest_cases l
            WHERE EXISTS (
                SELECT 1 FROM ps_report_presence p
                WHERE p.source_quarter = l.source_quarter
                  AND p.report_id = l.report_id
            )
            """
        ).fetchone()[0],
        "latest_cases_with_any_pt": connection.execute(
            """
            SELECT COUNT(*) FROM latest_cases l
            WHERE EXISTS (
                SELECT 1 FROM reactions r
                WHERE r.source_quarter = l.source_quarter
                  AND r.report_id = l.report_id
            )
            """
        ).fetchone()[0],
        "latest_cases_background_eligible_any_ps_and_any_pt": connection.execute(
            """
            SELECT COUNT(*) FROM latest_cases l
            WHERE EXISTS (
                SELECT 1 FROM ps_report_presence p
                WHERE p.source_quarter = l.source_quarter
                  AND p.report_id = l.report_id
            )
              AND EXISTS (
                SELECT 1 FROM reactions r
                WHERE r.source_quarter = l.source_quarter
                  AND r.report_id = l.report_id
            )
            """
        ).fetchone()[0],
        "distinct_pt_rows_all_versions": connection.execute(
            "SELECT COUNT(*) FROM reactions"
        ).fetchone()[0],
        "distinct_pt_rows_latest_versions": connection.execute(
            """
            SELECT COUNT(*) FROM reactions r
            JOIN latest_cases l
              ON l.source_quarter = r.source_quarter
             AND l.report_id = r.report_id
            """
        ).fetchone()[0],
    }
    return {key: int(value) for key, value in metrics.items()}


def export_query_parquet(
    connection: sqlite3.Connection,
    query: str,
    path: Path,
    schema: pa.Schema,
    batch_size: int = 100_000,
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    cursor = connection.execute(query)
    columns = [item[0] for item in cursor.description]
    if columns != schema.names:
        raise ValueError(f"SQL export columns {columns} differ from schema {schema.names}")
    writer: pq.ParquetWriter | None = None
    rows_total = 0
    try:
        while True:
            rows = cursor.fetchmany(batch_size)
            if not rows:
                break
            arrays = []
            for index, field in enumerate(schema):
                values = [row[index] for row in rows]
                if pa.types.is_boolean(field.type):
                    values = [None if value is None else bool(value) for value in values]
                arrays.append(pa.array(values, type=field.type))
            table = pa.Table.from_arrays(arrays, schema=schema)
            if writer is None:
                writer = pq.ParquetWriter(
                    temporary, schema=schema, compression="zstd", use_dictionary=True
                )
            writer.write_table(table)
            rows_total += len(rows)
        if writer is None:
            writer = pq.ParquetWriter(
                temporary, schema=schema, compression="zstd", use_dictionary=True
            )
    finally:
        if writer is not None:
            writer.close()
    os.replace(temporary, path)
    return rows_total


def write_tsv_gz(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", newline="") as handle:
        frame.to_csv(handle, sep="\t", index=False, lineterminator="\n")
    os.replace(temporary, path)


def file_record(path: Path, rows: int | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "path": relative_path(path),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }
    if rows is not None:
        record["rows"] = int(rows)
    return record


def finalize_outputs(
    connection: sqlite3.Connection,
    run_root: Path,
    targets: pd.DataFrame,
    parent_strata: pd.DataFrame,
    cohort_audit: Mapping[str, Any],
    lexicon: TargetLexicon,
    quarter_audits: list[dict[str, Any]],
    dedup_counts: Mapping[str, int],
    alias_counts: Mapping[str, int],
    config: Mapping[str, Any],
    config_path: Path,
    target_cohort_config: Mapping[str, Any],
    target_cohort_config_path: Path,
    source_manifest_path: Path,
    membership_input_path: Path,
    target_input_path: Path,
    products_path: Path,
    database_path: Path,
    smoke: bool,
    release_bundle: Mapping[str, Any] | None,
    validation_receipt_path: Path | None,
) -> dict[str, Any]:
    run_root.mkdir(parents=True, exist_ok=True)
    target_output = run_root / "dilirank_safe_target_projection.parquet"
    target_frame = targets[TARGET_SAFE_COLUMNS].copy()
    if len(target_frame) != 479 or list(target_frame.columns) != TARGET_SAFE_COLUMNS:
        raise ValueError("formal target projection must be exactly 479 rows by seven columns")
    pq.write_table(
        pa.Table.from_pandas(target_frame, preserve_index=False),
        target_output,
        compression="zstd",
    )

    identity_output = run_root / "dilirank_analysis_identity_projection.parquet"
    identity_frame = target_frame.copy()
    identity_frame["target_parent_id"] = [
        target_parent_id(row) for row in identity_frame.to_dict(orient="records")
    ]
    identity_frame["normalized_compound_name"] = identity_frame["compound_name"].map(
        normalize_name
    )
    identity_frame["analysis_active_moiety_id"] = identity_frame["target_parent_id"]
    identity_frame["identity_semantics"] = (
        "structure_parent_proxy_not_regulatory_active_moiety"
    )
    pq.write_table(
        pa.Table.from_pandas(identity_frame, preserve_index=False),
        identity_output,
        compression="zstd",
    )

    alias_output = run_root / "dilirank_safe_identity_alias_projection.parquet"
    alias_frame = lexicon.frame[TARGET_SAFE_COLUMNS].copy()
    if len(alias_frame) != 484:
        raise ValueError("safe identity alias projection must contain 484 frozen old rows")
    pq.write_table(
        pa.Table.from_pandas(alias_frame, preserve_index=False),
        alias_output,
        compression="zstd",
    )

    parent_strata_output = run_root / "dilirank_parent_stratum_membership.parquet"
    pq.write_table(
        pa.Table.from_pandas(parent_strata, preserve_index=False),
        parent_strata_output,
        compression="zstd",
    )

    crosswalk_output = run_root / "drugsatfda_identity_crosswalk.parquet"
    crosswalk_frame = pd.DataFrame(
        [
            {
                "normalized_product_alias": alias,
                "analysis_active_moiety_ids": "|".join(parents),
                "candidate_parent_count": len(parents),
                "primary_ic_identity_eligible": len(parents) == 1,
                "identity_semantics": "structure_parent_proxy_not_regulatory_active_moiety",
            }
            for alias, parents in sorted(lexicon.product_aliases.items())
        ]
    )
    pq.write_table(
        pa.Table.from_pandas(crosswalk_frame, preserve_index=False),
        crosswalk_output,
        compression="zstd",
    )

    latest_output = run_root / "latest_visible_cases.parquet"
    latest_schema = pa.schema(
        [
            ("case_id", pa.string()),
            ("report_id", pa.string()),
            ("source_schema", pa.string()),
            ("case_version", pa.int64()),
            ("report_number", pa.int64()),
            ("fda_dt", pa.string()),
            ("source_quarter", pa.string()),
            ("source_ordinal", pa.int64()),
            ("period_end", pa.string()),
            ("has_any_ps", pa.bool_()),
            ("has_any_pt", pa.bool_()),
            ("background_eligible_any_ps_and_any_pt", pa.bool_()),
        ]
    )
    latest_rows = export_query_parquet(
        connection,
        """
        SELECT l.case_id, l.report_id, l.source_schema, l.case_version,
               l.report_number, l.fda_dt, l.source_quarter, l.source_ordinal,
               l.period_end,
               EXISTS(
                   SELECT 1 FROM ps_report_presence p
                   WHERE p.source_quarter = l.source_quarter
                     AND p.report_id = l.report_id
               ) AS has_any_ps,
               EXISTS(
                   SELECT 1 FROM reactions r
                   WHERE r.source_quarter = l.source_quarter
                     AND r.report_id = l.report_id
               ) AS has_any_pt,
               (
                   EXISTS(
                       SELECT 1 FROM ps_report_presence p
                       WHERE p.source_quarter = l.source_quarter
                         AND p.report_id = l.report_id
                   )
                   AND EXISTS(
                       SELECT 1 FROM reactions r
                       WHERE r.source_quarter = l.source_quarter
                         AND r.report_id = l.report_id
                   )
               ) AS background_eligible_any_ps_and_any_pt
        FROM latest_cases l ORDER BY l.case_id
        """,
        latest_output,
        latest_schema,
    )

    drug_output = run_root / "ps_target_drug_mappings.parquet"
    drug_schema = pa.schema(
        [
            ("case_id", pa.string()),
            ("report_id", pa.string()),
            ("source_quarter", pa.string()),
            ("drug_seq", pa.string()),
            ("raw_drugname", pa.string()),
            ("raw_prod_ai", pa.string()),
            ("normalized_identity", pa.string()),
            ("mapping_status", pa.string()),
            ("mapping_method", pa.string()),
            ("target_parent_id", pa.string()),
            ("analysis_active_moiety_id", pa.string()),
            ("identity_semantics", pa.string()),
            ("target_ltkb_ids", pa.string()),
            ("candidate_parent_count", pa.int64()),
            ("component_count", pa.int64()),
            ("unmapped_component_count", pa.int64()),
            ("primary_ic_eligible", pa.bool_()),
        ]
    )
    drug_rows = export_query_parquet(
        connection,
        """
        SELECT l.case_id, d.report_id, d.source_quarter, d.drug_seq,
               d.raw_drugname, d.raw_prod_ai, d.normalized_identity,
               d.mapping_status, d.mapping_method, d.target_parent_id,
               d.analysis_active_moiety_id, d.identity_semantics,
               d.target_ltkb_ids, d.candidate_parent_count,
               d.component_count, d.unmapped_component_count,
               d.primary_ic_eligible
        FROM target_drugs d
        JOIN latest_cases l
          ON l.source_quarter = d.source_quarter
         AND l.report_id = d.report_id
        ORDER BY l.case_id, d.drug_seq, d.target_parent_id
        """,
        drug_output,
        drug_schema,
    )

    quarter_output = run_root / "quarter_parse_audit.tsv.gz"
    quarter_frame = pd.DataFrame(quarter_audits).sort_values("quarter").fillna(0)
    write_tsv_gz(quarter_frame, quarter_output)

    mapping_output = run_root / "drug_mapping_coverage.tsv.gz"
    mapping_frame = pd.read_sql_query(
        """
        SELECT source_quarter, mapping_status, mapping_method,
               SUM(ps_row_count) AS ps_row_count,
               COUNT(*) AS distinct_normalized_name_records
        FROM drug_name_audit
        GROUP BY source_quarter, mapping_status, mapping_method
        ORDER BY source_quarter, mapping_status, mapping_method
        """,
        connection,
    )
    write_tsv_gz(mapping_frame, mapping_output)

    ambiguity_output = run_root / "drug_mapping_ambiguity.tsv.gz"
    ambiguity_frame = pd.read_sql_query(
        """
        SELECT source_quarter, normalized_drugname, raw_drugname_example,
               mapping_status, mapping_method, candidate_parent_ids,
               candidate_parent_count, ps_row_count
        FROM drug_name_audit
        WHERE candidate_parent_count > 1 OR mapping_status = 'multiple_or_partial'
        ORDER BY ps_row_count DESC, source_quarter, normalized_drugname
        """,
        connection,
    )
    write_tsv_gz(ambiguity_frame, ambiguity_output)

    drug_seq_conflict_output = run_root / "drug_seq_identity_conflicts.tsv.gz"
    drug_seq_conflict_frame = pd.read_sql_query(
        """
        SELECT c.observation_row_count,
               c.distinct_normalized_observation_count,
               o.source_quarter, o.source_row_ordinal, o.report_id, o.drug_seq,
               o.raw_drugname, o.raw_prod_ai, o.normalized_identity,
               o.mapping_status, o.mapping_method, o.candidate_parent_ids,
               o.candidate_parent_count, o.component_count,
               o.unmapped_component_count, o.initial_primary_ic_eligible
        FROM drug_seq_identity_conflicts c
        JOIN ps_drug_observations o
          ON o.source_quarter = c.source_quarter
         AND o.report_id = c.report_id
         AND o.drug_seq = c.drug_seq
        ORDER BY o.source_quarter, o.report_id, o.drug_seq,
                 o.source_row_ordinal
        """,
        connection,
    )
    write_tsv_gz(drug_seq_conflict_frame, drug_seq_conflict_output)

    tie_conflict_output = run_root / "latest_case_tie_conflicts.tsv.gz"
    tie_conflict_frame = pd.read_sql_query(
        """
        SELECT case_id, report_id, source_schema, case_version, report_number,
               fda_dt, source_quarter, source_ordinal, period_end,
               exact_duplicate_count
        FROM latest_tie_conflicts
        ORDER BY case_id, source_quarter, report_id
        """,
        connection,
    )
    write_tsv_gz(tie_conflict_frame, tie_conflict_output)

    input_conflict_output = run_root / "demo_input_conflicts.tsv.gz"
    input_conflict_frame = pd.read_sql_query(
        """
        SELECT c.conflict_type, c.detail, o.source_quarter,
               o.source_row_ordinal, o.case_id, o.report_id,
               o.retention_status, v.source_schema, v.case_version,
               v.report_number, v.fda_dt, v.source_ordinal, v.period_end
        FROM case_identity_conflicts c
        JOIN demo_identity_observations o
          ON o.source_quarter = c.source_quarter
         AND o.report_id = c.report_id
         AND o.case_id = c.case_id
        LEFT JOIN case_versions v
          ON v.source_quarter = o.source_quarter
         AND v.source_row_ordinal = o.source_row_ordinal
        ORDER BY c.conflict_type, o.source_quarter, o.report_id,
                 o.case_id, o.source_row_ordinal
        """,
        connection,
    )
    write_tsv_gz(input_conflict_frame, input_conflict_output)

    report_collision_output = run_root / "cross_quarter_report_id_collisions.tsv.gz"
    report_collision_frame = pd.read_sql_query(
        """
        WITH pairs AS (
            SELECT DISTINCT source_quarter, report_id, case_id
            FROM normalized_case_versions
        )
        SELECT report_id,
               COUNT(DISTINCT source_quarter) AS source_quarter_count,
               COUNT(DISTINCT case_id) AS distinct_case_id_count,
               GROUP_CONCAT(DISTINCT source_quarter) AS source_quarters
        FROM pairs
        GROUP BY report_id
        HAVING COUNT(DISTINCT source_quarter) > 1
        ORDER BY report_id
        """,
        connection,
    )
    write_tsv_gz(report_collision_frame, report_collision_output)

    background_audit_output = run_root / "background_eligibility_audit.json"
    background_audit_record = {
        "definition": "latest retained report has at least one PS row and at least one nonempty raw PT",
        "join_key": ["source_quarter", "report_id"],
        "target_identity_mapping_required": False,
        "latest_cases": int(dedup_counts["unique_cases_latest"]),
        "latest_cases_with_any_ps": int(dedup_counts["latest_cases_with_any_ps"]),
        "latest_cases_with_any_pt": int(dedup_counts["latest_cases_with_any_pt"]),
        "latest_cases_background_eligible_any_ps_and_any_pt": int(
            dedup_counts["latest_cases_background_eligible_any_ps_and_any_pt"]
        ),
        "pt_termset_read": False,
        "endpoint_flag_created": False,
    }
    atomic_json(background_audit_output, background_audit_record)

    endpoint_block = run_root / "REACTION_ENDPOINTS_NOT_CONSTRUCTED.json"
    endpoint_record = {
        "status": "RAW_PT_ONLY_ENDPOINT_BLOCKED",
        "outcome_blind": True,
        "raw_reaction_policy": config["reaction_scope"]["raw_policy"],
        "reason": (
            "This deterministic normalization-only builder is prohibited from "
            "reading or applying the separately frozen endpoint term set."
        ),
        "dili_event_flags_created": False,
        "association_statistics_created": False,
        "model_features_created": False,
    }
    atomic_json(endpoint_block, endpoint_record)

    connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    connection.commit()
    outputs = {
        "sqlite": file_record(database_path),
        "target_projection": file_record(target_output, len(target_frame)),
        "analysis_identity_projection": file_record(
            identity_output, len(identity_frame)
        ),
        "safe_identity_alias_projection": file_record(alias_output, len(alias_frame)),
        "parent_stratum_membership": file_record(
            parent_strata_output, len(parent_strata)
        ),
        "identity_crosswalk": file_record(crosswalk_output, len(crosswalk_frame)),
        "latest_cases": file_record(latest_output, latest_rows),
        "ps_target_drugs": file_record(drug_output, drug_rows),
        "quarter_audit": file_record(quarter_output, len(quarter_frame)),
        "mapping_audit": file_record(mapping_output, len(mapping_frame)),
        "ambiguity_audit": file_record(ambiguity_output, len(ambiguity_frame)),
        "drug_seq_identity_conflict_audit": file_record(
            drug_seq_conflict_output, len(drug_seq_conflict_frame)
        ),
        "latest_tie_conflict_audit": file_record(
            tie_conflict_output, len(tie_conflict_frame)
        ),
        "demo_input_conflict_audit": file_record(
            input_conflict_output, len(input_conflict_frame)
        ),
        "cross_quarter_report_id_collision_audit": file_record(
            report_collision_output, len(report_collision_frame)
        ),
        "background_eligibility_audit": file_record(background_audit_output),
        "endpoint_block": file_record(endpoint_block),
    }
    manifest: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "processing_version": PROCESSING_VERSION,
        "status": "SMOKE_RAW_NORMALIZATION_COMPLETE" if smoke else "RAW_NORMALIZATION_COMPLETE",
        "outcome_blind": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "cutoff": config["historical_cutoff"],
        "case_version_resolution": {
            "case_id_unified_from": ["CASE", "CASEID"],
            "report_id_unified_from": ["ISR", "PRIMARYID"],
            "materialized_latest_rule": (
                "within case_id: FDA_DT descending, then numeric ISR/PRIMARYID "
                "descending, source ordinal descending; CASEVERSION and report_id "
                "text are audit-only and never break a three-key tie"
            ),
            "unresolved_three_key_tie_policy": "exclude entire case and export every tied normalized row",
            "same_quarter_report_identity_conflict_policy": "exclude every involved case and report mapping",
            "exact_duplicate_demo_policy": "collapse only rows identical on all normalized metadata fields and count them",
            "drug_reaction_synchronization_join_key": [
                "source_quarter",
                "report_id",
            ],
            **{key: int(value) for key, value in dedup_counts.items()},
        },
        "identity_mapping": {key: int(value) for key, value in alias_counts.items()},
        "identity_projection_contract": {
            "dilirank_source_columns": TARGET_SAFE_COLUMNS,
            "dilirank_source_columns_sha256": canonical_json_sha256(TARGET_SAFE_COLUMNS),
            "drugsatfda_source_columns": ["DrugName", "ActiveIngredient"],
            "drugsatfda_source_columns_sha256": canonical_json_sha256(
                ["DrugName", "ActiveIngredient"]
            ),
            "identity_semantics": "structure_parent_proxy_not_regulatory_active_moiety",
            "primary_ic_identity_gate": (
                "candidate_parent_count=1 AND component_count=1 AND "
                "unmapped_component_count=0"
            ),
            "drug_seq_conflict_gate": (
                "within source_quarter,report_id,drug_seq retain every PS "
                "observation; if more than one distinct normalized identity or "
                "mapping exists, all candidate rows are primary-ineligible"
            ),
        },
        "frozen_target_cohort": {
            **dict(cohort_audit),
            "unit": "parent_structure_id by old_label_stratum",
            "mapper_alias_rows": 484,
            "mapper_parent_universe": 479,
            "canonical_target_projection_shape": [479, 7],
            "canonical_target_projection_columns": TARGET_SAFE_COLUMNS,
            "old_label_stratum_used_for_membership_only": True,
            "post_v1_new_identity_admitted": False,
        },
        "inputs": {
            "config": file_record(config_path),
            "target_cohort_config": file_record(target_cohort_config_path),
            "source_manifest": file_record(source_manifest_path),
            "target_membership_source_three_columns_only": file_record(
                membership_input_path
            ),
            "dilirank_safe_structure_source_seven_columns_only": file_record(
                target_input_path
            ),
            "drugsatfda_identity_source": file_record(products_path),
        },
        "software": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "pyarrow": pa.__version__,
            "sqlite": sqlite3.sqlite_version,
            "builder_bundle_sha256": script_sha256(),
        },
        "outputs": outputs,
    }
    if release_bundle is not None:
        release = release_bundle["release"]
        manifest["normalization_release"] = {
            "decision": "ACCEPT_MATERIAL_NONSCIENTIFIC_ACQUISITION_DEVIATION_FOR_NORMALIZATION_ONLY",
            "formal_normalization_authorized": True,
            "feature_build_authorized": False,
            "known_http_requests_per_affected_package": 5,
            "affected_packages": release["affected_packages"],
            "mandatory_disclosure": release["mandatory_disclosure"],
            "residual_provenance_limitation": release[
                "residual_provenance_limitation"
            ],
            "request_level_audit_precedes_launcher_ledger_for_counting": True,
            "perfect_server_response_attestation_claimed": False,
            "bindings": {
                "normalization_release_config": file_record(
                    release_bundle["release_path"]
                ),
                "independent_ruling": file_record(release_bundle["ruling_path"]),
                "retry_cap_deviation_audit": file_record(
                    release_bundle["deviation_path"]
                ),
                "launcher_level_attempt_ledger": file_record(
                    release_bundle["ledger_path"]
                ),
                "terminal_failure_receipts": [
                    {
                        "quarter": record["quarter"],
                        **file_record(path),
                    }
                    for record, path in zip(
                        release_bundle["terminal_receipt_records"],
                        release_bundle["terminal_receipt_paths"],
                    )
                ],
                "final_protocol_lock_hash_context_only": file_record(
                    release_bundle["protocol_lock_path"]
                ),
                "validate_only_receipt": file_record(validation_receipt_path),
            },
        }
    manifest["manifest_payload_sha256"] = canonical_json_sha256(manifest)
    manifest_path = run_root / "output_manifest.json"
    atomic_json(manifest_path, manifest)
    complete = {
        "status": manifest["status"],
        "protocol_id": config["protocol_id"],
        "outcome_blind": True,
        "output_manifest": file_record(manifest_path),
        "manifest_payload_sha256": manifest["manifest_payload_sha256"],
        "reaction_endpoint_status": endpoint_record["status"],
    }
    atomic_json(run_root / "RUN_COMPLETE.json", complete)
    return manifest


def validate_only(
    config_path: Path,
    normalization_release_config_path: Path,
    target_cohort_config_path: Path,
    run_root: Path,
) -> dict[str, Any]:
    config = load_config(config_path)
    source_manifest, source_manifest_path = read_source_manifest(config)
    release_bundle = load_normalization_release(
        normalization_release_config_path, source_manifest
    )
    target_cohort = load_target_cohort_config(target_cohort_config_path)
    _, canonical, parent_strata, membership_path, structure_path, cohort_audit = (
        load_safe_targets(config, target_cohort)
    )
    source_validation = validate_source_packages(source_manifest)
    run_root.mkdir(parents=True, exist_ok=True)
    receipt_path = run_root / "SOURCE_VALIDATE_ONLY.json"
    if receipt_path.exists():
        raise FileExistsError(f"validate-only receipt is immutable: {receipt_path}")
    release = release_bundle["release"]
    receipt: dict[str, Any] = {
        "status": "SOURCE_VALIDATE_ONLY_PASS_NORMALIZATION_ONLY",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "processing_version": PROCESSING_VERSION,
        "outcome_blind": True,
        "source_validation": source_validation,
        "target_cohort_validation": {
            **cohort_audit,
            "canonical_projection_shape": [int(len(canonical)), len(canonical.columns)],
            "parent_stratum_membership_rows": int(len(parent_strata)),
        },
        "bindings": {
            "config": file_record(config_path),
            "normalization_release_config": file_record(
                normalization_release_config_path
            ),
            "target_cohort_config": file_record(target_cohort_config_path),
            "source_manifest": file_record(source_manifest_path),
            "independent_ruling": file_record(release_bundle["ruling_path"]),
            "retry_cap_deviation_audit": file_record(
                release_bundle["deviation_path"]
            ),
            "launcher_level_attempt_ledger": file_record(
                release_bundle["ledger_path"]
            ),
            "terminal_failure_receipts": [
                {
                    "quarter": record["quarter"],
                    **file_record(path),
                }
                for record, path in zip(
                    release_bundle["terminal_receipt_records"],
                    release_bundle["terminal_receipt_paths"],
                )
            ],
            "final_protocol_lock_hash_context_only": file_record(
                release_bundle["protocol_lock_path"]
            ),
            "target_membership_source_three_columns_only": file_record(
                membership_path
            ),
            "safe_structure_source_seven_columns_only": file_record(structure_path),
            "builder_bundle_sha256": script_sha256(),
        },
        "affected_packages": release["affected_packages"],
        "known_http_requests_per_affected_package": 5,
        "mandatory_disclosure": release["mandatory_disclosure"],
        "residual_provenance_limitation": release[
            "residual_provenance_limitation"
        ],
        "formal_normalization_authorized": True,
        "feature_build_authorized": False,
        "pt_termset_read": False,
        "endpoint_flag_created": False,
        "association_or_model_output_created": False,
    }
    receipt["receipt_payload_sha256"] = canonical_json_sha256(receipt)
    atomic_json(receipt_path, receipt)
    return receipt


def build(
    config_path: Path,
    *,
    normalization_release_config_path: Path,
    target_cohort_config_path: Path,
    run_root_override: Path | None,
    quarters: set[str] | None,
    smoke: bool,
) -> dict[str, Any]:
    config = load_config(config_path)
    target_cohort_config = load_target_cohort_config(target_cohort_config_path)
    source_manifest, source_manifest_path = read_source_manifest(config)
    release_bundle = None
    if not smoke:
        release_bundle = load_normalization_release(
            normalization_release_config_path, source_manifest
        )
    all_packages = list(source_manifest["packages"])
    if smoke:
        if not quarters or len(quarters) != 1:
            raise ValueError("real-data smoke requires exactly one --quarter")
    elif quarters is not None:
        raise ValueError("formal raw normalization must consume all 48 quarters")
    elif source_manifest["status"] != release_bundle["release"][
        "source_manifest_required_status"
    ]:
        raise ValueError("formal normalization source status lacks the bound ruling")
    selected = [
        package
        for package in all_packages
        if quarters is None or package["quarter"] in quarters
    ]
    if len(selected) != (1 if smoke else 48):
        raise ValueError("selected package count differs from the frozen execution mode")
    for package in selected:
        if not package.get("downloaded"):
            raise FileNotFoundError(f"selected package not downloaded: {package['quarter']}")
        if package["period_end"] > config["historical_cutoff"]["inclusive_date"]:
            raise ValueError(f"package period exceeds historical cutoff: {package['quarter']}")

    run_root = (
        resolve_path(run_root_override)
        if run_root_override is not None
        else resolve_path(config["outputs"]["run_root"])
    )
    run_root.mkdir(parents=True, exist_ok=True)
    validation_receipt_path = run_root / "SOURCE_VALIDATE_ONLY.json"
    if not smoke:
        if not validation_receipt_path.exists():
            raise FileNotFoundError(
                "formal normalization requires a prior validate-only receipt in its run root"
            )
        validation_receipt = json.loads(
            validation_receipt_path.read_text(encoding="utf-8")
        )
        receipt_payload_hash = validation_receipt.pop("receipt_payload_sha256", None)
        computed_receipt_hash = canonical_json_sha256(validation_receipt)
        validation_receipt["receipt_payload_sha256"] = receipt_payload_hash
        if receipt_payload_hash != computed_receipt_hash:
            raise ValueError("validate-only receipt payload hash mismatch")
        if validation_receipt.get("status") != (
            "SOURCE_VALIDATE_ONLY_PASS_NORMALIZATION_ONLY"
        ):
            raise ValueError("validate-only receipt does not release normalization")
        if validation_receipt.get("feature_build_authorized") is not False:
            raise ValueError("validate-only receipt unexpectedly releases feature build")
        if validation_receipt["bindings"]["builder_bundle_sha256"] != script_sha256():
            raise ValueError("builder changed after validate-only preflight")
        if provenance_record(
            validation_receipt["bindings"]["source_manifest"]
        ) != provenance_record(file_record(source_manifest_path)):
            raise ValueError(
                "current source manifest differs from the validate-only receipt"
            )
        for binding_name, current_path in (
            ("config", config_path),
            ("normalization_release_config", normalization_release_config_path),
            ("target_cohort_config", target_cohort_config_path),
        ):
            if provenance_record(
                validation_receipt["bindings"][binding_name]
            ) != provenance_record(file_record(current_path)):
                raise ValueError(
                    f"{binding_name} differs from the validate-only receipt"
                )
        if provenance_record(
            validation_receipt["bindings"]["launcher_level_attempt_ledger"]
        ) != provenance_record(file_record(release_bundle["ledger_path"])):
            raise ValueError("launcher ledger differs from validate-only receipt")
        receipt_terminal_records = [
            {"quarter": item["quarter"], **provenance_record(item)}
            for item in validation_receipt["bindings"][
                "terminal_failure_receipts"
            ]
        ]
        if receipt_terminal_records != release_bundle["terminal_receipt_records"]:
            raise ValueError("terminal receipts differ from validate-only receipt")

    (
        lexicon,
        targets,
        parent_strata,
        cohort_audit,
        alias_counts,
        membership_path,
        target_path,
        products_path,
    ) = build_identity_lexicon(config, target_cohort_config)
    complete_path = run_root / "RUN_COMPLETE.json"
    if complete_path.exists():
        raise FileExistsError(f"completed evidence run is immutable: {complete_path}")
    database_path = run_root / "faers_history_normalized.sqlite"
    metadata = {
        "protocol_id": str(config["protocol_id"]),
        "processing_version": PROCESSING_VERSION,
        "builder_bundle_sha256": script_sha256(),
        "config_sha256": sha256_file(config_path),
        "target_cohort_config_sha256": sha256_file(target_cohort_config_path),
        "source_manifest_sha256": sha256_file(source_manifest_path),
        "cutoff": str(config["historical_cutoff"]["inclusive_date"]),
        "execution_mode": "smoke" if smoke else "formal_48_quarter",
    }
    if release_bundle is not None:
        metadata.update(
            {
                "normalization_release_config_sha256": sha256_file(
                    normalization_release_config_path
                ),
                "independent_ruling_sha256": sha256_file(
                    release_bundle["ruling_path"]
                ),
                "retry_cap_deviation_audit_sha256": sha256_file(
                    release_bundle["deviation_path"]
                ),
                "launcher_level_attempt_ledger_sha256": sha256_file(
                    release_bundle["ledger_path"]
                ),
                "terminal_failure_receipt_bundle_sha256": canonical_json_sha256(
                    release_bundle["terminal_receipt_records"]
                ),
                "protocol_lock_context_sha256": sha256_file(
                    release_bundle["protocol_lock_path"]
                ),
                "validate_only_receipt_sha256": sha256_file(
                    validation_receipt_path
                ),
            }
        )
    connection = initialize_database(database_path, metadata)
    try:
        quarter_audits = [
            process_package(
                connection,
                package,
                lexicon,
                str(config["historical_cutoff"]["inclusive_date"]),
            )
            for package in selected
        ]
        dedup_counts = materialize_latest_cases(connection)
        manifest = finalize_outputs(
            connection,
            run_root,
            targets,
            parent_strata,
            cohort_audit,
            lexicon,
            quarter_audits,
            dedup_counts,
            alias_counts,
            config,
            config_path,
            target_cohort_config,
            target_cohort_config_path,
            source_manifest_path,
            membership_path,
            target_path,
            products_path,
            database_path,
            smoke,
            release_bundle,
            validation_receipt_path if not smoke else None,
        )
    finally:
        connection.close()
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--target-cohort-config", type=Path, default=DEFAULT_TARGET_COHORT_CONFIG
    )
    parser.add_argument(
        "--normalization-release-config",
        type=Path,
        default=DEFAULT_RELEASE_CONFIG,
    )
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--quarter", action="append", dest="quarters")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.validate_only:
        if args.smoke or args.quarters:
            raise ValueError("validate-only is the formal 48-package preflight")
        if args.run_root is None:
            raise ValueError("validate-only requires an explicit unique --run-root")
        receipt = validate_only(
            resolve_path(args.config),
            resolve_path(args.normalization_release_config),
            resolve_path(args.target_cohort_config),
            resolve_path(args.run_root),
        )
        print(
            json.dumps(
                {
                    "status": receipt["status"],
                    "verified_package_count": receipt["source_validation"][
                        "verified_package_count"
                    ],
                    "verified_total_bytes": receipt["source_validation"][
                        "verified_total_bytes"
                    ],
                    "target_parent_stratum_units": receipt[
                        "target_cohort_validation"
                    ]["parent_stratum_units"],
                    "receipt_payload_sha256": receipt["receipt_payload_sha256"],
                },
                sort_keys=True,
            )
        )
        return 0
    manifest = build(
        resolve_path(args.config),
        normalization_release_config_path=resolve_path(
            args.normalization_release_config
        ),
        target_cohort_config_path=resolve_path(args.target_cohort_config),
        run_root_override=args.run_root,
        quarters=set(args.quarters) if args.quarters else None,
        smoke=bool(args.smoke),
    )
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "latest_cases": manifest["case_version_resolution"]["unique_cases_latest"],
                "manifest_payload_sha256": manifest["manifest_payload_sha256"],
                "reaction_endpoint_status": "RAW_PT_ONLY_ENDPOINT_BLOCKED",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
