#!/usr/bin/env python
"""Extend the historical FAERS database through 2025 for the 479 target drugs.

The 2004-2015 normalized database is copied as the starting point. New quarters
retain all DEMO rows needed for cross-quarter case-version selection and all PS
drug rows needed for identity conflict handling. REAC rows are retained only
for reports containing a mapped target drug, which keeps the extension focused
without changing any target-drug case count.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import time
import zipfile
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_faers_history_evidence import (
    BATCH_SIZE,
    flush_batch,
    materialize_latest_cases,
    normalize_pt,
    process_demographics,
    process_drugs,
    require_headers,
)
from scripts.faers_drug_identity import (
    TARGET_SAFE_COLUMNS,
    TargetLexicon,
    build_drugsatfda_aliases,
)
from scripts.faers_history_common import (
    find_table_member,
    first_present,
    iter_ascii_rows,
    sha256_file,
    validate_zip,
)


DEFAULT_BASE = ROOT / "work/faers_history_evidence/staging/faers_history_evidence_v1_formal_attempt_002/faers_history_normalized.sqlite"
DEFAULT_MANIFEST = ROOT / "dynamic_model_v1/faers_2016_2025/manifest.json"
DEFAULT_OUTPUT = ROOT / "dynamic_model_v1/faers_2016_2025/faers_2004_2025_target.sqlite"
DEFAULT_REPORT = ROOT / "dynamic_model_v1/reports/faers_2004_2025_target_database_report.json"
PROTOCOL = ROOT / "configs/faers_history_evidence_protocol_v1.json"
COHORT = ROOT / "configs/faers_history_target_cohort_v1.json"
CORE = ROOT / "data/processed/dilirank_dual_process_core_analysis.parquet"


def verify_file_record(path: Path, record: Mapping[str, Any], label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")
    if path.stat().st_size != int(record["bytes"]):
        raise ValueError(f"Byte count changed for {label}")
    if sha256_file(path) != str(record["sha256"]):
        raise ValueError(f"SHA-256 changed for {label}")


def build_target_lexicon(protocol: Mapping[str, Any]) -> TargetLexicon:
    """Rebuild the same 479-parent lexicon while allowing the project work junction."""
    cohort = json.loads(COHORT.read_text(encoding="utf-8"))
    membership_record = cohort["membership_source"]
    structure_record = cohort["safe_structure_source"]
    membership_path = ROOT / str(membership_record["path"])
    structure_path = ROOT / str(structure_record["path"])
    verify_file_record(membership_path, membership_record, "target membership")
    verify_file_record(structure_path, structure_record, "safe target structures")

    membership_columns = ["ltkb_id", "parent_structure_id", "old_label_stratum"]
    membership = pd.read_parquet(membership_path, columns=membership_columns)
    structures = pd.read_parquet(structure_path, columns=TARGET_SAFE_COLUMNS)
    safe_aliases = membership.merge(
        structures,
        on=["ltkb_id", "parent_structure_id"],
        how="left",
        validate="one_to_one",
    )[TARGET_SAFE_COLUMNS]
    if len(safe_aliases) != 484 or safe_aliases.isna().any().any():
        raise ValueError("The target alias table is not the expected complete 484-row set")

    lexicon = TargetLexicon(safe_aliases)
    expected_parents = set(
        pd.read_parquet(CORE, columns=["analysis_active_moiety_id"])
        ["analysis_active_moiety_id"]
        .astype(str)
    )
    observed_parents = set(lexicon.parent_to_ltkb)
    if observed_parents != expected_parents or len(observed_parents) != 479:
        raise ValueError("Target lexicon parent identities differ from the 479-drug core")

    product_path = ROOT / str(protocol["drugs_at_fda_identity_crosswalk"]["input"])
    products = pd.read_csv(
        product_path,
        sep="\t",
        dtype=str,
        keep_default_na=False,
        usecols=["DrugName", "ActiveIngredient"],
    )[["DrugName", "ActiveIngredient"]]
    product_aliases, _ = build_drugsatfda_aliases(products, lexicon)
    lexicon.install_product_aliases(product_aliases)
    return lexicon


def quarter_dates(period: str) -> tuple[str, str]:
    year = int(period[:4])
    quarter = int(period[-1])
    start_month = 3 * (quarter - 1) + 1
    end_month = start_month + 2
    next_month = date(year + (end_month == 12), 1 if end_month == 12 else end_month + 1, 1)
    end = date.fromordinal(next_month.toordinal() - 1)
    return date(year, start_month, 1).isoformat(), end.isoformat()


def copy_database(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".copying")
    if temporary.exists():
        temporary.unlink()
    started = time.time()

    source_uri = f"file:{source.as_posix()}?mode=ro&immutable=1"
    with sqlite3.connect(source_uri, uri=True, timeout=120) as src:
        total_pages = src.execute("PRAGMA page_count").fetchone()[0]
        with sqlite3.connect(temporary, timeout=120) as dst:
            last_print = 0.0

            def progress(status: int, remaining: int, total: int) -> None:
                nonlocal last_print
                now = time.time()
                if now - last_print >= 5 or remaining == 0:
                    done = total - remaining
                    print(f"Base database copy: {done}/{total} pages", flush=True)
                    last_print = now

            src.backup(dst, pages=32_768, progress=progress, sleep=0.05)
    for attempt in range(10):
        try:
            temporary.replace(destination)
            break
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.5)
    print(
        f"Copied {source.stat().st_size / 1e9:.2f} GB base database "
        f"({total_pages} pages) in {time.time() - started:.1f}s",
        flush=True,
    )


def target_report_ids(connection: sqlite3.Connection, quarter: str) -> set[str]:
    return {
        row[0]
        for row in connection.execute(
            "SELECT DISTINCT report_id FROM target_drugs WHERE source_quarter = ?",
            (quarter,),
        )
    }


def process_target_reactions(
    connection: sqlite3.Connection,
    archive: zipfile.ZipFile,
    package: Mapping[str, Any],
    retained_reports: set[str],
) -> Counter[str]:
    member = find_table_member(archive, "reac")
    headers, rows = iter_ascii_rows(archive, member)
    report_field = "primaryid"
    require_headers(headers, [report_field, "pt"], "REAC")
    counts: Counter[str] = Counter()
    insert = """
        INSERT OR IGNORE INTO reactions(source_quarter, report_id, pt)
        VALUES (?, ?, ?)
    """
    batch: list[tuple[str, str, str]] = []
    for row in rows:
        counts["reaction_rows_total"] += 1
        report_id = first_present(row, report_field)
        if report_id not in retained_reports:
            continue
        pt = normalize_pt(row.get("pt"))
        if not pt:
            counts["target_reaction_rows_missing_pt"] += 1
            continue
        batch.append((str(package["quarter"]), report_id, pt))
        counts["target_reaction_rows_valid_before_distinct"] += 1
        if len(batch) >= BATCH_SIZE:
            flush_batch(connection, insert, batch)
    flush_batch(connection, insert, batch)
    counts["reaction_member_bytes_uncompressed"] = archive.getinfo(member).file_size
    counts["target_reports_for_reaction_filter"] = len(retained_reports)
    return counts


def delete_quarter_rows(connection: sqlite3.Connection, quarter: str) -> None:
    for table in (
        "case_versions",
        "demo_identity_observations",
        "reactions",
        "target_drugs",
        "ps_report_presence",
        "ps_drug_observations",
        "drug_name_audit",
    ):
        connection.execute(f"DELETE FROM {table} WHERE source_quarter = ?", (quarter,))


def process_package(
    connection: sqlite3.Connection,
    package: Mapping[str, Any],
    lexicon: Any,
) -> dict[str, Any]:
    quarter = str(package["quarter"])
    existing = connection.execute(
        "SELECT package_sha256, audit_json FROM processed_packages WHERE source_quarter = ?",
        (quarter,),
    ).fetchone()
    if existing:
        if existing[0] != package["sha256"]:
            raise ValueError(f"Package hash conflict for {quarter}")
        return json.loads(existing[1])

    path = Path(str(package["local_path"]))
    if path.stat().st_size != int(package["bytes"]):
        raise ValueError(f"Byte count differs from manifest for {quarter}")
    if sha256_file(path) != package["sha256"]:
        raise ValueError(f"SHA-256 differs from manifest for {quarter}")
    validate_zip(path)

    connection.execute("BEGIN IMMEDIATE")
    try:
        delete_quarter_rows(connection, quarter)
        with zipfile.ZipFile(path) as archive:
            counts: Counter[str] = Counter()
            counts.update(process_demographics(connection, archive, package, "2025-12-31"))
            counts.update(process_drugs(connection, archive, package, lexicon))
            retained_reports = target_report_ids(connection, quarter)
            counts.update(
                process_target_reactions(
                    connection, archive, package, retained_reports
                )
            )
        audit = {
            "quarter": quarter,
            "schema_family": "faers",
            "period_start": package["period_start"],
            "period_end": package["period_end"],
            "package_bytes": int(package["bytes"]),
            "package_sha256": package["sha256"],
            "reaction_storage_scope": "reports_with_mapped_target_drug",
            **{key: int(value) for key, value in sorted(counts.items())},
        }
        connection.execute(
            """
            INSERT INTO processed_packages(
                source_quarter, package_sha256, package_bytes, audit_json
            ) VALUES (?, ?, ?, ?)
            """,
            (
                quarter,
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


def manifest_packages(path: Path) -> list[dict[str, Any]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    records = manifest.get("packages", [])
    if manifest.get("completed_quarters") != 40 or len(records) != 40:
        raise ValueError("The 2016-2025 download manifest is not complete")
    packages = []
    for offset, item in enumerate(sorted(records, key=lambda value: value["period"]), start=48):
        start, end = quarter_dates(item["period"])
        packages.append(
            {
                "quarter": item["period"],
                "ordinal": offset,
                "schema_family": "faers",
                "period_start": start,
                "period_end": end,
                "period_exception": False,
                "coverage_status": "complete_quarter",
                "local_path": item["path"],
                "bytes": item["size_bytes"],
                "sha256": item["sha256"],
            }
        )
    expected = [f"{year}Q{quarter}" for year in range(2016, 2026) for quarter in range(1, 5)]
    if [item["quarter"] for item in packages] != expected:
        raise ValueError("Post-2015 quarter sequence is incomplete")
    return packages


def write_report(
    path: Path,
    output_database: Path,
    audits: list[dict[str, Any]],
    latest_metrics: Mapping[str, int],
) -> None:
    payload = {
        "build_id": "faers_2004_2025_target_database_v1",
        "source_period": ["2004Q1", "2025Q4"],
        "post_2015_quarters": len(audits),
        "database": str(output_database.resolve()),
        "database_bytes": output_database.stat().st_size,
        "post_2015_demo_rows": sum(item.get("demo_rows_total", 0) for item in audits),
        "post_2015_ps_drug_rows": sum(item.get("drug_rows_ps", 0) for item in audits),
        "post_2015_target_reports": sum(
            item.get("target_reports_for_reaction_filter", 0) for item in audits
        ),
        "post_2015_target_reaction_rows": sum(
            item.get("target_reaction_rows_valid_before_distinct", 0) for item in audits
        ),
        "latest_case_metrics": dict(latest_metrics),
        "quarter_audits": audits,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    packages = manifest_packages(args.manifest)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    lexicon = build_target_lexicon(protocol)
    copy_database(args.base, args.output)

    connection = sqlite3.connect(args.output, timeout=120)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute("PRAGMA cache_size=-524288")
    audits = []
    try:
        for index, package in enumerate(packages, start=1):
            started = time.time()
            audit = process_package(connection, package, lexicon)
            audits.append(audit)
            print(
                f"Processed {package['quarter']} ({index}/40) in {time.time() - started:.1f}s; "
                f"target reports={audit.get('target_reports_for_reaction_filter', 0):,}",
                flush=True,
            )
        print("Selecting the latest visible version of each case across 2004-2025...", flush=True)
        latest_metrics = materialize_latest_cases(connection)
    finally:
        connection.close()

    write_report(args.report, args.output, audits, latest_metrics)
    print(f"Extended database ready: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
