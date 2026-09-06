#!/usr/bin/env python
"""Extract age/sex/country/reporter/outcome context for both strict snapshots.

Official FAERS ASCII packages are streamed once.  Only report versions already
selected in the source or target strict snapshot are retained in memory, and
only drug-level quarterly aggregates are written.  No individual report data
are exported from the cache.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any, Iterable
import zipfile

import numpy as np
import pandas as pd


WORKSPACE = next(
    p for p in [*Path(__file__).resolve().parents]
    if (p / "02_REPRODUCIBILITY_PROJECT/scripts").is_dir()
)
PROJECT = WORKSPACE / "02_REPRODUCIBILITY_PROJECT"
if str(PROJECT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT / "scripts"))

from faers_history_common import (
    detect_delimiter,
    find_table_member,
    first_present,
    normalize_header,
)
from build_faers_cross_national_v2 import EXPLICIT8, SEVERE10
from analyze_hepatic_term_robustness import semantic_masks


ROOT = PROJECT / "work/cohort_812_264_full_feature_upgrade_v2"
CACHE = ROOT / "cache"
OUTPUT = ROOT / "outputs"
SOURCE_MANIFEST = PROJECT / "data/raw/faers_history/source_manifest_v1.json"
LATER_MANIFEST = PROJECT / "dynamic_model_v1/faers_2016_2025/manifest.json"
SNAPSHOTS = {
    "source": (CACHE / "source_asof_2015q4.sqlite", 47, 812),
    "target": (CACHE / "target_asof_2022q4.sqlite", 75, 264),
}

HCP_CODES = frozenset({"MD", "PH", "HP", "RN"})
CONSUMER_CODES = frozenset({"CN", "CS"})
SERIOUS_CODES = frozenset({"DE", "LT", "HO", "DS", "CA", "RI"})
AGE_FACTORS = {
    "YR": 1.0,
    "YEAR": 1.0,
    "MON": 1.0 / 12.0,
    "MONTH": 1.0 / 12.0,
    "WK": 1.0 / 52.1775,
    "WEEK": 1.0 / 52.1775,
    "DY": 1.0 / 365.25,
    "DAY": 1.0 / 365.25,
    "HR": 1.0 / 8766.0,
    "HOUR": 1.0 / 8766.0,
    "DEC": 10.0,
}

BASE_SUMS = [
    "n_cases", "n_dili", "serious", "death", "hospital", "life_threat",
    "disability", "congenital", "hcp", "consumer", "reporter_known",
    "country_known", "us", "sex_known", "female", "age_known", "age_sum",
    "pediatric", "elderly", "outcome_known", "completeness_sum",
    "dili_serious", "dili_death", "dili_hospital", "dili_life_threat",
    "dili_hcp", "dili_consumer", "dili_reporter_known", "dili_country_known",
    "dili_us", "dili_sex_known", "dili_female", "dili_age_known",
    "dili_age_sum", "dili_pediatric", "dili_elderly",
    "dili_outcome_known", "dili_completeness_sum",
]


def atomic_json(value: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(path.stem + ".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def quarter_name(index: int) -> str:
    return f"{2004 + int(index)//4:04d}Q{int(index)%4 + 1}"


def package_paths() -> dict[str, tuple[Path, str]]:
    source = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    later = json.loads(LATER_MANIFEST.read_text(encoding="utf-8"))
    values: dict[str, tuple[Path, str]] = {}
    for row in source["packages"]:
        path = Path(str(row["local_path"]))
        if not path.is_absolute():
            path = PROJECT / path
        values[str(row["quarter"]).upper()] = (path, str(row["schema_family"]).lower())
    for row in later["packages"]:
        quarter = str(row["period"]).upper()
        if quarter > "2022Q4":
            continue
        path = Path(str(row["path"]))
        if not path.is_absolute():
            path = PROJECT / path
        values[quarter] = (path, "faers")
    expected = [quarter_name(index) for index in range(76)]
    missing = [value for value in expected if value not in values or not values[value][0].is_file()]
    if missing:
        raise FileNotFoundError(f"Missing official package(s): {missing}")
    return values


def clean_code(value: Any) -> str:
    return str(value or "").strip().upper()


def iter_context_rows(
    archive: zipfile.ZipFile,
    member: str,
    audit: dict[str, int],
    table: str,
) -> Iterable[dict[str, str]]:
    """Tolerate only irreconcilable surplus-field rows in context tables.

    Missing fields are padded like the formal parser and surplus trailing empty
    fields are removed.  A row with a remaining surplus field is excluded and
    counted; it is never shifted or guessed.
    """
    raw = archive.open(member, "r")
    first = raw.readline()
    delimiter = detect_delimiter(first)
    header_text = first.decode("latin-1", errors="strict").rstrip("\r\n")
    headers = [normalize_header(value) for value in next(csv.reader([header_text], delimiter=delimiter))]
    text = io.TextIOWrapper(raw, encoding="latin-1", errors="strict", newline="")
    reader = csv.reader(text, delimiter=delimiter)
    try:
        for values in reader:
            while len(values) > len(headers) and values[-1] == "":
                values.pop()
            if len(values) < len(headers):
                values.extend([""] * (len(headers) - len(values)))
            if len(values) > len(headers):
                audit[f"{table}_malformed_rows_excluded"] = audit.get(
                    f"{table}_malformed_rows_excluded", 0
                ) + 1
                continue
            yield {headers[index]: value.strip() for index, value in enumerate(values)}
    finally:
        text.close()


def age_years(row: dict[str, str]) -> float | None:
    raw = first_present(row, "age")
    unit = clean_code(first_present(row, "age_cod"))
    try:
        age = float(raw)
    except (TypeError, ValueError):
        return None
    factor = AGE_FACTORS.get(unit)
    if factor is None:
        return None
    value = age * factor
    if not np.isfinite(value) or value < 0 or value > 125:
        return None
    return float(value)


def selected_mapping(connection: sqlite3.Connection, quarter: str) -> pd.DataFrame:
    return pd.read_sql_query(
        """
        SELECT d.source_quarter, d.report_id, d.case_id,
               d.analysis_active_moiety_id, d.first_source_ordinal,
               s.source_ordinal AS version_source_ordinal,
               p.is_dili
        FROM drug_cases d
        JOIN snapshot_cases s ON s.case_id=d.case_id
        JOIN case_phenotype p ON p.case_id=d.case_id
        WHERE d.source_quarter=?
        """,
        connection,
        params=(quarter,),
    )


def selected_pairs(frames: Iterable[pd.DataFrame]) -> tuple[set[tuple[str, str]], dict[str, set[str]]]:
    pairs: set[tuple[str, str]] = set()
    by_report: dict[str, set[str]] = defaultdict(set)
    for frame in frames:
        for report_id, case_id in frame[["report_id", "case_id"]].astype(str).itertuples(index=False):
            pairs.add((report_id, case_id))
            by_report[report_id].add(case_id)
    return pairs, by_report


def row_keys(
    row: dict[str, str], schema: str, selected: set[tuple[str, str]], by_report: dict[str, set[str]]
) -> list[tuple[str, str]]:
    report_field = "isr" if schema == "aers" else "primaryid"
    case_field = "case" if schema == "aers" else "caseid"
    report_id = first_present(row, report_field)
    if report_id not in by_report:
        return []
    case_id = first_present(row, case_field)
    if case_id:
        return [(report_id, case_id)] if (report_id, case_id) in selected else []
    return [(report_id, value) for value in by_report[report_id]]


def scan_context(
    path: Path,
    schema: str,
    pairs: set[tuple[str, str]],
    by_report: dict[str, set[str]],
) -> tuple[pd.DataFrame, dict[str, int]]:
    demo: dict[tuple[str, str], dict[str, Any]] = {}
    outcomes: dict[tuple[str, str], set[str]] = defaultdict(set)
    reporters: dict[tuple[str, str], set[str]] = defaultdict(set)
    audit = {"selected_pairs": len(pairs), "demo_matches": 0, "outcome_rows": 0, "reporter_rows": 0}
    with zipfile.ZipFile(path) as archive:
        member = find_table_member(archive, "demo")
        for row in iter_context_rows(archive, member, audit, "demo"):
            keys = row_keys(row, schema, pairs, by_report)
            if not keys:
                continue
            age = age_years(row)
            sex = clean_code(first_present(row, "sex", "gndr_cod"))
            occr = clean_code(first_present(row, "occr_country"))
            reporter_country = clean_code(first_present(row, "reporter_country"))
            country = occr or reporter_country
            occp = clean_code(first_present(row, "occp_cod"))
            for key in keys:
                demo[key] = {
                    "age": age,
                    "sex": sex,
                    "country": country,
                    "occp": occp,
                }
                audit["demo_matches"] += 1

        member = find_table_member(archive, "outc")
        for row in iter_context_rows(archive, member, audit, "outc"):
            code = clean_code(first_present(row, "outc_cod", "outc_code"))
            if not code:
                continue
            for key in row_keys(row, schema, pairs, by_report):
                outcomes[key].add(code)
                audit["outcome_rows"] += 1

        member = find_table_member(archive, "rpsr")
        for row in iter_context_rows(archive, member, audit, "rpsr"):
            code = clean_code(first_present(row, "rpsr_cod", "rpsr_code"))
            if not code:
                continue
            for key in row_keys(row, schema, pairs, by_report):
                reporters[key].add(code)
                audit["reporter_rows"] += 1

    records: list[dict[str, Any]] = []
    for report_id, case_id in sorted(pairs):
        values = demo.get((report_id, case_id), {})
        age = values.get("age")
        sex = str(values.get("sex", ""))
        country = str(values.get("country", ""))
        codes = set(reporters.get((report_id, case_id), set()))
        occp = str(values.get("occp", ""))
        if occp:
            codes.add(occp)
        outcome = set(outcomes.get((report_id, case_id), set()))
        age_known = age is not None
        sex_known = sex in {"F", "M"}
        country_known = bool(country)
        reporter_known = bool(codes)
        outcome_known = bool(outcome)
        records.append(
            {
                "report_id": report_id,
                "case_id": case_id,
                "serious": int(bool(outcome & SERIOUS_CODES)),
                "death": int("DE" in outcome),
                "hospital": int("HO" in outcome),
                "life_threat": int("LT" in outcome),
                "disability": int("DS" in outcome),
                "congenital": int("CA" in outcome),
                "hcp": int(bool(codes & HCP_CODES)),
                "consumer": int(bool(codes & CONSUMER_CODES)),
                "reporter_known": int(reporter_known),
                "country_known": int(country_known),
                "us": int(country == "US"),
                "sex_known": int(sex_known),
                "female": int(sex == "F"),
                "age_known": int(age_known),
                "age_sum": float(age or 0.0),
                "pediatric": int(age is not None and age < 18),
                "elderly": int(age is not None and age >= 65),
                "outcome_known": int(outcome_known),
                "completeness_sum": int(age_known) + int(sex_known) + int(country_known)
                + int(reporter_known) + int(outcome_known),
            }
        )
    return pd.DataFrame(records), audit


def aggregate_axis(merged: pd.DataFrame, axis: str) -> pd.DataFrame:
    values = merged.copy()
    values["n_cases"] = 1
    values["n_dili"] = values["is_dili"].astype(int)
    for column in [
        "serious", "death", "hospital", "life_threat", "hcp", "consumer",
        "reporter_known", "country_known", "us", "sex_known", "female",
        "age_known", "age_sum", "pediatric", "elderly", "outcome_known",
        "completeness_sum",
    ]:
        values[f"dili_{column}"] = values[column] * values["is_dili"]
    grouped = values.groupby(["analysis_active_moiety_id", axis], as_index=False)[BASE_SUMS].sum()
    grouped = grouped.rename(columns={axis: "quarter_index"})
    return grouped


def phenotype_subsets(connection: sqlite3.Connection) -> pd.DataFrame:
    all_terms = [str(row[0]) for row in connection.execute("SELECT pt FROM frozen_term ORDER BY pt")]
    mask_values = semantic_masks(sorted(all_terms))
    sorted_terms = sorted(all_terms)

    def decode(mask: int) -> list[str]:
        return [term for index, term in enumerate(sorted_terms) if int(mask) & (1 << index)]

    subsets = {
        "explicit": sorted({str(value).casefold() for value in EXPLICIT8}),
        "severe": sorted({str(value).casefold() for value in SEVERE10}),
        "acute_focused": decode(int(mask_values["exclude_chronic_neoplastic_background"])),
    }
    identities = [str(row[0]) for row in connection.execute(
        "SELECT analysis_active_moiety_id FROM cohort_identity ORDER BY analysis_active_moiety_id"
    )]
    base = pd.DataFrame({"analysis_active_moiety_id": identities})
    totals = pd.read_sql_query(
        """
        SELECT d.analysis_active_moiety_id,
               COUNT(DISTINCT CASE WHEN p.is_dili=1 THEN d.case_id END) AS total_dili_cases
        FROM drug_cases d JOIN case_phenotype p ON p.case_id=d.case_id
        GROUP BY d.analysis_active_moiety_id
        """, connection,
    )
    base = base.merge(totals, how="left", on="analysis_active_moiety_id")
    for name, terms in subsets.items():
        placeholders = ",".join("?" for _ in terms)
        query = f"""
            SELECT d.analysis_active_moiety_id, COUNT(DISTINCT d.case_id) AS {name}_dili_cases
            FROM drug_cases d JOIN case_pt p ON p.case_id=d.case_id
            WHERE p.pt IN ({placeholders})
            GROUP BY d.analysis_active_moiety_id
        """
        frame = pd.read_sql_query(query, connection, params=terms)
        base = base.merge(frame, how="left", on="analysis_active_moiety_id")
    base = base.fillna(0)
    for name in subsets:
        base[f"{name}_dili_fraction"] = (
            base[f"{name}_dili_cases"] / base["total_dili_cases"].clip(lower=1)
        )
    return base


def finalize_context_features(panel: pd.DataFrame, expected: int) -> pd.DataFrame:
    total = panel.loc[panel["time_axis"].eq("first_case_visibility")].groupby(
        "analysis_active_moiety_id", as_index=False
    )[BASE_SUMS].sum()
    if len(total) != expected:
        # Identities with no rows are impossible because all frozen members had
        # at least 20 reports, but fail explicitly rather than silently fill.
        raise RuntimeError(f"Context aggregation has {len(total)} identities, expected {expected}")
    eps = 1e-12
    features = total[["analysis_active_moiety_id", "n_cases", "n_dili"]].copy()
    for column in [
        "serious", "death", "hospital", "life_threat", "hcp", "consumer",
        "reporter_known", "country_known", "us", "sex_known", "age_known",
        "pediatric", "elderly", "outcome_known",
    ]:
        features[f"{column}_fraction_all"] = total[column] / (total["n_cases"] + eps)
        features[f"{column}_fraction_dili"] = total[f"dili_{column}"] / (total["n_dili"] + eps)
    features["female_fraction_known_all"] = total["female"] / (total["sex_known"] + eps)
    features["female_fraction_known_dili"] = total["dili_female"] / (total["dili_sex_known"] + eps)
    features["mean_age_known_all"] = total["age_sum"] / (total["age_known"] + eps)
    features["mean_age_known_dili"] = total["dili_age_sum"] / (total["dili_age_known"] + eps)
    features["mean_completeness_all"] = total["completeness_sum"] / (5.0 * total["n_cases"] + eps)
    features["mean_completeness_dili"] = total["dili_completeness_sum"] / (5.0 * total["n_dili"] + eps)
    return features


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    output_paths = [OUTPUT / f"{name}_report_context_quarter_panel.parquet" for name in SNAPSHOTS]
    if any(path.exists() for path in output_paths) and not args.force:
        raise FileExistsError("Context outputs exist; use --force to rebuild")

    packages = package_paths()
    connections = {
        name: sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True, timeout=300)
        for name, (path, _, _) in SNAPSHOTS.items()
    }
    panels: dict[str, list[pd.DataFrame]] = {name: [] for name in SNAPSHOTS}
    audits: list[dict[str, Any]] = []
    try:
        for quarter_index in range(76):
            quarter = quarter_name(quarter_index)
            mappings = {
                name: selected_mapping(connection, quarter)
                for name, connection in connections.items()
                if quarter_index <= SNAPSHOTS[name][1]
            }
            active = {name: frame for name, frame in mappings.items() if len(frame)}
            if not active:
                continue
            pairs, by_report = selected_pairs(active.values())
            context, audit = scan_context(*packages[quarter], pairs, by_report)
            audit.update({"quarter": quarter, "selected_drug_case_rows": int(sum(len(v) for v in active.values()))})
            audits.append(audit)
            for name, mapping in active.items():
                merged = mapping.merge(context, on=["report_id", "case_id"], how="left", validate="many_to_one")
                context_columns = [column for column in context.columns if column not in {"report_id", "case_id"}]
                merged[context_columns] = merged[context_columns].fillna(0)
                first = aggregate_axis(merged, "first_source_ordinal")
                first["time_axis"] = "first_case_visibility"
                version = aggregate_axis(merged, "version_source_ordinal")
                version["time_axis"] = "selected_version_arrival"
                panels[name].extend([first, version])
            print(
                f"{quarter}: selected_pairs={len(pairs):,} demo={audit['demo_matches']:,} "
                f"outcome={audit['outcome_rows']:,} reporter={audit['reporter_rows']:,}",
                flush=True,
            )

        summary: dict[str, Any] = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "quarter_audits": audits,
            "cohorts": {},
        }
        for name, (_, cutoff, expected) in SNAPSHOTS.items():
            panel = pd.concat(panels[name], ignore_index=True)
            panel = panel.groupby(
                ["analysis_active_moiety_id", "time_axis", "quarter_index"], as_index=False
            )[BASE_SUMS].sum()
            panel["quarter"] = panel["quarter_index"].map(quarter_name)
            panel = panel.sort_values(["analysis_active_moiety_id", "time_axis", "quarter_index"])
            features = finalize_context_features(panel, expected)
            phenotype = phenotype_subsets(connections[name])
            features = features.merge(phenotype, on="analysis_active_moiety_id", validate="one_to_one")
            atomic_parquet(panel, OUTPUT / f"{name}_report_context_quarter_panel.parquet")
            atomic_parquet(features, OUTPUT / f"{name}_report_context_features.parquet")
            summary["cohorts"][name] = {
                "fixed_members": expected,
                "panel_rows": int(len(panel)),
                "feature_rows": int(len(features)),
                "mapped_cases": int(features["n_cases"].sum()),
                "mapped_dili_cases": int(features["n_dili"].sum()),
                "mean_demographic_completeness": float(features["mean_completeness_all"].mean()),
                "cutoff": quarter_name(cutoff),
            }
        atomic_json(summary, OUTPUT / "report_context_extraction_summary.json")
        print(json.dumps(summary["cohorts"], ensure_ascii=False, indent=2), flush=True)
    finally:
        for connection in connections.values():
            connection.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
