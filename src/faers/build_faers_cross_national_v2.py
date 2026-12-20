#!/usr/bin/env python3
"""Rebuild the 2016--2022 FAERS case layer for cross-national DILI v2.

The important invariant in this builder is that a case belongs to a study
period by its first FDA receipt date, while every field used for that case is
read from the one case version that was visible at the requested cutoff.  It
never uses the all-history ``latest_cases`` table and it deliberately has no
2023--2025 execution mode.

The module exposes small pure helpers for unit tests and a streaming ZIP /
SQLite implementation for the full official quarterly packages.  A failed
hard QA gate emits only QA and conflict/exclusion tables; model-facing parent
quarter counts are not committed.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tempfile
from typing import Any, Iterable, Iterator, Mapping, Sequence
import unicodedata
import zipfile

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.faers.faers_drug_identity import normalize_name, strip_salt_suffix
from src.faers.faers_history_common import (
    find_table_member,
    first_present,
    iter_ascii_rows,
    normalize_fda_date,
    sha256_file,
)


SCHEMA_VERSION = "faers_cross_national_v2_1.0.0"
IDENTITY_MAPPING_VERSION = "drug_parent_identity_bridge_v1"
TERMSET_VERSION = "hepatic_termset_dictionary_v1"
SNAPSHOT_CONTRACT_VERSION = "analysis_snapshot_contract_v1"
FIRST_RECEIVED_ANCHOR = "earliest_source_package_visible_demo"
DEFAULT_CONFIG = ROOT / "configs/cross_national_dili_measurement_validity.json"
DEFAULT_MANIFEST = ROOT / "configs/faers_2016_2025_manifest.json"
DEFAULT_IDENTITY = (
    ROOT
    / "data/processed/cross_national_dili_transport_v1"
    / "faers_us_transport_target_identity.csv"
)
DEFAULT_BROAD47_SOURCE = (
    ROOT
    / "dynamic_model_v1/data/faers_hepatic_term_counts_by_era_2004_2025.parquet"
)
DEFAULT_OUTPUT_DIR = ROOT / "data/processed/cross_national_dili_transport_v2/faers"


def _import_pyarrow() -> tuple[Any, Any]:
    """Import Arrow only for Parquet I/O, keeping synthetic core tests lean."""
    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore
    except ImportError as error:  # pragma: no cover - depends on production runtime
        raise RuntimeError(
            "Parquet input/output requires pyarrow in the production runtime; "
            "the case reconstruction and synthetic tests themselves do not."
        ) from error
    return pa, pq


EXPLICIT8 = frozenset(
    {
        "cholestatic liver injury",
        "drug-induced liver injury",
        "hepatic necrosis",
        "hepatitis toxic",
        "hepatocellular injury",
        "hepatotoxicity",
        "liver injury",
        "mixed liver injury",
    }
)
SEVERE10 = frozenset(
    {
        "acute hepatic failure",
        "coma hepatic",
        "hepatic encephalopathy",
        "hepatic failure",
        "hepatic necrosis",
        "hepatitis fulminant",
        "hepatorenal failure",
        "hepatorenal syndrome",
        "liver transplant",
        "subacute hepatic failure",
    }
)

COUNTRY_DEFINITIONS = (
    "main_occr_else_reporter",
    "occr_only",
    "reporter_only",
)
ROLE_DEFINITIONS = (
    "any",
    "suspect_ps_ss",
    "ps_only",
    "ss_only",
    "concomitant",
)
VALID_OUTCOMES = frozenset({"DE", "LT", "HO", "DS", "CA", "RI", "OT"})

NUTRITION_TOKENS = frozenset(
    {
        "vitamin",
        "multivitamin",
        "folic acid",
        "ascorbic acid",
        "thiamine",
        "riboflavin",
        "pyridoxine",
        "cyanocobalamin",
        "mineral",
        "supplement",
    }
)
ENDOGENOUS_TOKENS = frozenset(
    {"glucose", "dextrose", "sodium chloride", "water", "oxygen", "caffeine"}
)
RESCUE_TOKENS = frozenset(
    {
        "naloxone",
        "flumazenil",
        "epinephrine",
        "adrenaline",
        "n acetylcysteine",
        "acetylcysteine",
        "atropine",
    }
)


@dataclass(frozen=True)
class SnapshotSpec:
    snapshot_id: str
    cutoff_quarter: str
    cutoff_date: str
    first_received_start: str
    first_received_end: str


SNAPSHOTS = (
    SnapshotSpec(
        "D0_asof_2019Q4",
        "2019Q4",
        "2019-12-31",
        "2016-01-01",
        "2019-12-31",
    ),
    SnapshotSpec(
        "D1_asof_2022Q4",
        "2022Q4",
        "2022-12-31",
        "2020-01-01",
        "2022-12-31",
    ),
)


@dataclass(frozen=True)
class Package:
    quarter: str
    path: Path
    sha256: str | None = None


@dataclass(frozen=True)
class MappingCandidate:
    parent_drug_id: str
    normalized_component: str
    mapping_method: str
    mapping_status: str
    candidate_parent_ids: str
    candidate_parent_count: int
    component_count: int
    unmapped_component_count: int
    identity_primary_eligible: bool
    single_parent_unambiguous: bool
    combination_product_component: bool
    salt_form: bool


def quarter_ordinal(value: str) -> int:
    match = re.fullmatch(r"(\d{4})Q([1-4])", str(value).strip(), re.I)
    if not match:
        raise ValueError(f"invalid quarter: {value!r}")
    return int(match.group(1)) * 4 + int(match.group(2)) - 1


def quarter_start(value: str) -> str:
    year = int(value[:4])
    number = int(value[-1])
    month = {1: 1, 2: 4, 3: 7, 4: 10}[number]
    return date(year, month, 1).isoformat()


def quarter_end(value: str) -> str:
    year = int(value[:4])
    number = int(value[-1])
    month, day = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}[number]
    return date(year, month, day).isoformat()


def date_quarter(value: str) -> str:
    parsed = datetime.strptime(value, "%Y-%m-%d").date()
    return f"{parsed.year:04d}Q{((parsed.month - 1) // 3) + 1}"


def normalize_term(value: Any) -> str:
    """Apply only the protocol-permitted PT normalization."""
    text = unicodedata.normalize("NFKC", str(value or "")).casefold().strip()
    return " ".join(text.split())


def clean_country(value: Any) -> str:
    return str(value or "").strip().upper()


def country_memberships(occr_country: Any, reporter_country: Any) -> dict[str, Any]:
    """Return all prespecified US definitions after the non-overridable CA gate."""
    occr = clean_country(occr_country)
    reporter = clean_country(reporter_country)
    explicit_ca = occr == "CA" or reporter == "CA"
    if explicit_ca:
        return {
            "main_occr_else_reporter": False,
            "occr_only": False,
            "reporter_only": False,
            "explicit_ca_excluded": True,
            "main_inclusion_reason": "explicit_ca_hard_exclusion",
            "occr_country_missing": not bool(occr),
            "reporter_country_missing": not bool(reporter),
        }
    main = occr == "US" if occr else reporter == "US"
    if occr == "US":
        reason = "occurrence_country_us"
    elif not occr and reporter == "US":
        reason = "occurrence_missing_reporter_country_us_fallback"
    elif occr:
        reason = "occurrence_country_non_us_no_fallback"
    else:
        reason = "country_not_us_or_missing"
    return {
        "main_occr_else_reporter": main,
        "occr_only": occr == "US",
        "reporter_only": reporter == "US",
        "explicit_ca_excluded": False,
        "main_inclusion_reason": reason,
        "occr_country_missing": not bool(occr),
        "reporter_country_missing": not bool(reporter),
    }


def validate_termsets(
    broad47: Iterable[str],
    explicit8: Iterable[str] = EXPLICIT8,
    severe10: Iterable[str] = SEVERE10,
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    explicit = frozenset(normalize_term(value) for value in explicit8 if normalize_term(value))
    severe = frozenset(normalize_term(value) for value in severe10 if normalize_term(value))
    broad = frozenset(normalize_term(value) for value in broad47 if normalize_term(value))
    errors: list[str] = []
    if len(explicit) != 8:
        errors.append(f"explicit term count={len(explicit)}, expected 8")
    if len(severe) != 10:
        errors.append(f"severe term count={len(severe)}, expected 10")
    if len(broad) != 47:
        errors.append(f"broad term count={len(broad)}, expected 47")
    if not explicit <= broad:
        errors.append(f"explicit terms outside broad={sorted(explicit - broad)}")
    if not severe <= broad:
        errors.append(f"severe terms outside broad={sorted(severe - broad)}")
    if explicit & severe != {"hepatic necrosis"}:
        errors.append(f"explicit/severe intersection={sorted(explicit & severe)}")
    if errors:
        raise ValueError("; ".join(errors))
    return explicit, severe, broad


def load_broad47(path: Path) -> frozenset[str]:
    """Project the frozen PT column only; no drug/count/result column is read."""
    _, pq = _import_pyarrow()
    table = pq.read_table(path, columns=["hepatic_term"], use_threads=False)
    return frozenset(normalize_term(value) for value in table["hepatic_term"].to_pylist())


def split_ingredients(value: Any) -> list[str]:
    text = str(value or "").strip()
    if not text:
        return []
    # PROD_AI uses semicolons.  Plus and slash are split only when surrounded
    # by whitespace, avoiding damage to chemical names containing a slash.
    return [part.strip() for part in re.split(r"\s*;\s*|\s+[+/]\s+", text) if part.strip()]


def has_any_token(normalized: str, tokens: Iterable[str]) -> bool:
    padded = f" {normalized} "
    return any(f" {token} " in padded or normalized == token for token in tokens)


class IdentityResolver:
    """Conservative alias-to-parent mapper with component provenance."""

    def __init__(self, aliases: Mapping[str, Iterable[str]], *, version: str = IDENTITY_MAPPING_VERSION):
        self.version = version
        installed: dict[str, tuple[str, ...]] = {}
        for alias, values in aliases.items():
            key = normalize_name(alias)
            parents = tuple(sorted({str(value).strip() for value in values if str(value).strip()}))
            if key and parents:
                installed[key] = parents
        self.aliases = installed

    @classmethod
    def from_path(cls, path: Path) -> "IdentityResolver":
        if path.suffix.casefold() == ".parquet":
            _, pq = _import_pyarrow()
            frame = pq.read_table(path).to_pandas()
        else:
            frame = pd.read_csv(path, dtype=str)
        columns = set(frame.columns)
        aliases: dict[str, set[str]] = defaultdict(set)
        if {"target_name", "target_id"} <= columns:
            for row in frame[["target_name", "target_id"]].fillna("").itertuples(index=False):
                aliases[str(row.target_name)].add(str(row.target_id))
        elif {"compound_name", "target_parent_id"} <= columns:
            for row in frame[["compound_name", "target_parent_id"]].fillna("").itertuples(index=False):
                aliases[str(row.compound_name)].add(str(row.target_parent_id))
        elif {"alias", "parent_drug_id"} <= columns:
            for row in frame[["alias", "parent_drug_id"]].fillna("").itertuples(index=False):
                aliases[str(row.alias)].add(str(row.parent_drug_id))
        elif {"normalized_product_alias", "analysis_active_moiety_ids"} <= columns:
            for row in frame[["normalized_product_alias", "analysis_active_moiety_ids"]].fillna("").itertuples(index=False):
                aliases[str(row.normalized_product_alias)].update(
                    value for value in str(row.analysis_active_moiety_ids).split("|") if value
                )
        else:
            raise ValueError(f"unsupported identity bridge columns: {sorted(columns)}")
        return cls(aliases)

    def _lookup(self, value: Any) -> tuple[tuple[str, ...], str, str, bool]:
        normalized = normalize_name(value)
        if not normalized:
            return (), "", "empty", False
        exact = self.aliases.get(normalized, ())
        if exact:
            return exact, normalized, "exact_alias", False
        stripped = strip_salt_suffix(normalized)
        if stripped and stripped != normalized:
            parents = self.aliases.get(stripped, ())
            if parents:
                return parents, stripped, "salt_to_parent_alias", True
        return (), normalized, "unmatched", False

    def map_row(self, drugname: Any, prod_ai: Any) -> list[MappingCandidate]:
        components = split_ingredients(prod_ai)
        source = "prod_ai_component"
        if not components:
            components = [str(drugname or "").strip()] if str(drugname or "").strip() else []
            source = "drugname"
        if not components:
            return [
                MappingCandidate("", "", "empty", "unmatched", "", 0, 0, 0, False, False, False, False)
            ]

        looked_up: list[tuple[str, tuple[str, ...], str, str, bool]] = []
        all_parents: set[str] = set()
        unmapped = 0
        for component in components:
            parents, normalized, method, salt = self._lookup(component)
            if not parents:
                unmapped += 1
            all_parents.update(parents)
            looked_up.append((normalized, parents, method, source, salt))

        # A product alias can rescue an entirely unmapped PROD_AI only.  It
        # never overwrites a partly mapped combination.
        if not all_parents and prod_ai and drugname:
            parents, normalized, method, salt = self._lookup(drugname)
            if parents:
                all_parents.update(parents)
                looked_up = [(normalized, parents, method, "drugname_fallback", salt)]
                components = [str(drugname)]
                unmapped = 0

        candidate_ids = "|".join(sorted(all_parents))
        component_count = len(components)
        combination = component_count > 1 or len(all_parents) > 1
        output: list[MappingCandidate] = []
        for normalized, parents, method, mapping_source, salt in looked_up:
            status = "unmatched" if not parents else "unique" if len(parents) == 1 else "ambiguous"
            component_eligible = len(parents) == 1 and unmapped == 0
            for parent in parents or ("",):
                output.append(
                    MappingCandidate(
                        parent,
                        normalized,
                        f"{mapping_source}:{method}",
                        status,
                        candidate_ids,
                        len(all_parents),
                        component_count,
                        unmapped,
                        component_eligible,
                        component_eligible and len(all_parents) == 1 and component_count == 1,
                        component_eligible and combination,
                        salt,
                    )
                )
        return output


def package_from_manifest_row(row: Mapping[str, Any]) -> Package:
    quarter = str(row.get("period") or row.get("quarter") or "").upper()
    path = Path(str(row.get("path") or row.get("local_path") or ""))
    if not path.is_absolute():
        path = ROOT / path
    digest = str(row.get("sha256") or "").strip() or None
    quarter_ordinal(quarter)
    return Package(quarter, path, digest)


def load_packages(path: Path, *, require_complete: bool = True) -> list[Package]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    packages = [
        package_from_manifest_row(row)
        for row in manifest.get("packages", [])
        if quarter_ordinal(str(row.get("period") or row.get("quarter")))
        <= quarter_ordinal("2022Q4")
    ]
    packages = [package for package in packages if quarter_ordinal(package.quarter) >= quarter_ordinal("2016Q1")]
    packages.sort(key=lambda package: quarter_ordinal(package.quarter))
    if len({package.quarter for package in packages}) != len(packages):
        raise ValueError("manifest contains duplicate FAERS quarters")
    if require_complete:
        expected = [f"{year}Q{number}" for year in range(2016, 2023) for number in range(1, 5)]
        if [package.quarter for package in packages] != expected:
            raise ValueError("manifest does not contain the complete 2016Q1--2022Q4 sequence")
    return packages


def _canonical_row_hash(row: Mapping[str, Any]) -> str:
    payload = json.dumps(
        {str(key): str(value or "").strip() for key, value in sorted(row.items())},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _require_columns(headers: Sequence[str], required: Iterable[str], table: str) -> None:
    missing = sorted(set(required) - set(headers))
    if missing:
        raise ValueError(f"{table} missing required columns: {missing}")


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def initialize_stage(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE demo_observation (
            source_quarter TEXT NOT NULL,
            source_quarter_ord INTEGER NOT NULL,
            source_row INTEGER NOT NULL,
            primaryid TEXT NOT NULL,
            primaryid_num INTEGER,
            caseid TEXT NOT NULL,
            caseversion INTEGER,
            init_fda_dt TEXT,
            fda_dt TEXT,
            rept_cod TEXT,
            mfr_sndr TEXT,
            occp_cod TEXT,
            reporter_country TEXT,
            occr_country TEXT,
            auth_num TEXT,
            mfr_num TEXT,
            row_hash TEXT NOT NULL,
            row_json TEXT NOT NULL,
            PRIMARY KEY(source_quarter, source_row)
        );
        CREATE INDEX demo_case_cutoff ON demo_observation(caseid, source_quarter_ord);
        CREATE INDEX demo_key ON demo_observation(source_quarter, primaryid, caseid);

        CREATE TABLE version_index (
            schema_version TEXT NOT NULL,
            snapshot_id TEXT NOT NULL,
            source_extract_date TEXT NOT NULL,
            first_received_quarter TEXT NOT NULL,
            identity_mapping_version TEXT NOT NULL,
            termset_version TEXT NOT NULL,
            information_cutoff TEXT NOT NULL,
            caseid TEXT NOT NULL,
            primaryid TEXT NOT NULL,
            caseversion INTEGER,
            selected_source_quarter TEXT NOT NULL,
            selected_fda_dt TEXT,
            first_received_date TEXT NOT NULL,
            first_received_source TEXT NOT NULL,
            init_date_conflict INTEGER NOT NULL,
            in_new_case_period INTEGER NOT NULL,
            selected_demo_row_hash TEXT NOT NULL,
            selected_demo_json TEXT NOT NULL,
            PRIMARY KEY(snapshot_id, caseid)
        );
        CREATE INDEX version_selected_key ON version_index(selected_source_quarter, primaryid, caseid);

        CREATE TABLE case_master (
            schema_version TEXT NOT NULL,
            snapshot_id TEXT NOT NULL,
            source_extract_date TEXT NOT NULL,
            first_received_quarter TEXT NOT NULL,
            identity_mapping_version TEXT NOT NULL,
            termset_version TEXT NOT NULL,
            information_cutoff TEXT NOT NULL,
            caseid TEXT NOT NULL,
            primaryid TEXT NOT NULL,
            caseversion INTEGER,
            selected_source_quarter TEXT NOT NULL,
            first_received_date TEXT NOT NULL,
            first_received_source TEXT NOT NULL,
            rept_cod TEXT,
            mfr_sndr TEXT,
            occp_cod TEXT,
            reporter_country TEXT,
            occr_country TEXT,
            occr_country_missing INTEGER NOT NULL,
            reporter_country_missing INTEGER NOT NULL,
            explicit_ca_excluded INTEGER NOT NULL,
            country_main INTEGER NOT NULL,
            country_occr_only INTEGER NOT NULL,
            country_reporter_only INTEGER NOT NULL,
            main_inclusion_reason TEXT NOT NULL,
            rpsr_codes TEXT NOT NULL DEFAULT '',
            event_explicit8 INTEGER NOT NULL DEFAULT 0,
            event_severe10 INTEGER NOT NULL DEFAULT 0,
            event_broad47 INTEGER NOT NULL DEFAULT 0,
            distinct_explicit8_pt_count INTEGER NOT NULL DEFAULT 0,
            distinct_severe10_pt_count INTEGER NOT NULL DEFAULT 0,
            distinct_broad47_pt_count INTEGER NOT NULL DEFAULT 0,
            outcome_de INTEGER NOT NULL DEFAULT 0,
            outcome_lt INTEGER NOT NULL DEFAULT 0,
            outcome_ho INTEGER NOT NULL DEFAULT 0,
            outcome_ds INTEGER NOT NULL DEFAULT 0,
            outcome_ca INTEGER NOT NULL DEFAULT 0,
            outcome_ri INTEGER NOT NULL DEFAULT 0,
            outcome_ot INTEGER NOT NULL DEFAULT 0,
            any_serious_outcome INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY(snapshot_id, caseid),
            UNIQUE(snapshot_id, selected_source_quarter, primaryid, caseid)
        );

        CREATE TABLE reaction_long (
            snapshot_id TEXT NOT NULL, caseid TEXT NOT NULL, primaryid TEXT NOT NULL,
            source_quarter TEXT NOT NULL, pt_raw TEXT NOT NULL, pt_normalized TEXT NOT NULL,
            drug_rec_act TEXT NOT NULL, in_explicit8 INTEGER NOT NULL,
            in_severe10 INTEGER NOT NULL, in_broad47 INTEGER NOT NULL,
            PRIMARY KEY(snapshot_id, caseid, pt_normalized, drug_rec_act)
        );
        CREATE TABLE indication_long (
            snapshot_id TEXT NOT NULL, caseid TEXT NOT NULL, primaryid TEXT NOT NULL,
            source_quarter TEXT NOT NULL, drug_seq TEXT NOT NULL,
            indication_raw TEXT NOT NULL, indication_normalized TEXT NOT NULL,
            PRIMARY KEY(snapshot_id, caseid, drug_seq, indication_normalized)
        );
        CREATE TABLE outcome_long (
            snapshot_id TEXT NOT NULL, caseid TEXT NOT NULL, primaryid TEXT NOT NULL,
            source_quarter TEXT NOT NULL, outcome_code TEXT NOT NULL,
            PRIMARY KEY(snapshot_id, caseid, outcome_code)
        );
        CREATE TABLE rpsr_long (
            snapshot_id TEXT NOT NULL, caseid TEXT NOT NULL, primaryid TEXT NOT NULL,
            source_quarter TEXT NOT NULL, rpsr_code TEXT NOT NULL,
            PRIMARY KEY(snapshot_id, caseid, rpsr_code)
        );
        CREATE TABLE therapy_long (
            snapshot_id TEXT NOT NULL, caseid TEXT NOT NULL, primaryid TEXT NOT NULL,
            source_quarter TEXT NOT NULL, drug_seq TEXT NOT NULL,
            start_dt TEXT NOT NULL, end_dt TEXT NOT NULL, duration TEXT NOT NULL,
            duration_code TEXT NOT NULL,
            PRIMARY KEY(snapshot_id, caseid, drug_seq, start_dt, end_dt, duration, duration_code)
        );
        CREATE TABLE drug_mapping_observation (
            snapshot_id TEXT NOT NULL, caseid TEXT NOT NULL, primaryid TEXT NOT NULL,
            source_quarter TEXT NOT NULL, source_row INTEGER NOT NULL, drug_seq TEXT NOT NULL,
            role_code TEXT NOT NULL, raw_drugname TEXT NOT NULL, raw_prod_ai TEXT NOT NULL,
            normalized_component TEXT NOT NULL, mapping_method TEXT NOT NULL,
            mapping_status TEXT NOT NULL, parent_drug_id TEXT NOT NULL,
            candidate_parent_ids TEXT NOT NULL, candidate_parent_count INTEGER NOT NULL,
            component_count INTEGER NOT NULL, unmapped_component_count INTEGER NOT NULL,
            identity_primary_eligible INTEGER NOT NULL,
            single_parent_unambiguous INTEGER NOT NULL,
            combination_product_component INTEGER NOT NULL,
            salt_form INTEGER NOT NULL, nutritional_product INTEGER NOT NULL,
            endogenous_substance INTEGER NOT NULL, rescue_drug INTEGER NOT NULL,
            route TEXT NOT NULL, dose_vbm TEXT NOT NULL, dose_amt TEXT NOT NULL,
            dose_unit TEXT NOT NULL, dose_form TEXT NOT NULL, dose_freq TEXT NOT NULL,
            dechal TEXT NOT NULL, rechal TEXT NOT NULL,
            PRIMARY KEY(snapshot_id, caseid, source_row, normalized_component, parent_drug_id)
        );
        CREATE INDEX drug_parent_case ON drug_mapping_observation(snapshot_id, caseid, parent_drug_id);

        CREATE TABLE child_scan_checkpoint (
            schema_version TEXT NOT NULL,
            source_quarter TEXT PRIMARY KEY
        );

        CREATE TABLE case_drug_long (
            schema_version TEXT NOT NULL, snapshot_id TEXT NOT NULL,
            source_extract_date TEXT NOT NULL, first_received_quarter TEXT NOT NULL,
            identity_mapping_version TEXT NOT NULL, termset_version TEXT NOT NULL,
            information_cutoff TEXT NOT NULL, caseid TEXT NOT NULL, primaryid TEXT NOT NULL,
            parent_drug_id TEXT NOT NULL, raw_product_names TEXT NOT NULL,
            raw_ingredients TEXT NOT NULL, drug_sequences TEXT NOT NULL,
            mapping_methods TEXT NOT NULL, candidate_parent_ids TEXT NOT NULL,
            max_candidate_parent_count INTEGER NOT NULL,
            max_component_count INTEGER NOT NULL,
            max_unmapped_component_count INTEGER NOT NULL,
            identity_primary_eligible INTEGER NOT NULL,
            single_parent_unambiguous INTEGER NOT NULL,
            combination_product_component INTEGER NOT NULL, salt_form INTEGER NOT NULL,
            nutritional_product INTEGER NOT NULL, endogenous_substance INTEGER NOT NULL,
            rescue_drug INTEGER NOT NULL, role_any INTEGER NOT NULL, role_ps INTEGER NOT NULL,
            role_ss INTEGER NOT NULL, role_suspect INTEGER NOT NULL,
            role_concomitant INTEGER NOT NULL, role_interacting INTEGER NOT NULL,
            role_unknown INTEGER NOT NULL, route_values TEXT NOT NULL,
            dose_values TEXT NOT NULL, dechallenge_values TEXT NOT NULL,
            rechallenge_values TEXT NOT NULL, therapy_start_dates TEXT NOT NULL,
            therapy_end_dates TEXT NOT NULL, indication_values TEXT NOT NULL,
            coexposed_parent_drug_ids TEXT NOT NULL, coexposed_parent_count INTEGER NOT NULL,
            event_explicit8 INTEGER NOT NULL, event_severe10 INTEGER NOT NULL,
            event_broad47 INTEGER NOT NULL,
            PRIMARY KEY(snapshot_id, caseid, parent_drug_id)
        );

        CREATE TABLE parent_quarter_counts (
            schema_version TEXT NOT NULL, snapshot_id TEXT NOT NULL,
            source_extract_date TEXT NOT NULL, first_received_quarter TEXT NOT NULL,
            identity_mapping_version TEXT NOT NULL, termset_version TEXT NOT NULL,
            information_cutoff TEXT NOT NULL, country_definition TEXT NOT NULL,
            role_definition TEXT NOT NULL, parent_drug_id TEXT NOT NULL,
            drug_case_count INTEGER NOT NULL, explicit8_case_count INTEGER NOT NULL,
            severe10_case_count INTEGER NOT NULL, broad47_case_count INTEGER NOT NULL,
            PRIMARY KEY(snapshot_id, first_received_quarter, country_definition, role_definition, parent_drug_id)
        );
        CREATE TABLE system_quarter_denominators (
            schema_version TEXT NOT NULL, snapshot_id TEXT NOT NULL,
            source_extract_date TEXT NOT NULL, first_received_quarter TEXT NOT NULL,
            identity_mapping_version TEXT NOT NULL, termset_version TEXT NOT NULL,
            information_cutoff TEXT NOT NULL, country_definition TEXT NOT NULL,
            distinct_case_count INTEGER NOT NULL, explicit8_case_count INTEGER NOT NULL,
            severe10_case_count INTEGER NOT NULL, broad47_case_count INTEGER NOT NULL,
            distinct_reaction_pt_rows INTEGER NOT NULL, broad47_matched_pt_rows INTEGER NOT NULL,
            broad47_pt_match_rate REAL, meddra_version TEXT NOT NULL,
            PRIMARY KEY(snapshot_id, first_received_quarter, country_definition)
        );
        CREATE TABLE conflict_exclusion (
            schema_version TEXT NOT NULL, snapshot_id TEXT NOT NULL,
            source_extract_date TEXT NOT NULL, first_received_quarter TEXT NOT NULL,
            identity_mapping_version TEXT NOT NULL, termset_version TEXT NOT NULL,
            conflict_type TEXT NOT NULL, severity TEXT NOT NULL, caseid TEXT NOT NULL,
            primaryid TEXT NOT NULL, source_quarter TEXT NOT NULL, drug_seq TEXT NOT NULL,
            detail TEXT NOT NULL
        );
        CREATE TABLE qa (
            schema_version TEXT NOT NULL, snapshot_id TEXT NOT NULL,
            source_extract_date TEXT NOT NULL, first_received_quarter TEXT NOT NULL,
            identity_mapping_version TEXT NOT NULL, termset_version TEXT NOT NULL,
            metric TEXT NOT NULL, value_num REAL, value_text TEXT NOT NULL,
            hard_gate INTEGER NOT NULL, status TEXT NOT NULL, detail TEXT NOT NULL
        );
        """
    )


def _validate_package(package: Package) -> None:
    if not package.path.exists():
        raise FileNotFoundError(package.path)
    if package.sha256 and sha256_file(package.path) != package.sha256:
        raise ValueError(f"package SHA-256 mismatch: {package.quarter}")
    with zipfile.ZipFile(package.path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"ZIP CRC failure in {package.quarter}: {bad}")


def stage_demographics(connection: sqlite3.Connection, packages: Sequence[Package]) -> None:
    insert = """
        INSERT INTO demo_observation VALUES (
            ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
        )
    """
    for package in packages:
        _validate_package(package)
        batch: list[tuple[Any, ...]] = []
        with zipfile.ZipFile(package.path) as archive:
            member = find_table_member(archive, "demo")
            headers, rows = iter_ascii_rows(archive, member)
            _require_columns(
                headers,
                {"primaryid", "caseid", "caseversion", "init_fda_dt", "fda_dt", "reporter_country", "occr_country"},
                "DEMO",
            )
            for source_row, row in enumerate(rows, start=1):
                primaryid = first_present(row, "primaryid")
                caseid = first_present(row, "caseid")
                if not primaryid or not caseid:
                    continue
                primaryid_num = int(primaryid) if primaryid.isdigit() else None
                raw_version = first_present(row, "caseversion")
                caseversion = int(raw_version) if raw_version.isdigit() else None
                batch.append(
                    (
                        package.quarter,
                        quarter_ordinal(package.quarter),
                        source_row,
                        primaryid,
                        primaryid_num,
                        caseid,
                        caseversion,
                        normalize_fda_date(row.get("init_fda_dt")),
                        normalize_fda_date(row.get("fda_dt")),
                        first_present(row, "rept_cod"),
                        first_present(row, "mfr_sndr"),
                        first_present(row, "occp_cod"),
                        clean_country(first_present(row, "reporter_country")),
                        clean_country(first_present(row, "occr_country")),
                        first_present(row, "auth_num"),
                        first_present(row, "mfr_num"),
                        _canonical_row_hash(row),
                        json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")),
                    )
                )
                if len(batch) >= 20_000:
                    connection.executemany(insert, batch)
                    batch.clear()
            if batch:
                connection.executemany(insert, batch)
        connection.commit()


def _derive_first_received(rows: Sequence[sqlite3.Row]) -> tuple[str, str, bool]:
    # The receipt clock is frozen at the first official package in which the
    # case is visible.  A later follow-up may add or correct INIT_FDA_DT, but
    # using that future value would retroactively migrate a case between D0
    # and D1.  Multiple DEMO rows in the first package are reconciled by the
    # protocol's consistent/earliest rule.
    first_source_ord = min(int(row["source_quarter_ord"]) for row in rows)
    anchor_rows = [row for row in rows if int(row["source_quarter_ord"]) == first_source_ord]
    init_dates = sorted(
        {str(row["init_fda_dt"]) for row in anchor_rows if row["init_fda_dt"]}
    )
    if init_dates:
        return init_dates[0], "consistent_init_fda_dt" if len(init_dates) == 1 else "conflicting_init_fda_dt_earliest", len(init_dates) > 1
    fda_dates = sorted({str(row["fda_dt"]) for row in anchor_rows if row["fda_dt"]})
    if fda_dates:
        return fda_dates[0], "earliest_fda_dt", False
    earliest_quarter = str(anchor_rows[0]["source_quarter"])
    return quarter_start(earliest_quarter), "source_quarter_fallback", False


def _selection_key(row: sqlite3.Row) -> tuple[int, str, int, int, str, str]:
    return (
        int(row["caseversion"]) if row["caseversion"] is not None else -1,
        str(row["fda_dt"] or ""),
        int(row["source_quarter_ord"]),
        int(row["primaryid_num"]) if row["primaryid_num"] is not None else -1,
        str(row["primaryid"]),
        str(row["row_hash"]),
    )


def build_version_indexes(
    connection: sqlite3.Connection,
    snapshots: Sequence[SnapshotSpec],
    source_extract_date: str,
) -> None:
    version_insert = """
        INSERT INTO version_index VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """
    conflict_insert = "INSERT INTO conflict_exclusion VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)"
    for snapshot in snapshots:
        cursor = connection.execute(
            "SELECT * FROM demo_observation WHERE source_quarter_ord<=? ORDER BY caseid, source_quarter_ord, source_row",
            (quarter_ordinal(snapshot.cutoff_quarter),),
        )
        current_case: str | None = None
        rows: list[sqlite3.Row] = []

        def flush() -> None:
            if not rows:
                return
            caseid = str(rows[0]["caseid"])
            first_date, source, init_conflict = _derive_first_received(rows)
            first_quarter = date_quarter(first_date)
            selected = max(rows, key=_selection_key)
            in_period = snapshot.first_received_start <= first_date <= snapshot.first_received_end
            versions: dict[int | None, set[str]] = defaultdict(set)
            for item in rows:
                versions[item["caseversion"]].add(str(item["row_hash"]))
            for caseversion, hashes in versions.items():
                if len(hashes) > 1:
                    connection.execute(
                        conflict_insert,
                        (
                            SCHEMA_VERSION,
                            snapshot.snapshot_id,
                            source_extract_date,
                            first_quarter,
                            IDENTITY_MAPPING_VERSION,
                            TERMSET_VERSION,
                            "same_caseid_caseversion_content_conflict",
                            "warning_recorded_deterministic_selection",
                            caseid,
                            str(selected["primaryid"]),
                            str(selected["source_quarter"]),
                            "",
                            f"caseversion={caseversion!r}; distinct_content_hashes={len(hashes)}",
                        ),
                    )
            connection.execute(
                version_insert,
                (
                    SCHEMA_VERSION,
                    snapshot.snapshot_id,
                    source_extract_date,
                    first_quarter,
                    IDENTITY_MAPPING_VERSION,
                    TERMSET_VERSION,
                    snapshot.cutoff_date,
                    caseid,
                    str(selected["primaryid"]),
                    selected["caseversion"],
                    str(selected["source_quarter"]),
                    selected["fda_dt"],
                    first_date,
                    source,
                    int(init_conflict),
                    int(in_period),
                    str(selected["row_hash"]),
                    str(selected["row_json"]),
                ),
            )

        for row in cursor:
            caseid = str(row["caseid"])
            if current_case is not None and caseid != current_case:
                flush()
                rows = []
            rows.append(row)
            current_case = caseid
        flush()
        connection.commit()


def materialize_case_master(connection: sqlite3.Connection) -> None:
    conflict_insert = "INSERT INTO conflict_exclusion VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)"
    rows = connection.execute("SELECT * FROM version_index WHERE in_new_case_period=1 ORDER BY snapshot_id, caseid")
    insert = "INSERT INTO case_master VALUES (" + ",".join(["?"] * 40) + ")"
    batch: list[tuple[Any, ...]] = []
    for row in rows:
        demo = json.loads(str(row["selected_demo_json"]))
        country = country_memberships(demo.get("occr_country"), demo.get("reporter_country"))
        values = (
            row["schema_version"], row["snapshot_id"], row["source_extract_date"],
            row["first_received_quarter"], row["identity_mapping_version"], row["termset_version"],
            row["information_cutoff"], row["caseid"], row["primaryid"], row["caseversion"],
            row["selected_source_quarter"], row["first_received_date"], row["first_received_source"],
            first_present(demo, "rept_cod"), first_present(demo, "mfr_sndr"),
            first_present(demo, "occp_cod"), clean_country(first_present(demo, "reporter_country")),
            clean_country(first_present(demo, "occr_country")), int(country["occr_country_missing"]),
            int(country["reporter_country_missing"]), int(country["explicit_ca_excluded"]),
            int(country["main_occr_else_reporter"]), int(country["occr_only"]),
            int(country["reporter_only"]), str(country["main_inclusion_reason"]), "",
            0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
        )
        if len(values) != 40:
            raise AssertionError(f"case_master value width={len(values)}")
        batch.append(values)
        if country["explicit_ca_excluded"]:
            connection.execute(
                conflict_insert,
                (
                    SCHEMA_VERSION, row["snapshot_id"], row["source_extract_date"],
                    row["first_received_quarter"], IDENTITY_MAPPING_VERSION, TERMSET_VERSION,
                    "explicit_canada_country_exclusion", "expected_exclusion", row["caseid"],
                    row["primaryid"], row["selected_source_quarter"], "",
                    f"occr={clean_country(demo.get('occr_country'))}; reporter={clean_country(demo.get('reporter_country'))}",
                ),
            )
        if len(batch) >= 20_000:
            connection.executemany(insert, batch)
            batch.clear()
    if batch:
        connection.executemany(insert, batch)
    connection.commit()


def _selected_by_primary(connection: sqlite3.Connection, quarter: str) -> dict[str, list[tuple[str, str]]]:
    values: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for row in connection.execute(
        "SELECT snapshot_id, caseid, primaryid FROM case_master WHERE selected_source_quarter=?",
        (quarter,),
    ):
        values[str(row["primaryid"])].append((str(row["snapshot_id"]), str(row["caseid"])))
    return values


def _matching_selected(
    connection: sqlite3.Connection,
    selected: Mapping[str, Sequence[tuple[str, str]]],
    package: Package,
    table: str,
    row: Mapping[str, Any],
    drug_seq: str = "",
) -> list[tuple[str, str]]:
    primaryid = first_present(row, "primaryid")
    if not primaryid or primaryid not in selected:
        return []
    row_caseid = first_present(row, "caseid")
    matches = [
        (snapshot, caseid)
        for snapshot, caseid in selected[primaryid]
        if row_caseid == caseid
    ]
    if matches:
        return matches
    for snapshot, expected_caseid in selected[primaryid]:
        master = connection.execute(
            "SELECT source_extract_date,first_received_quarter FROM case_master WHERE snapshot_id=? AND caseid=?",
            (snapshot, expected_caseid),
        ).fetchone()
        connection.execute(
            "INSERT INTO conflict_exclusion VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                SCHEMA_VERSION, snapshot, master["source_extract_date"], master["first_received_quarter"],
                IDENTITY_MAPPING_VERSION, TERMSET_VERSION, "selected_primaryid_child_caseid_mismatch",
                "hard_error", expected_caseid, primaryid, package.quarter, drug_seq,
                f"table={table}; child_caseid={row_caseid!r}",
            ),
        )
    return []


def _flush_batch(
    connection: sqlite3.Connection,
    sql: str,
    batch: list[tuple[Any, ...]],
    *,
    force: bool = False,
    batch_size: int = 20_000,
) -> None:
    if batch and (force or len(batch) >= batch_size):
        connection.executemany(sql, batch)
        batch.clear()


def stage_selected_children(
    connection: sqlite3.Connection,
    packages: Sequence[Package],
    resolver: IdentityResolver,
    explicit: frozenset[str],
    severe: frozenset[str],
    broad: frozenset[str],
) -> None:
    for package in packages:
        selected = _selected_by_primary(connection, package.quarter)
        if not selected:
            _write_child_scan_checkpoint(connection, package.quarter)
            connection.commit()
            continue
        selected_meta = {
            (str(row["snapshot_id"]), str(row["caseid"])): (
                str(row["source_extract_date"]),
                str(row["first_received_quarter"]),
            )
            for row in connection.execute(
                """SELECT snapshot_id,caseid,source_extract_date,first_received_quarter
                   FROM case_master WHERE selected_source_quarter=?""",
                (package.quarter,),
            )
        }
        with zipfile.ZipFile(package.path) as archive:
            # REAC
            member = find_table_member(archive, "reac")
            headers, rows = iter_ascii_rows(archive, member)
            _require_columns(headers, {"primaryid", "caseid", "pt"}, "REAC")
            reaction_batch: list[tuple[Any, ...]] = []
            reaction_insert = "INSERT OR IGNORE INTO reaction_long VALUES (?,?,?,?,?,?,?,?,?,?)"
            for row in rows:
                pt_raw = first_present(row, "pt")
                pt = normalize_term(pt_raw)
                if not pt:
                    continue
                for snapshot, caseid in _matching_selected(connection, selected, package, "REAC", row):
                    reaction_batch.append(
                        (snapshot, caseid, first_present(row, "primaryid"), package.quarter, pt_raw, pt,
                         first_present(row, "drug_rec_act"), int(pt in explicit), int(pt in severe), int(pt in broad))
                    )
                    _flush_batch(connection, reaction_insert, reaction_batch)
            _flush_batch(connection, reaction_insert, reaction_batch, force=True)

            # INDI
            member = find_table_member(archive, "indi")
            headers, rows = iter_ascii_rows(archive, member)
            _require_columns(headers, {"primaryid", "caseid", "indi_drug_seq", "indi_pt"}, "INDI")
            indication_batch: list[tuple[Any, ...]] = []
            indication_insert = "INSERT OR IGNORE INTO indication_long VALUES (?,?,?,?,?,?,?)"
            for row in rows:
                raw = first_present(row, "indi_pt")
                normalized = normalize_term(raw)
                if not normalized:
                    continue
                drug_seq = first_present(row, "indi_drug_seq")
                for snapshot, caseid in _matching_selected(connection, selected, package, "INDI", row, drug_seq):
                    indication_batch.append((snapshot, caseid, first_present(row, "primaryid"), package.quarter, drug_seq, raw, normalized))
                    _flush_batch(connection, indication_insert, indication_batch)
            _flush_batch(connection, indication_insert, indication_batch, force=True)

            # OUTC
            member = find_table_member(archive, "outc")
            headers, rows = iter_ascii_rows(archive, member)
            _require_columns(headers, {"primaryid", "caseid", "outc_cod"}, "OUTC")
            outcome_batch: list[tuple[Any, ...]] = []
            outcome_insert = "INSERT OR IGNORE INTO outcome_long VALUES (?,?,?,?,?)"
            for row in rows:
                code = first_present(row, "outc_cod").upper()
                if not code:
                    continue
                for snapshot, caseid in _matching_selected(connection, selected, package, "OUTC", row):
                    outcome_batch.append((snapshot, caseid, first_present(row, "primaryid"), package.quarter, code))
                    _flush_batch(connection, outcome_insert, outcome_batch)
            _flush_batch(connection, outcome_insert, outcome_batch, force=True)

            # RPSR
            member = find_table_member(archive, "rpsr")
            headers, rows = iter_ascii_rows(archive, member)
            _require_columns(headers, {"primaryid", "caseid", "rpsr_cod"}, "RPSR")
            rpsr_batch: list[tuple[Any, ...]] = []
            rpsr_insert = "INSERT OR IGNORE INTO rpsr_long VALUES (?,?,?,?,?)"
            for row in rows:
                code = first_present(row, "rpsr_cod")
                if not code:
                    continue
                for snapshot, caseid in _matching_selected(connection, selected, package, "RPSR", row):
                    rpsr_batch.append((snapshot, caseid, first_present(row, "primaryid"), package.quarter, code))
                    _flush_batch(connection, rpsr_insert, rpsr_batch)
            _flush_batch(connection, rpsr_insert, rpsr_batch, force=True)

            # THER
            member = find_table_member(archive, "ther")
            headers, rows = iter_ascii_rows(archive, member)
            _require_columns(headers, {"primaryid", "caseid", "dsg_drug_seq"}, "THER")
            therapy_batch: list[tuple[Any, ...]] = []
            therapy_insert = "INSERT OR IGNORE INTO therapy_long VALUES (?,?,?,?,?,?,?,?,?)"
            for row in rows:
                drug_seq = first_present(row, "dsg_drug_seq")
                for snapshot, caseid in _matching_selected(connection, selected, package, "THER", row, drug_seq):
                    therapy_batch.append(
                        (snapshot, caseid, first_present(row, "primaryid"), package.quarter, drug_seq,
                         first_present(row, "start_dt"), first_present(row, "end_dt"),
                         first_present(row, "dur"), first_present(row, "dur_cod"))
                    )
                    _flush_batch(connection, therapy_insert, therapy_batch)
            _flush_batch(connection, therapy_insert, therapy_batch, force=True)

            # DRUG
            member = find_table_member(archive, "drug")
            headers, rows = iter_ascii_rows(archive, member)
            _require_columns(headers, {"primaryid", "caseid", "drug_seq", "role_cod", "drugname", "prod_ai"}, "DRUG")
            drug_batch: list[tuple[Any, ...]] = []
            conflict_batch: list[tuple[Any, ...]] = []
            drug_insert = "INSERT OR IGNORE INTO drug_mapping_observation VALUES (" + ",".join(["?"] * 32) + ")"
            conflict_insert = "INSERT INTO conflict_exclusion VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)"
            for source_row, row in enumerate(rows, start=1):
                drug_seq = first_present(row, "drug_seq")
                matches = _matching_selected(connection, selected, package, "DRUG", row, drug_seq)
                if not matches:
                    continue
                raw_name = first_present(row, "drugname")
                raw_ai = first_present(row, "prod_ai")
                normalized_product = normalize_name(f"{raw_name} {raw_ai}")
                nutritional = has_any_token(normalized_product, NUTRITION_TOKENS)
                endogenous = has_any_token(normalized_product, ENDOGENOUS_TOKENS)
                rescue = has_any_token(normalized_product, RESCUE_TOKENS)
                candidates = resolver.map_row(raw_name, raw_ai)
                for snapshot, caseid in matches:
                    extract_date, first_quarter = selected_meta[(snapshot, caseid)]
                    for candidate in candidates:
                        drug_batch.append(
                            (
                                snapshot, caseid, first_present(row, "primaryid"), package.quarter, source_row,
                                drug_seq, first_present(row, "role_cod").upper(), raw_name, raw_ai,
                                candidate.normalized_component, candidate.mapping_method, candidate.mapping_status,
                                candidate.parent_drug_id, candidate.candidate_parent_ids,
                                candidate.candidate_parent_count, candidate.component_count,
                                candidate.unmapped_component_count, int(candidate.identity_primary_eligible),
                                int(candidate.single_parent_unambiguous), int(candidate.combination_product_component),
                                int(candidate.salt_form), int(nutritional), int(endogenous), int(rescue),
                                first_present(row, "route"), first_present(row, "dose_vbm"),
                                first_present(row, "dose_amt"), first_present(row, "dose_unit"),
                                first_present(row, "dose_form"), first_present(row, "dose_freq"),
                                first_present(row, "dechal"), first_present(row, "rechal"),
                            )
                        )
                        if not candidate.identity_primary_eligible:
                            conflict_batch.append(
                                (
                                    SCHEMA_VERSION, snapshot, extract_date,
                                    first_quarter, IDENTITY_MAPPING_VERSION, TERMSET_VERSION,
                                    f"drug_identity_{candidate.mapping_status}_or_partial", "excluded_from_primary_parent_counts",
                                    caseid, first_present(row, "primaryid"), package.quarter, drug_seq,
                                    f"drugname={raw_name!r}; prod_ai={raw_ai!r}; candidates={candidate.candidate_parent_ids!r}; unmapped_components={candidate.unmapped_component_count}",
                                ),
                            )
                        _flush_batch(connection, drug_insert, drug_batch)
                        _flush_batch(connection, conflict_insert, conflict_batch)
            _flush_batch(connection, drug_insert, drug_batch, force=True)
            _flush_batch(connection, conflict_insert, conflict_batch, force=True)
        _write_child_scan_checkpoint(connection, package.quarter)
        connection.commit()


def _write_child_scan_checkpoint(
    connection: sqlite3.Connection, source_quarter: str
) -> None:
    """Record one package scan in the same transaction as its child rows."""
    connection.execute(
        "INSERT OR REPLACE INTO child_scan_checkpoint VALUES (?,?)",
        (SCHEMA_VERSION, source_quarter),
    )


def update_case_context(connection: sqlite3.Connection) -> None:
    # This is intentionally one set-based transaction.  The previous Python
    # fetchall + per-case UPDATE path was prohibitively slow for millions of
    # cases and could leave a partially updated context after interruption.
    connection.executescript(
        """
        BEGIN IMMEDIATE;

        UPDATE case_master SET
          rpsr_codes='',
          event_explicit8=0,event_severe10=0,event_broad47=0,
          distinct_explicit8_pt_count=0,distinct_severe10_pt_count=0,
          distinct_broad47_pt_count=0,
          outcome_de=0,outcome_lt=0,outcome_ho=0,outcome_ds=0,
          outcome_ca=0,outcome_ri=0,outcome_ot=0,any_serious_outcome=0;

        DROP TABLE IF EXISTS temp.reaction_case_context;
        CREATE TEMP TABLE reaction_case_context AS
          SELECT snapshot_id,caseid,
                 MAX(in_explicit8) event_explicit8,
                 MAX(in_severe10) event_severe10,
                 MAX(in_broad47) event_broad47,
                 COUNT(DISTINCT CASE WHEN in_explicit8=1 THEN pt_normalized END)
                   distinct_explicit8_pt_count,
                 COUNT(DISTINCT CASE WHEN in_severe10=1 THEN pt_normalized END)
                   distinct_severe10_pt_count,
                 COUNT(DISTINCT CASE WHEN in_broad47=1 THEN pt_normalized END)
                   distinct_broad47_pt_count
          FROM reaction_long GROUP BY snapshot_id,caseid;
        CREATE INDEX temp.reaction_case_context_key
          ON reaction_case_context(snapshot_id,caseid);

        UPDATE case_master AS c SET
          event_explicit8=a.event_explicit8,
          event_severe10=a.event_severe10,
          event_broad47=a.event_broad47,
          distinct_explicit8_pt_count=a.distinct_explicit8_pt_count,
          distinct_severe10_pt_count=a.distinct_severe10_pt_count,
          distinct_broad47_pt_count=a.distinct_broad47_pt_count
        FROM reaction_case_context AS a
        WHERE a.snapshot_id=c.snapshot_id AND a.caseid=c.caseid;

        DROP TABLE IF EXISTS temp.outcome_case_context;
        CREATE TEMP TABLE outcome_case_context AS
          SELECT snapshot_id,caseid,
                 MAX(outcome_code='DE') outcome_de,
                 MAX(outcome_code='LT') outcome_lt,
                 MAX(outcome_code='HO') outcome_ho,
                 MAX(outcome_code='DS') outcome_ds,
                 MAX(outcome_code='CA') outcome_ca,
                 MAX(outcome_code='RI') outcome_ri,
                 MAX(outcome_code='OT') outcome_ot,
                 MAX(outcome_code IN ('DE','LT','HO','DS','CA','RI','OT'))
                   any_serious_outcome
          FROM outcome_long GROUP BY snapshot_id,caseid;
        CREATE INDEX temp.outcome_case_context_key
          ON outcome_case_context(snapshot_id,caseid);

        UPDATE case_master AS c SET
          outcome_de=a.outcome_de,outcome_lt=a.outcome_lt,
          outcome_ho=a.outcome_ho,outcome_ds=a.outcome_ds,
          outcome_ca=a.outcome_ca,outcome_ri=a.outcome_ri,
          outcome_ot=a.outcome_ot,any_serious_outcome=a.any_serious_outcome
        FROM outcome_case_context AS a
        WHERE a.snapshot_id=c.snapshot_id AND a.caseid=c.caseid;

        DROP TABLE IF EXISTS temp.rpsr_case_context;
        CREATE TEMP TABLE rpsr_case_context AS
          SELECT snapshot_id,caseid,GROUP_CONCAT(DISTINCT rpsr_code) rpsr_codes
          FROM rpsr_long GROUP BY snapshot_id,caseid;
        CREATE INDEX temp.rpsr_case_context_key
          ON rpsr_case_context(snapshot_id,caseid);

        UPDATE case_master AS c SET rpsr_codes=a.rpsr_codes
        FROM rpsr_case_context AS a
        WHERE a.snapshot_id=c.snapshot_id AND a.caseid=c.caseid;

        COMMIT;
        """
    )


def materialize_case_drugs(connection: sqlite3.Connection) -> None:
    connection.execute("DELETE FROM case_drug_long")
    connection.executescript(
        """
        DROP TABLE IF EXISTS temp.therapy_by_drug_seq;
        CREATE TEMP TABLE therapy_by_drug_seq AS
          SELECT snapshot_id,caseid,drug_seq,
                 GROUP_CONCAT(DISTINCT start_dt) therapy_start_dates,
                 GROUP_CONCAT(DISTINCT end_dt) therapy_end_dates
          FROM therapy_long GROUP BY snapshot_id,caseid,drug_seq;
        CREATE INDEX temp.therapy_by_drug_seq_key
          ON therapy_by_drug_seq(snapshot_id,caseid,drug_seq);

        DROP TABLE IF EXISTS temp.indication_by_drug_seq;
        CREATE TEMP TABLE indication_by_drug_seq AS
          SELECT snapshot_id,caseid,drug_seq,
                 GROUP_CONCAT(DISTINCT indication_normalized) indication_values
          FROM indication_long GROUP BY snapshot_id,caseid,drug_seq;
        CREATE INDEX temp.indication_by_drug_seq_key
          ON indication_by_drug_seq(snapshot_id,caseid,drug_seq);

        DROP TABLE IF EXISTS temp.case_parent_set;
        CREATE TEMP TABLE case_parent_set AS
          SELECT snapshot_id,caseid,GROUP_CONCAT(DISTINCT parent_drug_id) parent_ids
          FROM drug_mapping_observation
          WHERE parent_drug_id<>'' AND identity_primary_eligible=1
          GROUP BY snapshot_id,caseid;
        CREATE INDEX temp.case_parent_set_key ON case_parent_set(snapshot_id,caseid);
        """
    )
    query = """
        SELECT d.snapshot_id,d.caseid,d.parent_drug_id,c.source_extract_date,
               c.first_received_quarter,c.information_cutoff,c.primaryid,
               GROUP_CONCAT(DISTINCT d.raw_drugname),GROUP_CONCAT(DISTINCT d.raw_prod_ai),
               GROUP_CONCAT(DISTINCT d.drug_seq),GROUP_CONCAT(DISTINCT d.mapping_method),
               GROUP_CONCAT(DISTINCT d.candidate_parent_ids),MAX(d.candidate_parent_count),
               MAX(d.component_count),MAX(d.unmapped_component_count),MAX(d.identity_primary_eligible),
               MAX(d.single_parent_unambiguous),MAX(d.combination_product_component),MAX(d.salt_form),
               MAX(d.nutritional_product),MAX(d.endogenous_substance),MAX(d.rescue_drug),
               MAX(1),MAX(d.role_code='PS'),MAX(d.role_code='SS'),MAX(d.role_code IN ('PS','SS')),
               MAX(d.role_code='C'),MAX(d.role_code='I'),MAX(d.role_code NOT IN ('PS','SS','C','I')),
               GROUP_CONCAT(DISTINCT d.route),GROUP_CONCAT(DISTINCT (d.dose_vbm||' '||d.dose_amt||' '||d.dose_unit||' '||d.dose_form||' '||d.dose_freq)),
               GROUP_CONCAT(DISTINCT d.dechal),GROUP_CONCAT(DISTINCT d.rechal),
               GROUP_CONCAT(DISTINCT t.therapy_start_dates),
               GROUP_CONCAT(DISTINCT t.therapy_end_dates),
               GROUP_CONCAT(DISTINCT i.indication_values),p.parent_ids,
               c.event_explicit8,c.event_severe10,c.event_broad47
        FROM drug_mapping_observation d
        JOIN case_master c ON c.snapshot_id=d.snapshot_id AND c.caseid=d.caseid
        LEFT JOIN therapy_by_drug_seq t
          ON t.snapshot_id=d.snapshot_id AND t.caseid=d.caseid AND t.drug_seq=d.drug_seq
        LEFT JOIN indication_by_drug_seq i
          ON i.snapshot_id=d.snapshot_id AND i.caseid=d.caseid AND i.drug_seq=d.drug_seq
        LEFT JOIN case_parent_set p ON p.snapshot_id=d.snapshot_id AND p.caseid=d.caseid
        WHERE d.parent_drug_id<>'' AND d.identity_primary_eligible=1
        GROUP BY d.snapshot_id,d.caseid,d.parent_drug_id
        ORDER BY d.snapshot_id,d.caseid,d.parent_drug_id
    """
    insert = "INSERT INTO case_drug_long VALUES (" + ",".join(["?"] * 44) + ")"
    batch: list[tuple[Any, ...]] = []
    for row in connection.execute(query):
        snapshot, caseid, parent = str(row[0]), str(row[1]), str(row[2])
        coexposed = sorted(
            value
            for value in str(row[36] or "").split(",")
            if value and value != parent
        )
        values = (
            SCHEMA_VERSION, snapshot, str(row[3]), str(row[4]),
            IDENTITY_MAPPING_VERSION, TERMSET_VERSION, str(row[5]), caseid,
            str(row[6]), parent,
            *("" if value is None else str(value) for value in row[7:12]),
            int(row[12] or 0), int(row[13] or 0), int(row[14] or 0), int(row[15] or 0),
            int(row[16] or 0), int(row[17] or 0), int(row[18] or 0), int(row[19] or 0),
            int(row[20] or 0), int(row[21] or 0), int(row[22] or 0), int(row[23] or 0),
            int(row[24] or 0), int(row[25] or 0), int(row[26] or 0), int(row[27] or 0),
            int(row[28] or 0), str(row[29] or ""), str(row[30] or ""), str(row[31] or ""),
            str(row[32] or ""), str(row[33] or ""), str(row[34] or ""),
            str(row[35] or ""), "|".join(coexposed), len(coexposed),
            int(row[37] or 0), int(row[38] or 0), int(row[39] or 0),
        )
        if len(values) != 44:
            raise AssertionError(f"case_drug_long value width={len(values)}")
        batch.append(values)
        if len(batch) >= 10_000:
            connection.executemany(insert, batch)
            batch.clear()
    if batch:
        connection.executemany(insert, batch)
    connection.commit()


def _country_sql(definition: str) -> str:
    return {
        "main_occr_else_reporter": "country_main=1",
        "occr_only": "country_occr_only=1",
        "reporter_only": "country_reporter_only=1",
    }[definition]


def _role_sql(definition: str) -> str:
    return {
        "any": "role_any=1",
        "suspect_ps_ss": "role_suspect=1",
        "ps_only": "role_ps=1",
        "ss_only": "role_ss=1",
        "concomitant": "role_concomitant=1",
    }[definition]


def materialize_quarter_counts(connection: sqlite3.Connection) -> None:
    connection.execute("DELETE FROM parent_quarter_counts")
    connection.execute("DELETE FROM system_quarter_denominators")
    for country in COUNTRY_DEFINITIONS:
        csql = _country_sql(country)
        for role in ROLE_DEFINITIONS:
            rsql = _role_sql(role)
            rows = connection.execute(
                f"""
                SELECT d.snapshot_id,d.first_received_quarter,d.parent_drug_id,
                       COUNT(*),SUM(d.event_explicit8),SUM(d.event_severe10),SUM(d.event_broad47)
                FROM case_drug_long d JOIN case_master c
                  ON c.snapshot_id=d.snapshot_id AND c.caseid=d.caseid
                WHERE c.{csql} AND d.{rsql} AND d.identity_primary_eligible=1
                GROUP BY d.snapshot_id,d.first_received_quarter,d.parent_drug_id
                """
            ).fetchall()
            for row in rows:
                cutoff = connection.execute(
                    "SELECT information_cutoff,source_extract_date FROM case_master WHERE snapshot_id=? LIMIT 1",
                    (row[0],),
                ).fetchone()
                connection.execute(
                    "INSERT INTO parent_quarter_counts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (SCHEMA_VERSION, row[0], cutoff[1], row[1], IDENTITY_MAPPING_VERSION, TERMSET_VERSION,
                     cutoff[0], country, role, row[2], int(row[3]), int(row[4] or 0),
                     int(row[5] or 0), int(row[6] or 0)),
                )
        rows = connection.execute(
            f"""
            SELECT c.snapshot_id,c.first_received_quarter,COUNT(*),SUM(c.event_explicit8),
                   SUM(c.event_severe10),SUM(c.event_broad47)
            FROM case_master c WHERE c.{csql}
            GROUP BY c.snapshot_id,c.first_received_quarter
            """
        ).fetchall()
        for row in rows:
            reaction = connection.execute(
                f"""
                SELECT COUNT(*),SUM(r.in_broad47) FROM reaction_long r JOIN case_master c
                  ON c.snapshot_id=r.snapshot_id AND c.caseid=r.caseid
                WHERE c.snapshot_id=? AND c.first_received_quarter=? AND c.{csql}
                """,
                (row[0], row[1]),
            ).fetchone()
            total_pt, matched_pt = int(reaction[0] or 0), int(reaction[1] or 0)
            cutoff = connection.execute(
                "SELECT information_cutoff,source_extract_date FROM case_master WHERE snapshot_id=? LIMIT 1", (row[0],)
            ).fetchone()
            connection.execute(
                "INSERT INTO system_quarter_denominators VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (SCHEMA_VERSION, row[0], cutoff[1], row[1], IDENTITY_MAPPING_VERSION, TERMSET_VERSION,
                 cutoff[0], country, int(row[2]), int(row[3] or 0), int(row[4] or 0), int(row[5] or 0),
                 total_pt, matched_pt, matched_pt / total_pt if total_pt else None,
                 "not_provided_in_faers_ascii"),
            )
    connection.commit()


def _qa_add(
    connection: sqlite3.Connection,
    source_extract_date: str,
    metric: str,
    value: float | int | str,
    *,
    hard: bool,
    passes: bool,
    detail: str,
    snapshot_id: str = "all",
    first_received_quarter: str = "",
) -> None:
    numeric = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    connection.execute(
        "INSERT INTO qa VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (SCHEMA_VERSION, snapshot_id, source_extract_date, first_received_quarter,
         IDENTITY_MAPPING_VERSION, TERMSET_VERSION, metric, numeric, str(value), int(hard),
         "PASS" if passes else "FAIL", detail),
    )


def run_qa(
    connection: sqlite3.Connection,
    snapshots: Sequence[SnapshotSpec],
    source_extract_date: str,
    explicit: frozenset[str],
    severe: frozenset[str],
    broad: frozenset[str],
) -> bool:
    connection.execute("DELETE FROM qa")
    for metric, observed, expected in (
        ("explicit_termset_size", len(explicit), 8),
        ("severe_termset_size", len(severe), 10),
        ("broad_termset_size", len(broad), 47),
        ("explicit_severe_intersection_size", len(explicit & severe), 1),
    ):
        _qa_add(
            connection,
            source_extract_date,
            metric,
            observed,
            hard=True,
            passes=observed == expected,
            detail=f"Frozen term-set invariant; expected={expected}.",
        )
    for snapshot in snapshots:
        sid = snapshot.snapshot_id
        duplicate = connection.execute(
            "SELECT COUNT(*)-COUNT(DISTINCT caseid) FROM version_index WHERE snapshot_id=?", (sid,)
        ).fetchone()[0]
        _qa_add(connection, source_extract_date, "duplicate_selected_case_versions", duplicate, hard=True,
                passes=duplicate == 0, detail="Each cutoff must select exactly one row per caseid.", snapshot_id=sid)
        late = connection.execute(
            "SELECT COUNT(*) FROM version_index WHERE snapshot_id=? AND selected_source_quarter>?", (sid, snapshot.cutoff_quarter)
        ).fetchone()[0]
        _qa_add(connection, source_extract_date, "selected_source_after_cutoff", late, hard=True,
                passes=late == 0, detail=f"No source package may be later than {snapshot.cutoff_quarter}.", snapshot_id=sid)
        nonnumeric = connection.execute(
            """SELECT COUNT(*) FROM version_index v JOIN demo_observation d
               ON d.source_quarter=v.selected_source_quarter AND d.primaryid=v.primaryid AND d.caseid=v.caseid
               WHERE v.snapshot_id=? AND d.primaryid_num IS NULL""", (sid,)
        ).fetchone()[0]
        _qa_add(connection, source_extract_date, "selected_primaryid_not_numeric", nonnumeric, hard=True,
                passes=nonnumeric == 0, detail="The final version tie-breaker requires numeric primaryid.", snapshot_id=sid)
        missing_version = connection.execute(
            "SELECT COUNT(*) FROM version_index WHERE snapshot_id=? AND caseversion IS NULL", (sid,)
        ).fetchone()[0]
        _qa_add(connection, source_extract_date, "selected_caseversion_missing", missing_version, hard=True,
                passes=missing_version == 0, detail="caseversion is required for the primary ordering.", snapshot_id=sid)
        temporal = connection.execute(
            """SELECT COUNT(*) FROM version_index
               WHERE snapshot_id=? AND first_received_date>date(substr(selected_source_quarter,1,4)||'-'||
                 CASE substr(selected_source_quarter,6,1) WHEN '1' THEN '03-31' WHEN '2' THEN '06-30'
                 WHEN '3' THEN '09-30' ELSE '12-31' END)""", (sid,)
        ).fetchone()[0]
        _qa_add(connection, source_extract_date, "first_received_after_selected_source_quarter", temporal, hard=True,
                passes=temporal == 0, detail="First receipt cannot postdate the package containing the selected version.", snapshot_id=sid)
        reattributed = connection.execute(
            "SELECT COUNT(*) FROM case_master WHERE snapshot_id=? AND first_received_quarter<>selected_source_quarter", (sid,)
        ).fetchone()[0]
        _qa_add(connection, source_extract_date, "cases_reattributed_from_selected_package_to_first_receipt_quarter",
                reattributed, hard=False, passes=True, detail="Required audit of old-case updates appearing in later packages.", snapshot_id=sid)
        fallback = connection.execute(
            "SELECT COUNT(*) FROM version_index WHERE snapshot_id=? AND first_received_source='source_quarter_fallback'", (sid,)
        ).fetchone()[0]
        _qa_add(connection, source_extract_date, "first_received_source_quarter_fallback_count", fallback,
                hard=False, passes=True, detail="No valid init_fda_dt or fda_dt existed.", snapshot_id=sid)

    overlap = connection.execute(
        """SELECT COUNT(*) FROM case_master a JOIN case_master b ON a.caseid=b.caseid
           WHERE a.snapshot_id='D0_asof_2019Q4' AND b.snapshot_id='D1_asof_2022Q4'"""
    ).fetchone()[0]
    _qa_add(connection, source_extract_date, "cross_window_new_case_overlap", overlap, hard=True,
            passes=overlap == 0, detail="2016--2019 and 2020--2022 new-case cohorts must be disjoint.")
    clock_migration = connection.execute(
        """SELECT COUNT(*) FROM version_index d0 JOIN version_index d1 ON d0.caseid=d1.caseid
           WHERE d0.snapshot_id='D0_asof_2019Q4' AND d1.snapshot_id='D1_asof_2022Q4'
             AND (d0.first_received_date<>d1.first_received_date
                  OR d0.first_received_quarter<>d1.first_received_quarter)"""
    ).fetchone()[0]
    _qa_add(
        connection,
        source_extract_date,
        "cross_cutoff_first_received_clock_migrations",
        clock_migration,
        hard=True,
        passes=clock_migration == 0,
        detail=(
            "The first-observation receipt clock is immutable; later case versions "
            "cannot move a case to a different date or quarter."
        ),
    )
    explicit_ca = connection.execute(
        "SELECT COUNT(*) FROM case_master WHERE country_main=1 AND (occr_country='CA' OR reporter_country='CA')"
    ).fetchone()[0]
    _qa_add(connection, source_extract_date, "explicit_canada_in_us_main", explicit_ca, hard=True,
            passes=explicit_ca == 0, detail="Either country field equal to CA is a hard exclusion.")
    bad_fallback = connection.execute(
        """SELECT COUNT(*) FROM case_master WHERE country_main=1 AND occr_country<>'' AND occr_country<>'US'"""
    ).fetchone()[0]
    _qa_add(connection, source_extract_date, "reporter_overrode_nonmissing_occurrence_country", bad_fallback,
            hard=True, passes=bad_fallback == 0, detail="Reporter country may be used only when occurrence country is empty.")
    country_rule_drift = connection.execute(
        """
        SELECT COUNT(*) FROM case_master WHERE
          country_main <> CASE
            WHEN occr_country='CA' OR reporter_country='CA' THEN 0
            WHEN occr_country<>'' THEN occr_country='US'
            ELSE reporter_country='US' END
          OR country_occr_only <> CASE
            WHEN occr_country='CA' OR reporter_country='CA' THEN 0 ELSE occr_country='US' END
          OR country_reporter_only <> CASE
            WHEN occr_country='CA' OR reporter_country='CA' THEN 0 ELSE reporter_country='US' END
        """
    ).fetchone()[0]
    _qa_add(
        connection,
        source_extract_date,
        "country_definition_recomputation_mismatches",
        country_rule_drift,
        hard=True,
        passes=country_rule_drift == 0,
        detail="All three country flags are recomputed from the retained raw fields.",
    )
    for row in connection.execute(
        """
        SELECT snapshot_id,first_received_quarter,COUNT(*),SUM(occr_country_missing),
               SUM(reporter_country_missing),SUM(country_main),SUM(country_occr_only),
               SUM(country_reporter_only),SUM(explicit_ca_excluded)
        FROM case_master GROUP BY snapshot_id,first_received_quarter
        ORDER BY snapshot_id,first_received_quarter
        """
    ).fetchall():
        detail = (
            f"cases={row[2]}; missing_occr={row[3]}; missing_reporter={row[4]}; "
            f"main={row[5]}; occr_only={row[6]}; reporter_only={row[7]}; explicit_ca={row[8]}"
        )
        _qa_add(
            connection,
            source_extract_date,
            "country_missingness_and_membership_quarter_audit",
            int(row[2]),
            hard=False,
            passes=True,
            detail=detail,
            snapshot_id=str(row[0]),
            first_received_quarter=str(row[1]),
        )
    child_mismatch = connection.execute(
        "SELECT COUNT(*) FROM conflict_exclusion WHERE conflict_type='selected_primaryid_child_caseid_mismatch'"
    ).fetchone()[0]
    _qa_add(connection, source_extract_date, "selected_version_child_key_mismatches", child_mismatch, hard=True,
            passes=child_mismatch == 0, detail="All child rows must match selected source_quarter+primaryid+caseid.")
    materialized_key_mismatch = connection.execute(
        """
        SELECT COUNT(*) FROM (
          SELECT x.snapshot_id,x.caseid FROM reaction_long x LEFT JOIN case_master c
            ON c.snapshot_id=x.snapshot_id AND c.caseid=x.caseid
            WHERE c.caseid IS NULL OR x.primaryid<>c.primaryid OR x.source_quarter<>c.selected_source_quarter
          UNION ALL
          SELECT x.snapshot_id,x.caseid FROM indication_long x LEFT JOIN case_master c
            ON c.snapshot_id=x.snapshot_id AND c.caseid=x.caseid
            WHERE c.caseid IS NULL OR x.primaryid<>c.primaryid OR x.source_quarter<>c.selected_source_quarter
          UNION ALL
          SELECT x.snapshot_id,x.caseid FROM outcome_long x LEFT JOIN case_master c
            ON c.snapshot_id=x.snapshot_id AND c.caseid=x.caseid
            WHERE c.caseid IS NULL OR x.primaryid<>c.primaryid OR x.source_quarter<>c.selected_source_quarter
          UNION ALL
          SELECT x.snapshot_id,x.caseid FROM rpsr_long x LEFT JOIN case_master c
            ON c.snapshot_id=x.snapshot_id AND c.caseid=x.caseid
            WHERE c.caseid IS NULL OR x.primaryid<>c.primaryid OR x.source_quarter<>c.selected_source_quarter
          UNION ALL
          SELECT x.snapshot_id,x.caseid FROM therapy_long x LEFT JOIN case_master c
            ON c.snapshot_id=x.snapshot_id AND c.caseid=x.caseid
            WHERE c.caseid IS NULL OR x.primaryid<>c.primaryid OR x.source_quarter<>c.selected_source_quarter
          UNION ALL
          SELECT x.snapshot_id,x.caseid FROM drug_mapping_observation x LEFT JOIN case_master c
            ON c.snapshot_id=x.snapshot_id AND c.caseid=x.caseid
            WHERE c.caseid IS NULL OR x.primaryid<>c.primaryid OR x.source_quarter<>c.selected_source_quarter
        )
        """
    ).fetchone()[0]
    _qa_add(
        connection,
        source_extract_date,
        "materialized_child_rows_outside_selected_version_key",
        materialized_key_mismatch,
        hard=True,
        passes=materialized_key_mismatch == 0,
        detail="Rechecks DEMO-selected source_quarter+primaryid+caseid after all seven child scans.",
    )
    missing_drug = connection.execute(
        """SELECT COUNT(*) FROM case_master c WHERE NOT EXISTS(
             SELECT 1 FROM drug_mapping_observation d
             WHERE d.snapshot_id=c.snapshot_id AND d.caseid=c.caseid)"""
    ).fetchone()[0]
    _qa_add(
        connection,
        source_extract_date,
        "selected_cases_without_any_drug_row",
        missing_drug,
        hard=True,
        passes=missing_drug == 0,
        detail="Detects a missing/mis-keyed DRUG extraction for a selected case version.",
    )
    missing_reaction = connection.execute(
        """SELECT COUNT(*) FROM case_master c WHERE NOT EXISTS(
             SELECT 1 FROM reaction_long r
             WHERE r.snapshot_id=c.snapshot_id AND r.caseid=c.caseid)"""
    ).fetchone()[0]
    _qa_add(
        connection,
        source_extract_date,
        "selected_cases_without_any_nonempty_reaction_row",
        missing_reaction,
        hard=True,
        passes=missing_reaction == 0,
        detail="Detects a missing/mis-keyed REAC extraction or an empty PT-only selected case.",
    )
    duplicates = connection.execute(
        "SELECT COUNT(*) FROM (SELECT snapshot_id,caseid,parent_drug_id,COUNT(*) n FROM case_drug_long GROUP BY 1,2,3 HAVING n>1)"
    ).fetchone()[0]
    _qa_add(connection, source_extract_date, "duplicate_case_parent_rows", duplicates, hard=True,
            passes=duplicates == 0, detail="Each role is represented once as a flag on one case-parent row.")
    ineligible_main_rows = connection.execute(
        "SELECT COUNT(*) FROM case_drug_long WHERE identity_primary_eligible<>1"
    ).fetchone()[0]
    _qa_add(
        connection,
        source_extract_date,
        "ineligible_identity_rows_in_primary_case_drug_layer",
        ineligible_main_rows,
        hard=True,
        passes=ineligible_main_rows == 0,
        detail=(
            "Ambiguous, partial and unmatched mappings remain only in the mapping/conflict "
            "layers and may not enter case_drug_long."
        ),
    )
    raw_drug_rows = connection.execute("SELECT COUNT(*) FROM drug_mapping_observation").fetchone()[0]
    aggregate_drug_rows = connection.execute("SELECT COUNT(*) FROM case_drug_long").fetchone()[0]
    eligible_aggregate_rows = connection.execute(
        "SELECT COUNT(*) FROM case_drug_long WHERE identity_primary_eligible=1"
    ).fetchone()[0]
    _qa_add(
        connection,
        source_extract_date,
        "drug_mapping_layer_reconciliation",
        int(raw_drug_rows),
        hard=False,
        passes=True,
        detail=(
            f"mapping_candidate_rows={raw_drug_rows}; case_parent_rows={aggregate_drug_rows}; "
            f"primary_eligible_case_parent_rows={eligible_aggregate_rows}"
        ),
    )
    count_violation = connection.execute(
        """SELECT COUNT(*) FROM parent_quarter_counts WHERE explicit8_case_count>drug_case_count
           OR severe10_case_count>drug_case_count OR broad47_case_count>drug_case_count"""
    ).fetchone()[0]
    _qa_add(connection, source_extract_date, "drug_event_numerator_exceeds_denominator", count_violation,
            hard=True, passes=count_violation == 0, detail="Every endpoint numerator is a distinct subset of drug cases.")
    pt_subset_violation = connection.execute(
        """SELECT COUNT(*) FROM reaction_long WHERE in_explicit8>in_broad47 OR in_severe10>in_broad47"""
    ).fetchone()[0]
    _qa_add(
        connection,
        source_extract_date,
        "reaction_termset_subset_flag_violations",
        pt_subset_violation,
        hard=True,
        passes=pt_subset_violation == 0,
        detail="Every explicit-8 and severe-10 PT row must also be a broad-47 PT row.",
    )
    case_event_mismatch = connection.execute(
        """
        WITH event_recompute AS (
          SELECT snapshot_id,caseid,MAX(in_explicit8) e8,MAX(in_severe10) s10,MAX(in_broad47) b47,
                 COUNT(DISTINCT CASE WHEN in_explicit8=1 THEN pt_normalized END) ne8,
                 COUNT(DISTINCT CASE WHEN in_severe10=1 THEN pt_normalized END) ns10,
                 COUNT(DISTINCT CASE WHEN in_broad47=1 THEN pt_normalized END) nb47
          FROM reaction_long GROUP BY snapshot_id,caseid)
        SELECT COUNT(*) FROM case_master c LEFT JOIN event_recompute r
          ON r.snapshot_id=c.snapshot_id AND r.caseid=c.caseid
        WHERE c.event_explicit8<>COALESCE(r.e8,0) OR c.event_severe10<>COALESCE(r.s10,0)
           OR c.event_broad47<>COALESCE(r.b47,0)
           OR c.distinct_explicit8_pt_count<>COALESCE(r.ne8,0)
           OR c.distinct_severe10_pt_count<>COALESCE(r.ns10,0)
           OR c.distinct_broad47_pt_count<>COALESCE(r.nb47,0)
        """
    ).fetchone()[0]
    _qa_add(
        connection,
        source_extract_date,
        "case_phenotype_recomputation_mismatches",
        case_event_mismatch,
        hard=True,
        passes=case_event_mismatch == 0,
        detail="Case flags and distinct PT counts are recomputed from reaction_long.",
    )
    panel_mismatch = 0
    denominator_mismatch = 0
    for country in COUNTRY_DEFINITIONS:
        csql = _country_sql(country)
        for role in ROLE_DEFINITIONS:
            rsql = _role_sql(role)
            stored = f"""
              SELECT snapshot_id,first_received_quarter,parent_drug_id,drug_case_count,
                     explicit8_case_count,severe10_case_count,broad47_case_count
              FROM parent_quarter_counts
              WHERE country_definition='{country}' AND role_definition='{role}'
            """
            recomputed = f"""
              SELECT d.snapshot_id,d.first_received_quarter,d.parent_drug_id,COUNT(*),
                     SUM(d.event_explicit8),SUM(d.event_severe10),SUM(d.event_broad47)
              FROM case_drug_long d JOIN case_master c
                ON c.snapshot_id=d.snapshot_id AND c.caseid=d.caseid
              WHERE c.{csql} AND d.{rsql} AND d.identity_primary_eligible=1
              GROUP BY d.snapshot_id,d.first_received_quarter,d.parent_drug_id
            """
            panel_mismatch += int(
                connection.execute(
                    f"SELECT COUNT(*) FROM ({stored} EXCEPT {recomputed})"
                ).fetchone()[0]
            )
            panel_mismatch += int(
                connection.execute(
                    f"SELECT COUNT(*) FROM ({recomputed} EXCEPT {stored})"
                ).fetchone()[0]
            )
        stored_denominator = f"""
          SELECT snapshot_id,first_received_quarter,distinct_case_count,
                 explicit8_case_count,severe10_case_count,broad47_case_count
          FROM system_quarter_denominators WHERE country_definition='{country}'
        """
        recomputed_denominator = f"""
          SELECT snapshot_id,first_received_quarter,COUNT(*),SUM(event_explicit8),
                 SUM(event_severe10),SUM(event_broad47)
          FROM case_master WHERE {csql}
          GROUP BY snapshot_id,first_received_quarter
        """
        denominator_mismatch += int(
            connection.execute(
                f"SELECT COUNT(*) FROM ({stored_denominator} EXCEPT {recomputed_denominator})"
            ).fetchone()[0]
        )
        denominator_mismatch += int(
            connection.execute(
                f"SELECT COUNT(*) FROM ({recomputed_denominator} EXCEPT {stored_denominator})"
            ).fetchone()[0]
        )
    _qa_add(
        connection,
        source_extract_date,
        "parent_quarter_panel_groupby_recomputation_mismatches",
        panel_mismatch,
        hard=True,
        passes=panel_mismatch == 0,
        detail="Every stored parent-quarter-role-country cell is recomputed from case_drug_long.",
    )
    _qa_add(
        connection,
        source_extract_date,
        "system_quarter_denominator_recomputation_mismatches",
        denominator_mismatch,
        hard=True,
        passes=denominator_mismatch == 0,
        detail="Every system-quarter case/event denominator is recomputed from case_master.",
    )
    role_violation = 0
    for country in COUNTRY_DEFINITIONS:
        csql = _country_sql(country)
        query = f"""
            SELECT SUM(CASE WHEN any_n<suspect_n OR suspect_n<ps_n THEN 1 ELSE 0 END) FROM (
              SELECT d.snapshot_id,d.first_received_quarter,d.parent_drug_id,
                SUM(CASE WHEN d.role_any=1 THEN 1 ELSE 0 END) any_n,
                SUM(CASE WHEN d.role_suspect=1 THEN 1 ELSE 0 END) suspect_n,
                SUM(CASE WHEN d.role_ps=1 THEN 1 ELSE 0 END) ps_n
              FROM case_drug_long d JOIN case_master c ON c.snapshot_id=d.snapshot_id AND c.caseid=d.caseid
              WHERE c.{csql} AND d.identity_primary_eligible=1 GROUP BY 1,2,3)
        """
        role_violation += int(connection.execute(query).fetchone()[0] or 0)
    _qa_add(connection, source_extract_date, "role_count_order_any_ge_suspect_ge_ps_violations", role_violation,
            hard=True, passes=role_violation == 0, detail="any >= PS+SS suspect >= PS in every parent-quarter-definition cell.")
    conflict_count = connection.execute(
        "SELECT COUNT(*) FROM conflict_exclusion WHERE conflict_type='same_caseid_caseversion_content_conflict'"
    ).fetchone()[0]
    _qa_add(connection, source_extract_date, "same_caseversion_content_conflicts_recorded", conflict_count,
            hard=False, passes=True, detail="Conflicts are retained and deterministic selection remains auditable.")
    hard_failures = connection.execute("SELECT COUNT(*) FROM qa WHERE hard_gate=1 AND status='FAIL'").fetchone()[0]
    _qa_add(connection, source_extract_date, "hard_gate_failure_count", hard_failures, hard=True,
            passes=hard_failures == 0, detail="A nonzero value blocks model-facing parent-quarter output.")
    connection.commit()
    return hard_failures == 0


BOOL_COLUMNS = {
    name for name in (
        "init_date_conflict in_new_case_period occr_country_missing reporter_country_missing explicit_ca_excluded "
        "country_main country_occr_only country_reporter_only event_explicit8 event_severe10 event_broad47 "
        "outcome_de outcome_lt outcome_ho outcome_ds outcome_ca outcome_ri outcome_ot any_serious_outcome "
        "in_explicit8 in_severe10 in_broad47 identity_primary_eligible single_parent_unambiguous "
        "combination_product_component salt_form nutritional_product endogenous_substance rescue_drug "
        "role_any role_ps role_ss role_suspect role_concomitant role_interacting role_unknown hard_gate"
    ).split()
}
INT_COLUMNS = {
    name for name in (
        "caseversion distinct_explicit8_pt_count distinct_severe10_pt_count distinct_broad47_pt_count "
        "candidate_parent_count component_count unmapped_component_count max_candidate_parent_count "
        "max_component_count max_unmapped_component_count coexposed_parent_count drug_case_count "
        "explicit8_case_count severe10_case_count broad47_case_count distinct_case_count "
        "distinct_reaction_pt_rows broad47_matched_pt_rows"
    ).split()
}
FLOAT_COLUMNS = {"broad47_pt_match_rate", "value_num"}


def _arrow_table(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> Any:
    pa, _ = _import_pyarrow()
    arrays: list[pa.Array] = []
    for index, column in enumerate(columns):
        values = [row[index] for row in rows]
        if column in BOOL_COLUMNS:
            arrays.append(pa.array([None if value is None else bool(value) for value in values], type=pa.bool_()))
        elif column in INT_COLUMNS:
            arrays.append(pa.array([None if value is None else int(value) for value in values], type=pa.int64()))
        elif column in FLOAT_COLUMNS:
            arrays.append(pa.array([None if value is None else float(value) for value in values], type=pa.float64()))
        else:
            arrays.append(pa.array([None if value is None else str(value) for value in values], type=pa.string()))
    return pa.Table.from_arrays(arrays, names=list(columns))


def query_to_parquet(connection: sqlite3.Connection, query: str, path: Path, *, chunk_size: int = 100_000) -> int:
    _, pq = _import_pyarrow()
    cursor = connection.execute(query)
    columns = [description[0] for description in cursor.description]
    path.parent.mkdir(parents=True, exist_ok=True)
    writer: pq.ParquetWriter | None = None
    total = 0
    try:
        while True:
            rows = cursor.fetchmany(chunk_size)
            if not rows:
                break
            table = _arrow_table(columns, rows)
            if writer is None:
                writer = pq.ParquetWriter(path, table.schema, compression="zstd")
            writer.write_table(table)
            total += len(rows)
        if writer is None:
            empty = _arrow_table(columns, [])
            writer = pq.ParquetWriter(path, empty.schema, compression="zstd")
    finally:
        if writer is not None:
            writer.close()
    return total


def metadata_projection(table: str, extra_columns: str) -> str:
    return f"""
      SELECT '{SCHEMA_VERSION}' schema_version,x.snapshot_id,c.source_extract_date,
             c.first_received_quarter,'{IDENTITY_MAPPING_VERSION}' identity_mapping_version,
             '{TERMSET_VERSION}' termset_version,{extra_columns}
      FROM {table} x JOIN case_master c ON c.snapshot_id=x.snapshot_id AND c.caseid=x.caseid
    """


def write_dictionary_outputs(
    output_dir: Path,
    source_extract_date: str,
    explicit: Iterable[str],
    severe: Iterable[str],
    broad: Iterable[str],
) -> None:
    pa, pq = _import_pyarrow()
    rows: list[dict[str, Any]] = []
    for term in sorted(set(broad)):
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "snapshot_id": "all",
                "source_extract_date": source_extract_date,
                "first_received_quarter": "",
                "identity_mapping_version": IDENTITY_MAPPING_VERSION,
                "termset_version": TERMSET_VERSION,
                "pt_normalized": term,
                "in_explicit8": term in explicit,
                "in_severe10": term in severe,
                "in_broad47": True,
                "normalization_rule": "Unicode NFKC + casefold + trim + collapse whitespace; exact match",
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), output_dir / "hepatic_termset_dictionary_v1.parquet", compression="zstd")
    snapshot_rows = [
        {
            "schema_version": SCHEMA_VERSION,
            "snapshot_id": spec.snapshot_id,
            "source_extract_date": source_extract_date,
            "first_received_quarter": "",
            "identity_mapping_version": IDENTITY_MAPPING_VERSION,
            "termset_version": TERMSET_VERSION,
            "snapshot_contract_version": SNAPSHOT_CONTRACT_VERSION,
            "information_cutoff": spec.cutoff_date,
            "new_case_start": spec.first_received_start,
            "new_case_end": spec.first_received_end,
            "version_rule": "max(caseversion,fda_dt,source_quarter,numeric primaryid)",
        }
        for spec in SNAPSHOTS
    ]
    pq.write_table(pa.Table.from_pylist(snapshot_rows), output_dir / "analysis_snapshot_contract_v1.parquet", compression="zstd")


def write_outputs(
    connection: sqlite3.Connection,
    output_dir: Path,
    source_extract_date: str,
    explicit: frozenset[str],
    severe: frozenset[str],
    broad: frozenset[str],
    hard_pass: bool,
) -> dict[str, int]:
    if output_dir.exists():
        raise FileExistsError(f"FAERS v2 output directory is immutable: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=".faers_cross_national_v2.tmp-", dir=output_dir.parent)
    )
    counts: dict[str, int] = {}
    try:
        counts["faers_reconstruction_qa"] = query_to_parquet(
            connection,
            "SELECT * FROM qa ORDER BY hard_gate DESC,status,metric",
            temporary / "faers_reconstruction_qa.parquet",
        )
        counts["reconstruction_exclusions_and_conflicts"] = query_to_parquet(
            connection,
            "SELECT * FROM conflict_exclusion ORDER BY conflict_type,snapshot_id,caseid",
            temporary / "reconstruction_exclusions_and_conflicts.parquet",
        )
        if not hard_pass:
            temporary.replace(output_dir)
            return counts
        write_dictionary_outputs(temporary, source_extract_date, explicit, severe, broad)
        table_queries = {
        "faers_case_version_index": "SELECT schema_version,snapshot_id,source_extract_date,first_received_quarter,identity_mapping_version,termset_version,information_cutoff,caseid,primaryid,caseversion,selected_source_quarter,selected_fda_dt,first_received_date,first_received_source,init_date_conflict,in_new_case_period,selected_demo_row_hash FROM version_index ORDER BY snapshot_id,caseid",
        "faers_case_master": "SELECT * FROM case_master ORDER BY snapshot_id,caseid",
        "faers_case_drug_long": "SELECT * FROM case_drug_long ORDER BY snapshot_id,caseid,parent_drug_id",
        "faers_case_reaction_long": metadata_projection("reaction_long", "x.primaryid,x.source_quarter,x.caseid,x.pt_raw,x.pt_normalized,x.drug_rec_act,x.in_explicit8,x.in_severe10,x.in_broad47") + " ORDER BY x.snapshot_id,x.caseid,x.pt_normalized",
        "faers_case_indication_long": metadata_projection("indication_long", "x.primaryid,x.source_quarter,x.caseid,x.drug_seq,x.indication_raw,x.indication_normalized") + " ORDER BY x.snapshot_id,x.caseid,x.drug_seq,x.indication_normalized",
        "faers_case_outcome_long": metadata_projection("outcome_long", "x.primaryid,x.source_quarter,x.caseid,x.outcome_code") + " ORDER BY x.snapshot_id,x.caseid,x.outcome_code",
        "faers_parent_quarter_counts": "SELECT * FROM parent_quarter_counts ORDER BY snapshot_id,first_received_quarter,country_definition,role_definition,parent_drug_id",
        "faers_system_quarter_denominators": "SELECT * FROM system_quarter_denominators ORDER BY snapshot_id,first_received_quarter,country_definition",
        }
        for name, query in table_queries.items():
            counts[name] = query_to_parquet(
                connection, query, temporary / f"{name}.parquet"
            )
        identity_query = f"""
      SELECT '{SCHEMA_VERSION}' schema_version,'all' snapshot_id,'{source_extract_date}' source_extract_date,
             '' first_received_quarter,'{IDENTITY_MAPPING_VERSION}' identity_mapping_version,
             '{TERMSET_VERSION}' termset_version,raw_drugname raw_product,raw_prod_ai raw_ingredient,
             normalized_component,mapping_method,mapping_status,parent_drug_id,candidate_parent_ids,
             candidate_parent_count,component_count,unmapped_component_count,identity_primary_eligible,
             single_parent_unambiguous,combination_product_component,salt_form,nutritional_product,
             endogenous_substance,rescue_drug,COUNT(*) source_row_count
      FROM drug_mapping_observation GROUP BY raw_drugname,raw_prod_ai,normalized_component,mapping_method,
             mapping_status,parent_drug_id,candidate_parent_ids,candidate_parent_count,component_count,
             unmapped_component_count,identity_primary_eligible,single_parent_unambiguous,
             combination_product_component,salt_form,nutritional_product,endogenous_substance,rescue_drug
      ORDER BY raw_product,raw_ingredient,parent_drug_id
        """
        counts["drug_parent_identity_bridge_v1"] = query_to_parquet(
            connection,
            identity_query,
            temporary / "drug_parent_identity_bridge_v1.parquet",
        )
        temporary.replace(output_dir)
        return counts
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


RESUME_REQUIRED_TABLES = frozenset(
    {
        "demo_observation",
        "version_index",
        "case_master",
        "reaction_long",
        "indication_long",
        "outcome_long",
        "rpsr_long",
        "therapy_long",
        "drug_mapping_observation",
        "case_drug_long",
        "parent_quarter_counts",
        "system_quarter_denominators",
        "conflict_exclusion",
        "qa",
    }
)
RESUME_NONEMPTY_CHILD_TABLES = (
    "reaction_long",
    "indication_long",
    "outcome_long",
    "rpsr_long",
    "therapy_long",
    "drug_mapping_observation",
)

SOURCE_CHILD_TABLES = RESUME_NONEMPTY_CHILD_TABLES


def _table_exists(connection: sqlite3.Connection, table: str) -> bool:
    return (
        connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        is not None
    )


def _ensure_child_scan_checkpoint_table(connection: sqlite3.Connection) -> bool:
    """Add the transactional checkpoint table to a pre-amendment stage.

    Returns ``True`` only when the table had to be created, which identifies a
    legacy stage whose committed prefix must be inferred conservatively.
    """
    existed = _table_exists(connection, "child_scan_checkpoint")
    if not existed:
        connection.execute(
            """
            CREATE TABLE child_scan_checkpoint (
                schema_version TEXT NOT NULL,
                source_quarter TEXT PRIMARY KEY
            )
            """
        )
        connection.commit()
    return not existed


def _legacy_child_coverage_by_quarter(
    connection: sqlite3.Connection,
) -> dict[str, tuple[int, int, int]]:
    """Compute mandatory coverage once for a checkpoint-free legacy stage."""
    coverage: dict[str, list[int]] = {
        str(row[0]): [int(row[1]), 0, 0]
        for row in connection.execute(
            """SELECT selected_source_quarter,COUNT(*)
               FROM case_master GROUP BY selected_source_quarter"""
        )
    }
    for index, table in ((1, "reaction_long"), (2, "drug_mapping_observation")):
        for row in connection.execute(
            f"""SELECT source_quarter,COUNT(*) FROM (
                    SELECT MIN(source_quarter) source_quarter FROM {table}
                    GROUP BY snapshot_id,caseid
                ) GROUP BY source_quarter"""
        ):
            quarter = str(row[0])
            coverage.setdefault(quarter, [0, 0, 0])[index] = int(row[1])
    return {quarter: tuple(values) for quarter, values in coverage.items()}


def _source_child_rows_by_quarter(
    connection: sqlite3.Connection,
) -> dict[str, int]:
    """Scan each source child table once; used only at a recovery boundary."""
    totals: dict[str, int] = defaultdict(int)
    for table in SOURCE_CHILD_TABLES:
        for row in connection.execute(
            f"SELECT source_quarter,COUNT(*) FROM {table} GROUP BY source_quarter"
        ):
            totals[str(row[0])] += int(row[1])
    for row in connection.execute(
        """SELECT source_quarter,COUNT(*) FROM conflict_exclusion
           WHERE conflict_type='selected_primaryid_child_caseid_mismatch'
              OR conflict_type GLOB 'drug_identity_*_or_partial'
           GROUP BY source_quarter"""
    ):
        totals[str(row[0])] += int(row[1])
    return dict(totals)


def _validate_resume_package_identity(
    connection: sqlite3.Connection, packages: Sequence[Package]
) -> list[Package]:
    ordered = sorted(packages, key=lambda package: quarter_ordinal(package.quarter))
    quarters = [package.quarter for package in ordered]
    if len(quarters) != len(set(quarters)):
        raise ValueError("resume package sequence contains duplicate quarters")
    if any(quarter_ordinal(value) > quarter_ordinal("2022Q4") for value in quarters):
        raise ValueError("resume package sequence contains a post-2022 package")
    staged_quarters = [
        str(row[0])
        for row in connection.execute(
            """SELECT source_quarter FROM demo_observation
               GROUP BY source_quarter ORDER BY MIN(source_quarter_ord)"""
        )
    ]
    if quarters != staged_quarters:
        raise ValueError(
            "resume package sequence differs from the DEMO-staged quarter sequence: "
            f"packages={quarters!r}; staged={staged_quarters!r}"
        )
    return ordered


def _resume_child_tail(
    connection: sqlite3.Connection,
    packages: Sequence[Package],
    resolver: IdentityResolver | None,
    explicit: frozenset[str],
    severe: frozenset[str],
    broad: frozenset[str],
) -> list[str]:
    """Backfill only an atomic, wholly absent suffix of child packages.

    New builds use a per-quarter checkpoint committed with the child rows.
    Legacy stages have no checkpoint, so a prefix is accepted only when every
    selected case in each prefix quarter has both mandatory REAC and DRUG
    coverage and every later quarter is completely empty across all source
    child tables.  Partial or non-prefix states are rejected instead of being
    silently combined with a fresh scan.
    """
    ordered = _validate_resume_package_identity(connection, packages)
    package_quarters = [package.quarter for package in ordered]
    _ensure_child_scan_checkpoint_table(connection)
    checkpoint_rows = list(
        connection.execute(
            "SELECT source_quarter FROM child_scan_checkpoint ORDER BY source_quarter"
        )
    )
    checkpoint_quarters = [str(row[0]) for row in checkpoint_rows]
    child_rows_by_quarter: dict[str, int] | None = None

    if checkpoint_quarters:
        expected_prefix = package_quarters[: len(checkpoint_quarters)]
        if checkpoint_quarters != expected_prefix:
            raise ValueError(
                "unsafe non-prefix child checkpoints in resume stage: "
                f"observed={checkpoint_quarters!r}; expected_prefix={expected_prefix!r}"
            )
    else:
        coverage = _legacy_child_coverage_by_quarter(connection)
        child_rows_by_quarter = _source_child_rows_by_quarter(connection)
        inferred_prefix: list[str] = []
        reached_absent_tail = False
        for quarter in package_quarters:
            selected, reaction, drug = coverage.get(quarter, (0, 0, 0))
            child_rows = child_rows_by_quarter.get(quarter, 0)
            complete = selected == reaction == drug
            if not reached_absent_tail and complete:
                inferred_prefix.append(quarter)
                continue
            reached_absent_tail = True
            if child_rows != 0:
                raise ValueError(
                    f"unsafe partial or non-prefix legacy child stage at {quarter}; "
                    f"selected={selected}, reaction_cases={reaction}, "
                    f"drug_cases={drug}, source_child_rows={child_rows}"
                )
        if inferred_prefix:
            connection.executemany(
                "INSERT INTO child_scan_checkpoint VALUES (?,?)",
                [
                    (SCHEMA_VERSION, quarter) for quarter in inferred_prefix
                ],
            )
            connection.commit()
        checkpoint_quarters = inferred_prefix

    first_missing = len(checkpoint_quarters)
    tail = ordered[first_missing:]
    tail_rows_by_quarter = (
        child_rows_by_quarter
        if child_rows_by_quarter is not None
        else (_source_child_rows_by_quarter(connection) if tail else {})
    )
    for package in tail:
        if tail_rows_by_quarter.get(package.quarter, 0) != 0:
            raise ValueError(
                f"unsafe partial child rows remain in uncheckpointed quarter {package.quarter}"
            )
    if tail:
        if resolver is None:
            raise ValueError(
                "resume stage has an unscanned child suffix; packages and identity resolver are required"
            )
        # Validate the entire suffix before inserting any recovery row.  The
        # initial DEMO staging validated these files once, but resume must not
        # assume they remained unchanged on disk.
        for package in tail:
            _validate_package(package)
        stage_selected_children(connection, tail, resolver, explicit, severe, broad)

    final_quarters = [
        str(row[0])
        for row in connection.execute(
            "SELECT source_quarter FROM child_scan_checkpoint ORDER BY source_quarter"
        )
    ]
    if final_quarters != package_quarters:
        raise AssertionError(
            f"child resume did not checkpoint every package: {final_quarters!r}"
        )
    return [package.quarter for package in tail]


def validate_resume_after_children_stage(
    connection: sqlite3.Connection, source_extract_date: str
) -> None:
    """Fail closed before touching any post-child derived table."""
    tables = {
        str(row[0])
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }
    missing = sorted(RESUME_REQUIRED_TABLES - tables)
    if missing:
        raise ValueError(f"resume stage is missing required tables: {missing}")
    for table in ("version_index", "case_master"):
        if connection.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is None:
            raise ValueError(f"resume stage has an empty required early/child table: {table}")
    bad_schema = connection.execute(
        "SELECT 1 FROM case_master WHERE schema_version<>? LIMIT 1",
        (SCHEMA_VERSION,),
    ).fetchone()
    if bad_schema is not None:
        raise ValueError("resume stage case_master schema version differs from this builder")
    bad_extract_date = connection.execute(
        "SELECT 1 FROM case_master WHERE source_extract_date<>? LIMIT 1",
        (source_extract_date,),
    ).fetchone()
    if bad_extract_date is not None:
        raise ValueError("resume source-extract date differs from the staged case metadata")
    snapshots = {
        str(row[0])
        for row in connection.execute("SELECT DISTINCT snapshot_id FROM case_master")
    }
    expected_snapshots = {spec.snapshot_id for spec in SNAPSHOTS}
    if snapshots != expected_snapshots:
        raise ValueError(
            f"resume stage snapshot set differs: observed={sorted(snapshots)}, "
            f"expected={sorted(expected_snapshots)}"
        )
    future = connection.execute(
        "SELECT 1 FROM version_index WHERE selected_source_quarter>'2022Q4' LIMIT 1"
    ).fetchone()
    if future is not None:
        raise ValueError("resume stage contains a post-2022 selected FAERS package")


def resume_faers_after_children(
    stage_database: Path,
    broad47: Iterable[str],
    *,
    source_extract_date: str,
    output_dir: Path | None = None,
    packages: Sequence[Package] | None = None,
    resolver: IdentityResolver | None = None,
) -> tuple[sqlite3.Connection, bool, dict[str, int]]:
    """Resume a complete child stage or safely backfill its absent suffix."""
    datetime.strptime(source_extract_date, "%Y-%m-%d")
    if not stage_database.exists():
        raise FileNotFoundError(f"resume stage database is absent: {stage_database}")
    if output_dir is not None and output_dir.exists():
        raise FileExistsError(f"FAERS v2 output directory is immutable: {output_dir}")
    if output_dir is not None:
        _import_pyarrow()  # fail before a potentially long post-child rebuild
    explicit, severe, broad = validate_termsets(broad47)
    connection = _connect(stage_database)
    try:
        validate_resume_after_children_stage(connection, source_extract_date)
        if packages is not None:
            _resume_child_tail(
                connection, packages, resolver, explicit, severe, broad
            )
        else:
            missing_drug_or_reaction = connection.execute(
                """SELECT 1 FROM case_master c WHERE
                     NOT EXISTS(SELECT 1 FROM reaction_long r
                                WHERE r.snapshot_id=c.snapshot_id AND r.caseid=c.caseid)
                     OR NOT EXISTS(SELECT 1 FROM drug_mapping_observation d
                                   WHERE d.snapshot_id=c.snapshot_id AND d.caseid=c.caseid)
                   LIMIT 1"""
            ).fetchone()
            if missing_drug_or_reaction is not None:
                raise ValueError(
                    "resume stage has missing mandatory child coverage; "
                    "packages and identity resolver are required for safe suffix recovery"
                )
        update_case_context(connection)
        materialize_case_drugs(connection)
        materialize_quarter_counts(connection)
        hard_pass = run_qa(
            connection, SNAPSHOTS, source_extract_date, explicit, severe, broad
        )
        outputs: dict[str, int] = {}
        if output_dir is not None:
            outputs = write_outputs(
                connection,
                output_dir,
                source_extract_date,
                explicit,
                severe,
                broad,
                hard_pass,
            )
        return connection, hard_pass, outputs
    except BaseException:
        connection.close()
        raise


def build_faers(
    packages: Sequence[Package],
    resolver: IdentityResolver,
    broad47: Iterable[str],
    *,
    source_extract_date: str,
    output_dir: Path | None = None,
    stage_database: Path | None = None,
) -> tuple[sqlite3.Connection, bool, dict[str, int]]:
    """Run D0/D1 reconstruction.  Caller owns the returned connection."""
    datetime.strptime(source_extract_date, "%Y-%m-%d")
    if any(quarter_ordinal(package.quarter) > quarter_ordinal("2022Q4") for package in packages):
        raise ValueError("this D0/D1 builder refuses to open 2023--2025 packages")
    if output_dir is not None and output_dir.exists():
        raise FileExistsError(f"FAERS v2 output directory is immutable: {output_dir}")
    if output_dir is not None:
        _import_pyarrow()  # fail before any raw-package reconstruction work
    explicit, severe, broad = validate_termsets(broad47)
    if stage_database is None:
        handle = tempfile.NamedTemporaryFile(prefix="faers_cross_national_v2_", suffix=".sqlite", delete=False)
        handle.close()
        stage_database = Path(handle.name)
    connection = _connect(stage_database)
    try:
        initialize_stage(connection)
        stage_demographics(connection, packages)
        build_version_indexes(connection, SNAPSHOTS, source_extract_date)
        materialize_case_master(connection)
        stage_selected_children(connection, packages, resolver, explicit, severe, broad)
        update_case_context(connection)
        materialize_case_drugs(connection)
        materialize_quarter_counts(connection)
        hard_pass = run_qa(
            connection, SNAPSHOTS, source_extract_date, explicit, severe, broad
        )
        outputs: dict[str, int] = {}
        if output_dir is not None:
            outputs = write_outputs(
                connection,
                output_dir,
                source_extract_date,
                explicit,
                severe,
                broad,
                hard_pass,
            )
        return connection, hard_pass, outputs
    except BaseException:
        connection.close()
        raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--identity-bridge", type=Path, default=DEFAULT_IDENTITY)
    parser.add_argument("--broad47-source", type=Path, default=DEFAULT_BROAD47_SOURCE)
    parser.add_argument("--source-extract-date", required=True, help="YYYY-MM-DD provenance date")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--stage-database", type=Path)
    parser.add_argument(
        "--resume-after-children",
        action="store_true",
        help=(
            "Reuse an existing D0/D1 stage, safely backfill an absent child-package "
            "suffix when needed, then rebuild context, counts, QA and outputs."
        ),
    )
    parser.add_argument("--allow-incomplete-quarter-sequence", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.resume_after_children and args.stage_database is None:
        parser.error("--resume-after-children requires --stage-database")
    if args.resume_after_children and args.allow_incomplete_quarter_sequence:
        parser.error("--allow-incomplete-quarter-sequence is invalid in resume mode")
    return args


def validate_config(path: Path) -> None:
    config = json.loads(path.read_text(encoding="utf-8"))
    gates = config.get("data_gates", {})
    if gates.get("case_period_assignment") != (
        "caseid-level first received quarter; anchor to the earliest source package in which the case is visible, then within that package prefer valid init_fda_dt, earliest valid fda_dt, and source-quarter fallback"
    ):
        raise ValueError("measurement-validity config case assignment drifted")
    if gates.get("first_received_anchor") != FIRST_RECEIVED_ANCHOR:
        raise ValueError(
            "measurement-validity config must explicitly freeze "
            f"first_received_anchor={FIRST_RECEIVED_ANCHOR!r}"
        )
    if gates.get("future_version_may_move_case") is not False:
        raise ValueError("future case versions must not move first-received assignment")
    if gates.get("us_country_primary") != "occr_country when present else reporter_country; exclude if either is CA":
        raise ValueError("measurement-validity config country rule drifted")
    if gates.get("us_suspect_primary") != ["PS", "SS"]:
        raise ValueError("measurement-validity config suspect-role rule drifted")
    outcomes = config.get("outcomes", {})
    if frozenset(map(normalize_term, outcomes.get("primary_explicit_injury_terms", []))) != EXPLICIT8:
        raise ValueError("configured explicit-8 terms drifted")
    if frozenset(map(normalize_term, outcomes.get("secondary_acute_severe_terms", []))) != SEVERE10:
        raise ValueError("configured severe-10 terms drifted")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    validate_config(args.config)
    broad = load_broad47(args.broad47_source)
    if args.resume_after_children:
        packages = load_packages(args.manifest, require_complete=True)
        resolver = IdentityResolver.from_path(args.identity_bridge)
        connection, hard_pass, outputs = resume_faers_after_children(
            args.stage_database,
            broad,
            source_extract_date=args.source_extract_date,
            output_dir=args.output_dir,
            packages=packages,
            resolver=resolver,
        )
        maximum_package_opened = "2022Q4_resume_stage_verified_or_suffix_backfilled"
    else:
        packages = load_packages(
            args.manifest,
            require_complete=not args.allow_incomplete_quarter_sequence,
        )
        resolver = IdentityResolver.from_path(args.identity_bridge)
        connection, hard_pass, outputs = build_faers(
            packages,
            resolver,
            broad,
            source_extract_date=args.source_extract_date,
            output_dir=args.output_dir,
            stage_database=args.stage_database,
        )
        maximum_package_opened = max(
            packages, key=lambda package: quarter_ordinal(package.quarter)
        ).quarter
    try:
        result = {
            "status": "PASS_MODEL_FACING_FAERS_OUTPUTS_WRITTEN" if hard_pass else "FAIL_QA_CONFLICTS_ONLY",
            "schema_version": SCHEMA_VERSION,
            "snapshots": [spec.snapshot_id for spec in SNAPSHOTS],
            "maximum_package_opened": maximum_package_opened,
            "outputs": outputs,
        }
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    finally:
        connection.close()
    return 0 if hard_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
