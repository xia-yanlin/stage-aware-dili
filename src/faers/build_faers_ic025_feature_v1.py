#!/usr/bin/env python3
"""Build the frozen, result-blind pre-2016 FAERS 47-PT IC025 feature.

Formal execution is dependency-first and fail closed.  The completed
normalization manifest/RUN_COMPLETE pair, completed 479-row identity bridge,
frozen maturity lock, and exact publisher JATS artifact are all authenticated
before the normalized SQLite database is opened.  The only runtime SQLite
reads are the latest-case background, all-PS presence, raw normalized REAC PT,
and already-normalized target PS mappings required by the frozen protocol.

The publisher terms exist only in memory.  No term text, case/report identity,
revision outcome, SrLC content, structure score, safe89 field, threshold, or
selected signal is written or read by this builder.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import sqlite3
import tempfile
from typing import Any, Iterable, Mapping, Sequence
import unicodedata
import xml.etree.ElementTree as ET

import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/faers_ic025_feature.json"
CANONICAL_TEST = ROOT / "tests/test_faers_ic025_feature_v1.py"
PROCESSING_VERSION = "1.0.0"

FEATURE_NAME = "faers_ic025_2004q1_2015q4_ps_only"
PHENOTYPE_NAME = "source_locked_published_47pt_severe_hepatic_reporting_proxy"
IDENTITY_SEMANTICS = "structure_parent_proxy_not_regulatory_active_moiety"
MATURITY_LOCK_SHA256 = "af10a9cb4d96710cd867f8f98ef43cc292634b1b86bd06e5e0903d0c5482fc5c"
PUBLISHER_JATS_SHA256 = "10e7f5e3ec21491b55fd070f92ec8bf14be78e11a0dd3d29e141e2a49c56319e"
TERMSET_SHA256 = "591271565924f5ea5454ffb00c6478d7506db5bb52fae754ca0b0d81974c496d"

BRIDGE_COLUMNS = [
    "parent_structure_id",
    "target_parent_id",
    "analysis_active_moiety_id",
    "old_label_stratum",
]
FEATURE_COLUMNS = [
    "analysis_active_moiety_id",
    FEATURE_NAME,
    "target_total_ps_reports",
]
AUDIT_COLUMNS = [
    "analysis_active_moiety_id",
    "a",
    "b",
    "c",
    "d",
    "N",
    "target_total_ps_reports",
    "gamma",
    "expected_ic",
    "variance_ic",
    "ic025",
]

# Exact schemas produced by build_faers_history_evidence.py v1.1.0.  Rejecting
# extra columns on the four readable tables prevents a tampered database from
# smuggling an outcome, risk, or other forbidden field into the feature stage.
SQLITE_TABLE_SCHEMAS: dict[str, list[tuple[str, str]]] = {
    "latest_cases": [
        ("case_id", "TEXT"),
        ("report_id", "TEXT"),
        ("source_schema", "TEXT"),
        ("case_version", "INTEGER"),
        ("report_number", "INTEGER"),
        ("fda_dt", "TEXT"),
        ("source_quarter", "TEXT"),
        ("source_ordinal", "INTEGER"),
        ("period_end", "TEXT"),
    ],
    "ps_report_presence": [
        ("source_quarter", "TEXT"),
        ("report_id", "TEXT"),
    ],
    "reactions": [
        ("source_quarter", "TEXT"),
        ("report_id", "TEXT"),
        ("pt", "TEXT"),
    ],
    "target_drugs": [
        ("source_quarter", "TEXT"),
        ("report_id", "TEXT"),
        ("drug_seq", "TEXT"),
        ("raw_drugname", "TEXT"),
        ("raw_prod_ai", "TEXT"),
        ("normalized_identity", "TEXT"),
        ("mapping_status", "TEXT"),
        ("mapping_method", "TEXT"),
        ("target_parent_id", "TEXT"),
        ("analysis_active_moiety_id", "TEXT"),
        ("identity_semantics", "TEXT"),
        ("target_ltkb_ids", "TEXT"),
        ("candidate_parent_count", "INTEGER"),
        ("component_count", "INTEGER"),
        ("unmapped_component_count", "INTEGER"),
        ("primary_ic_eligible", "INTEGER"),
    ],
}

RUNTIME_READ_COLUMNS: dict[str, set[str]] = {
    "latest_cases": {"case_id", "source_quarter", "report_id"},
    "ps_report_presence": {"source_quarter", "report_id"},
    "reactions": {"source_quarter", "report_id", "pt"},
    "target_drugs": {
        "source_quarter",
        "report_id",
        "target_parent_id",
        "analysis_active_moiety_id",
        "candidate_parent_count",
        "component_count",
        "unmapped_component_count",
        "primary_ic_eligible",
    },
}


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def path_label(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(resolved).replace("\\", "/")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    return sha256_bytes(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    )


def file_record(
    path: Path, *, label: str | None = None, rows: int | None = None
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "path": label if label is not None else path_label(path),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }
    if rows is not None:
        record["rows"] = int(rows)
    return record


def read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"missing {label}: {path}") from None
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"stale atomic JSON temporary file: {temporary}")
    with temporary.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def require_exact(observed: Any, expected: Any, label: str) -> None:
    if observed != expected:
        raise ValueError(f"{label} drift")


def verify_self_hash(value: Mapping[str, Any], field: str, label: str) -> str:
    observed = str(value.get(field, ""))
    unsigned = dict(value)
    unsigned.pop(field, None)
    expected = canonical_json_sha256(unsigned)
    if not observed or observed != expected:
        raise ValueError(f"invalid {label} {field}")
    return observed


def verify_bound_file(
    record: Mapping[str, Any],
    label: str,
    *,
    expected_path: Path | None = None,
) -> Path:
    if not isinstance(record, Mapping):
        raise ValueError(f"{label} binding must be an object")
    path = resolve_path(str(record.get("path", "")))
    if expected_path is not None and path.resolve() != expected_path.resolve():
        raise ValueError(f"{label} path drift")
    if not path.is_file():
        raise FileNotFoundError(f"missing bound {label}: {path}")
    if int(record.get("bytes", -1)) != int(path.stat().st_size):
        raise ValueError(f"{label} byte-length drift")
    if str(record.get("sha256", "")) != sha256_file(path):
        raise ValueError(f"{label} SHA-256 drift")
    return path


def normalize_match_text(value: Any) -> str:
    """Apply the exact source-locked term/PT normalization."""

    text = unicodedata.normalize("NFKC", str(value or ""))
    text = "".join(
        character
        for character in text
        if unicodedata.category(character) != "Cf"
    )
    return re.sub(r"\s+", " ", text, flags=re.UNICODE).strip().casefold()


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def direct_children(element: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in list(element) if local_name(child.tag) == name]


def single(values: Sequence[Any], label: str) -> Any:
    if len(values) != 1:
        raise ValueError(f"expected exactly one {label}, found {len(values)}")
    return values[0]


def normalized_cell_text(element: ET.Element) -> str:
    return normalize_match_text("".join(element.itertext()))


def extract_frozen_terms(
    source_path: Path, contract: Mapping[str, Any]
) -> tuple[frozenset[str], dict[str, Any]]:
    """Authenticate JATS T1 and return terms only in volatile memory."""

    try:
        payload = source_path.read_bytes()
    except FileNotFoundError:
        raise FileNotFoundError(f"missing publisher JATS artifact: {source_path}") from None
    if len(payload) != int(contract["bytes"]):
        raise ValueError("publisher JATS byte-length drift")
    observed_hash = sha256_bytes(payload)
    if observed_hash != str(contract["sha256"]):
        raise ValueError("publisher JATS SHA-256 drift")
    lowered = payload.lower()
    if b"<!entity" in lowered:
        raise ValueError("publisher JATS with entity declarations is rejected")
    if b"xinclude" in lowered or b"xi:include" in lowered:
        raise ValueError("publisher JATS with XInclude is rejected")
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as error:
        raise ValueError("publisher JATS is not well formed") from error
    if local_name(root.tag) != "article":
        raise ValueError("publisher JATS root is not article")

    doi_nodes = [
        node
        for node in root.iter()
        if local_name(node.tag) == "article-id"
        and node.attrib.get("pub-id-type") == "doi"
    ]
    observed_doi = normalized_cell_text(single(doi_nodes, "JATS DOI node"))
    if observed_doi != normalize_match_text(contract["doi"]):
        raise ValueError("publisher JATS DOI drift")
    license_values = [
        normalized_cell_text(node).rstrip("/")
        for node in root.iter()
        if local_name(node.tag) == "license_ref"
    ]
    expected_license = normalize_match_text(contract["required_license_ref"]).rstrip("/")
    if license_values.count(expected_license) != 1:
        raise ValueError("required single publisher license_ref is absent or duplicated")

    table_wraps = [
        node
        for node in root.iter()
        if local_name(node.tag) == "table-wrap"
        and node.attrib.get("id") == str(contract["table_wrap_id"])
    ]
    table_wrap = single(table_wraps, "frozen JATS table-wrap")
    table = single(direct_children(table_wrap, "table"), "direct frozen table")
    thead = single(direct_children(table, "thead"), "frozen table thead")
    header_row = single(direct_children(thead, "tr"), "frozen header row")
    headers = [
        normalize_match_text("".join(cell.itertext()))
        for cell in direct_children(header_row, "th")
    ]
    expected_headers = [
        normalize_match_text(value) for value in contract["required_header_cells"]
    ]
    if headers != expected_headers:
        raise ValueError("publisher JATS frozen-table header drift")

    tbody = single(direct_children(table, "tbody"), "frozen table tbody")
    rows = direct_children(tbody, "tr")
    if len(rows) != int(contract["expected_body_rows"]):
        raise ValueError("publisher JATS frozen-table row-count drift")
    extracted: list[tuple[int, str]] = []
    empty_pairs: list[tuple[int, int]] = []
    for row_index, row in enumerate(rows):
        cells = direct_children(row, "td")
        if len(cells) != int(contract["expected_cells_per_row"]):
            raise ValueError("publisher JATS frozen-table cell-count drift")
        values = [normalize_match_text("".join(cell.itertext())) for cell in cells]
        for pair_index in (0, 1):
            identifier = values[2 * pair_index]
            term = values[2 * pair_index + 1]
            if not identifier and not term:
                empty_pairs.append((row_index, pair_index))
                continue
            if not identifier or not term:
                raise ValueError("publisher JATS contains a half-empty ID/term pair")
            if not identifier.isascii() or not identifier.isdigit():
                raise ValueError("publisher JATS contains a non-integer published ID")
            extracted.append((int(identifier), term))
    if empty_pairs != [(len(rows) - 1, 1)]:
        raise ValueError("publisher JATS empty-pair location drift")
    expected_count = int(contract["expected_term_count"])
    if len(extracted) != expected_count:
        raise ValueError("publisher JATS term-count drift")
    identifiers = [identifier for identifier, _ in extracted]
    if identifiers != list(range(1, expected_count + 1)):
        raise ValueError("publisher JATS published IDs are not exact continuous order")
    terms = [term for _, term in extracted]
    if any(not term for term in terms) or len(terms) != len(set(terms)):
        raise ValueError("publisher JATS normalized terms are empty or duplicated")
    digest_payload = "".join(
        f"{identifier}\t{term}\n" for identifier, term in extracted
    ).encode("utf-8")
    observed_termset_digest = sha256_bytes(digest_payload)
    if observed_termset_digest != str(contract["expected_termset_sha256"]):
        raise ValueError("publisher JATS normalized term-set digest drift")
    summary = {
        "artifact_bytes": len(payload),
        "artifact_sha256": observed_hash,
        "doi": str(contract["doi"]),
        "license_ref": str(contract["required_license_ref"]),
        "table_wrap_id": str(contract["table_wrap_id"]),
        "normalized_term_count": len(terms),
        "normalized_term_unique_count": len(set(terms)),
        "normalized_termset_sha256": observed_termset_digest,
        "term_text_emitted": False,
        "validation": "PASS_EXACT_SOURCE_AND_STRUCTURE",
    }
    return frozenset(terms), summary


def bcpnn_ic025(
    a: int,
    b: int,
    c: int,
    d: int,
    *,
    alpha1: float = 1.0,
    beta1: float = 1.0,
    alpha: float = 2.0,
    beta: float = 2.0,
    gamma11: float = 1.0,
) -> dict[str, float]:
    counts = (a, b, c, d)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in counts):
        raise TypeError("BCPNN cell counts must be integers")
    if any(value < 0 for value in counts):
        raise ValueError("BCPNN cell counts must be nonnegative")
    n = a + b + c + d
    if n <= 0:
        raise ValueError("BCPNN table must contain at least one case")
    priors = (alpha1, beta1, alpha, beta, gamma11)
    if any(not math.isfinite(value) or value <= 0 for value in priors):
        raise ValueError("BCPNN priors must be finite and positive")
    gamma = gamma11 * (n + alpha) * (n + beta) / (
        (a + b + alpha1) * (a + c + beta1)
    )
    expected_ic = math.log2(
        ((a + gamma11) * (n + alpha) * (n + beta))
        / ((n + gamma) * (a + b + alpha1) * (a + c + beta1))
    )
    variance_ic = (1.0 / math.log(2.0) ** 2) * (
        (n - a + gamma - gamma11) / ((a + gamma11) * (1.0 + n + gamma))
        + (n - (a + b) + alpha - alpha1)
        / ((a + b + alpha1) * (1.0 + n + alpha))
        + (n - (a + c) + beta - beta1)
        / ((a + c + beta1) * (1.0 + n + beta))
    )
    if variance_ic < 0 or not math.isfinite(variance_ic):
        raise ArithmeticError("BCPNN variance is invalid")
    ic025 = expected_ic - 2.0 * math.sqrt(variance_ic)
    values = (gamma, expected_ic, variance_ic, ic025)
    if not all(math.isfinite(value) for value in values):
        raise ArithmeticError("BCPNN output is non-finite")
    return {
        "gamma": gamma,
        "expected_ic": expected_ic,
        "variance_ic": variance_ic,
        "ic025": ic025,
    }


def validate_config(config: Mapping[str, Any], *, production: bool = True) -> None:
    require_exact(config.get("protocol_id"), "faers_ic025_feature_v1", "protocol_id")
    require_exact(config.get("protocol_version"), "1.0.0", "protocol_version")
    require_exact(
        config.get("status"),
        "result_blind_prespecified_47pt_ic025_feature_release_candidate",
        "config status",
    )
    blinding = config["result_blinding"]
    require_exact(blinding.get("outcome_blind"), True, "outcome blinding")
    require_exact(blinding.get("threshold_search_forbidden"), True, "threshold-search guard")
    require_exact(blinding.get("quarter_selection_forbidden"), True, "quarter-selection guard")
    phenotype = config["phenotype"]
    require_exact(phenotype.get("canonical_name"), PHENOTYPE_NAME, "phenotype name")
    require_exact(phenotype.get("match"), "exact equality only", "phenotype match")
    require_exact(phenotype.get("term_text_persistence_forbidden"), True, "term persistence guard")
    score = config["score"]
    require_exact(score.get("name"), FEATURE_NAME, "feature name")
    require_exact(
        score.get("prior_constants"),
        {"alpha1": 1.0, "beta1": 1.0, "alpha": 2.0, "beta": 2.0, "gamma11": 1.0},
        "BCPNN priors",
    )
    require_exact(score.get("thresholding"), False, "thresholding flag")
    require_exact(score.get("signal_selection"), False, "signal-selection flag")

    expected_schema_config = {
        table: [name for name, _ in columns]
        for table, columns in SQLITE_TABLE_SCHEMAS.items()
    }
    require_exact(
        config["sqlite_read_contract"]["allowed_tables_and_columns"],
        expected_schema_config,
        "SQLite table/schema allowlist",
    )
    expected_runtime = {
        table: sorted(columns) for table, columns in RUNTIME_READ_COLUMNS.items()
    }
    observed_runtime = {
        table: sorted(columns)
        for table, columns in config["sqlite_read_contract"]["runtime_selected_columns"].items()
    }
    require_exact(observed_runtime, expected_runtime, "SQLite runtime column allowlist")

    bridge = config["dependencies"]["formal_identity_bridge"]
    require_exact(bridge.get("expected_rows"), 479, "bridge row count")
    require_exact(bridge.get("bridge_columns"), BRIDGE_COLUMNS, "bridge schema")
    require_exact(
        bridge.get("required_status"),
        "IDENTITY_BRIDGE_COMPLETE_FEATURES_STILL_BLOCKED",
        "bridge status",
    )
    normalization = config["dependencies"]["formal_normalization"]
    require_exact(normalization.get("required_status"), "RAW_NORMALIZATION_COMPLETE", "normalization status")
    require_exact(
        normalization.get("required_reaction_endpoint_status"),
        "RAW_PT_ONLY_ENDPOINT_BLOCKED",
        "normalization reaction status",
    )
    outputs = config["outputs"]
    require_exact(outputs.get("required_status"), "FAERS_IC025_FEATURE_COMPLETE_RESULT_BLIND", "output status")
    require_exact(outputs.get("single_canonical_run"), True, "single-run guard")
    require_exact(outputs.get("atomic_directory_commit"), True, "atomic-commit guard")

    if production:
        maturity = config["dependencies"]["maturity_protocol_lock"]
        publisher = config["dependencies"]["publisher_jats"]
        require_exact(maturity.get("sha256"), MATURITY_LOCK_SHA256, "maturity lock SHA-256")
        require_exact(publisher.get("sha256"), PUBLISHER_JATS_SHA256, "publisher JATS SHA-256")
        require_exact(publisher.get("expected_termset_sha256"), TERMSET_SHA256, "term-set digest")
        require_exact(publisher.get("expected_term_count"), 47, "term count")
        require_exact(
            normalization.get("canonical_run_root"),
            "work/faers_history_evidence/runs/faers_history_evidence_v1",
            "normalization root",
        )
        require_exact(
            bridge.get("canonical_run_root"),
            "work/faers_identity_bridge/runs/faers_identity_bridge_v1",
            "bridge root",
        )
        require_exact(
            outputs.get("canonical_run_root"),
            "work/faers_ic025_feature/runs/faers_ic025_feature_v1",
            "feature output root",
        )


def load_config(path: Path = DEFAULT_CONFIG, *, production: bool = True) -> dict[str, Any]:
    config = read_json(path, "FAERS IC025 feature config")
    validate_config(config, production=production)
    return config


def verify_maturity_lock(config: Mapping[str, Any]) -> tuple[Path, dict[str, Any]]:
    contract = config["dependencies"]["maturity_protocol_lock"]
    path = resolve_path(contract["path"])
    if not path.is_file():
        raise FileNotFoundError(f"missing maturity protocol lock: {path}")
    if int(path.stat().st_size) != int(contract["bytes"]):
        raise ValueError("maturity protocol lock byte-length drift")
    if sha256_file(path) != str(contract["sha256"]):
        raise ValueError("maturity protocol lock SHA-256 drift")
    lock = read_json(path, "maturity protocol lock")
    payload_hash = verify_self_hash(lock, str(contract["self_hash_field"]), "maturity protocol lock")
    require_exact(payload_hash, contract["required_payload_sha256"], "maturity lock payload")
    require_exact(lock.get("status"), contract["required_status"], "maturity lock status")
    require_exact(lock.get("protocol_id"), contract["required_protocol_id"], "maturity protocol ID")
    require_exact(lock.get("outcome_blind"), True, "maturity lock blinding")
    source_validation = lock["phenotype"]["source_validation"]
    publisher = config["dependencies"]["publisher_jats"]
    require_exact(source_validation.get("artifact_sha256"), publisher["sha256"], "maturity/JATS hash")
    require_exact(source_validation.get("normalized_termset_sha256"), publisher["expected_termset_sha256"], "maturity term-set digest")
    require_exact(source_validation.get("normalized_term_count"), publisher["expected_term_count"], "maturity term count")
    require_exact(source_validation.get("term_text_emitted"), False, "maturity term emission")
    return path, lock


def _verify_manifest_file_binding(
    complete: Mapping[str, Any], manifest_path: Path, payload_hash: str, label: str
) -> None:
    verify_bound_file(
        complete.get("output_manifest", {}),
        f"{label} output manifest",
        expected_path=manifest_path,
    )
    require_exact(complete.get("manifest_payload_sha256"), payload_hash, f"{label} manifest payload binding")


def verify_normalization_dependency(
    config: Mapping[str, Any]
) -> tuple[Path, Path, Path, dict[str, Any], dict[str, Any]]:
    """Verify completion metadata before hashing/opening the SQLite output."""

    contract = config["dependencies"]["formal_normalization"]
    root = resolve_path(contract["canonical_run_root"])
    manifest_path = root / contract["output_manifest"]
    complete_path = root / contract["run_complete"]
    # These reads intentionally precede any SQLite path resolution or hashing.
    manifest = read_json(manifest_path, "formal normalization output_manifest")
    complete = read_json(complete_path, "formal normalization RUN_COMPLETE")
    payload_hash = verify_self_hash(manifest, "manifest_payload_sha256", "normalization manifest")
    require_exact(manifest.get("status"), contract["required_status"], "normalization manifest status")
    require_exact(manifest.get("protocol_id"), contract["required_protocol_id"], "normalization protocol")
    require_exact(manifest.get("processing_version"), contract["required_processing_version"], "normalization version")
    require_exact(manifest.get("outcome_blind"), contract["require_outcome_blind"], "normalization blinding")
    release = manifest.get("normalization_release", {})
    require_exact(release.get("formal_normalization_authorized"), True, "formal normalization authorization")
    require_exact(
        release.get("feature_build_authorized"),
        contract["require_upstream_feature_build_authorized"],
        "upstream normalization feature authorization",
    )
    require_exact(complete.get("status"), contract["required_status"], "normalization RUN_COMPLETE status")
    require_exact(complete.get("protocol_id"), contract["required_protocol_id"], "normalization RUN_COMPLETE protocol")
    require_exact(complete.get("outcome_blind"), True, "normalization RUN_COMPLETE blinding")
    require_exact(
        complete.get("reaction_endpoint_status"),
        contract["required_reaction_endpoint_status"],
        "normalization endpoint block",
    )
    _verify_manifest_file_binding(complete, manifest_path, payload_hash, "normalization")
    sqlite_path = root / contract["sqlite_filename"]
    sqlite_record = manifest.get("outputs", {}).get(contract["sqlite_output_key"], {})
    verify_bound_file(sqlite_record, "normalized SQLite", expected_path=sqlite_path)
    return manifest_path, complete_path, sqlite_path, manifest, complete


def verify_bridge_dependency(
    config: Mapping[str, Any],
    *,
    normalization_manifest_path: Path,
    normalization_manifest: Mapping[str, Any],
) -> tuple[Path, Path, Path, dict[str, Any], dict[str, Any]]:
    contract = config["dependencies"]["formal_identity_bridge"]
    root = resolve_path(contract["canonical_run_root"])
    manifest_path = root / contract["output_manifest"]
    complete_path = root / contract["run_complete"]
    manifest = read_json(manifest_path, "formal identity bridge output_manifest")
    complete = read_json(complete_path, "formal identity bridge RUN_COMPLETE")
    payload_hash = verify_self_hash(manifest, "manifest_payload_sha256", "identity bridge manifest")
    require_exact(manifest.get("status"), contract["required_status"], "identity bridge status")
    require_exact(manifest.get("bridge_id"), contract["required_bridge_id"], "identity bridge ID")
    require_exact(manifest.get("outcome_blind"), contract["require_outcome_blind"], "identity bridge blinding")
    require_exact(
        manifest.get("feature_build_authorized"),
        contract["require_upstream_feature_build_authorized"],
        "upstream bridge feature authorization",
    )
    require_exact(complete.get("status"), contract["required_status"], "identity bridge RUN_COMPLETE status")
    require_exact(complete.get("bridge_id"), contract["required_bridge_id"], "identity bridge RUN_COMPLETE ID")
    require_exact(complete.get("outcome_blind"), True, "identity bridge RUN_COMPLETE blinding")
    require_exact(complete.get("feature_build_authorized"), False, "identity bridge RUN_COMPLETE feature authorization")
    verify_self_hash(complete, "run_complete_payload_sha256", "identity bridge RUN_COMPLETE")
    _verify_manifest_file_binding(complete, manifest_path, payload_hash, "identity bridge")

    normalization_binding = manifest.get("bindings", {}).get("normalization_output_manifest", {})
    verify_bound_file(
        normalization_binding,
        "bridge-bound normalization manifest",
        expected_path=normalization_manifest_path,
    )
    require_exact(
        manifest.get("bindings", {}).get("normalization_manifest_payload_sha256"),
        normalization_manifest.get("manifest_payload_sha256"),
        "bridge/normalization payload binding",
    )
    bridge_path = root / contract["bridge_filename"]
    bridge_record = manifest.get("outputs", {}).get(contract["bridge_output_key"], {})
    verify_bound_file(bridge_record, "identity bridge table", expected_path=bridge_path)
    if int(bridge_record.get("rows", -1)) != int(contract["expected_rows"]):
        raise ValueError("identity bridge manifest row-count drift")
    return manifest_path, complete_path, bridge_path, manifest, complete


def verify_formal_dependencies(
    config: Mapping[str, Any], *, production: bool = True
) -> dict[str, Any]:
    validate_config(config, production=production)
    maturity_path, maturity_lock = verify_maturity_lock(config)
    publisher_path = resolve_path(config["dependencies"]["publisher_jats"]["path"])
    terms, source_summary = extract_frozen_terms(
        publisher_path, config["dependencies"]["publisher_jats"]
    )
    (
        normalization_manifest_path,
        normalization_complete_path,
        sqlite_path,
        normalization_manifest,
        _normalization_complete,
    ) = verify_normalization_dependency(config)
    (
        bridge_manifest_path,
        bridge_complete_path,
        bridge_path,
        bridge_manifest,
        _bridge_complete,
    ) = verify_bridge_dependency(
        config,
        normalization_manifest_path=normalization_manifest_path,
        normalization_manifest=normalization_manifest,
    )
    return {
        "maturity_path": maturity_path,
        "maturity_lock": maturity_lock,
        "publisher_path": publisher_path,
        "terms": terms,
        "source_summary": source_summary,
        "normalization_manifest_path": normalization_manifest_path,
        "normalization_complete_path": normalization_complete_path,
        "normalization_manifest": normalization_manifest,
        "sqlite_path": sqlite_path,
        "bridge_manifest_path": bridge_manifest_path,
        "bridge_complete_path": bridge_complete_path,
        "bridge_manifest": bridge_manifest,
        "bridge_path": bridge_path,
    }


def load_bridge_universe(
    path: Path, *, expected_rows: int = 479
) -> list[str]:
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    if schema.names != BRIDGE_COLUMNS:
        raise ValueError("identity bridge Parquet schema drift")
    if any(field.type != pa.string() for field in schema):
        raise ValueError("identity bridge columns must all be strings")
    table = pq.read_table(
        path,
        columns=[
            "parent_structure_id",
            "target_parent_id",
            "analysis_active_moiety_id",
        ],
    )
    if table.num_rows != expected_rows:
        raise ValueError("identity bridge must contain exactly 479 rows")
    rows = table.to_pylist()
    identities: list[str] = []
    parents: set[str] = set()
    targets: set[str] = set()
    for row in rows:
        parent = str(row["parent_structure_id"] or "")
        target = str(row["target_parent_id"] or "")
        identity = str(row["analysis_active_moiety_id"] or "")
        if not parent or target != "PARENT:" + parent or identity != target:
            raise ValueError("identity bridge derivation drift")
        if parent in parents or target in targets or identity in identities:
            raise ValueError("identity bridge uniqueness drift")
        parents.add(parent)
        targets.add(target)
        identities.append(identity)
    return sorted(identities)


def validate_sqlite_schema(connection: sqlite3.Connection) -> None:
    for table, expected in SQLITE_TABLE_SCHEMAS.items():
        quoted = table.replace('"', '""')
        rows = connection.execute(f'PRAGMA table_info("{quoted}")').fetchall()
        if not rows:
            raise ValueError(f"normalized SQLite missing required table: {table}")
        observed = [(str(row[1]), str(row[2]).upper()) for row in rows]
        if observed != expected:
            raise ValueError(f"normalized SQLite schema drift in {table}")


def install_read_authorizer(connection: sqlite3.Connection) -> None:
    def authorize(
        action: int,
        argument1: str | None,
        argument2: str | None,
        _database: str | None,
        _trigger: str | None,
    ) -> int:
        if action == sqlite3.SQLITE_READ:
            table = str(argument1 or "")
            column = str(argument2 or "")
            if table in RUNTIME_READ_COLUMNS and column in RUNTIME_READ_COLUMNS[table]:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        if action in {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION}:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    connection.set_authorizer(authorize)


def open_normalized_sqlite_readonly(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(f"missing normalized SQLite: {path}")
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    connection = sqlite3.connect(uri, uri=True, timeout=120)
    connection.execute("PRAGMA query_only=ON")
    validate_sqlite_schema(connection)
    install_read_authorizer(connection)
    return connection


BACKGROUND_COUNT_SQL = """
SELECT COUNT(*)
FROM latest_cases AS l
JOIN ps_report_presence AS p
  ON p.source_quarter = l.source_quarter
 AND p.report_id = l.report_id
WHERE EXISTS (
    SELECT 1
    FROM reactions AS r
    WHERE r.source_quarter = l.source_quarter
      AND r.report_id = l.report_id
)
"""

BACKGROUND_REACTION_SQL = """
SELECT l.case_id, r.pt
FROM latest_cases AS l
JOIN ps_report_presence AS p
  ON p.source_quarter = l.source_quarter
 AND p.report_id = l.report_id
JOIN reactions AS r
  ON r.source_quarter = l.source_quarter
 AND r.report_id = l.report_id
ORDER BY l.case_id, r.pt
"""

BACKGROUND_TARGET_SQL = """
SELECT l.case_id,
       t.target_parent_id,
       t.analysis_active_moiety_id,
       t.candidate_parent_count,
       t.component_count,
       t.unmapped_component_count,
       t.primary_ic_eligible
FROM latest_cases AS l
JOIN ps_report_presence AS p
  ON p.source_quarter = l.source_quarter
 AND p.report_id = l.report_id
JOIN target_drugs AS t
  ON t.source_quarter = l.source_quarter
 AND t.report_id = l.report_id
WHERE EXISTS (
    SELECT 1
    FROM reactions AS r
    WHERE r.source_quarter = l.source_quarter
      AND r.report_id = l.report_id
)
ORDER BY t.analysis_active_moiety_id, l.case_id
"""


def _stream_rows(cursor: sqlite3.Cursor, batch_size: int = 50_000) -> Iterable[tuple[Any, ...]]:
    while True:
        batch = cursor.fetchmany(batch_size)
        if not batch:
            return
        yield from batch


def compute_feature_tables(
    sqlite_path: Path,
    bridge_path: Path,
    terms: frozenset[str] | set[str],
    *,
    expected_rows: int = 479,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    normalized_terms = frozenset(normalize_match_text(term) for term in terms)
    if len(normalized_terms) != 47 or any(not term for term in normalized_terms):
        raise ValueError("runtime phenotype must contain exactly 47 unique nonempty terms")
    identities = load_bridge_universe(bridge_path, expected_rows=expected_rows)
    allowed = set(identities)
    event_cases: set[str] = set()
    exposure_totals = {identity: 0 for identity in identities}
    exposed_events = {identity: 0 for identity in identities}

    connection = open_normalized_sqlite_readonly(sqlite_path)
    try:
        background_n = int(connection.execute(BACKGROUND_COUNT_SQL).fetchone()[0])
        if background_n <= 0:
            raise ValueError("eligible all-FAERS background is empty")

        previous_case: str | None = None
        observed_background_cases = 0
        reaction_cursor = connection.execute(BACKGROUND_REACTION_SQL)
        for case_value, pt_value in _stream_rows(reaction_cursor):
            case_id = str(case_value or "")
            if not case_id:
                raise ValueError("eligible background contains an empty case_id")
            if case_id != previous_case:
                observed_background_cases += 1
                previous_case = case_id
            normalized_pt = normalize_match_text(pt_value)
            if not normalized_pt:
                raise ValueError("eligible background contains an empty normalized REAC PT")
            if normalized_pt in normalized_terms:
                event_cases.add(case_id)
        if observed_background_cases != background_n:
            raise ValueError("background case deduplication/count consistency failure")

        current_pair: tuple[str, str] | None = None
        current_pair_is_exposed = False

        def flush_pair() -> None:
            nonlocal current_pair, current_pair_is_exposed
            if current_pair is None or not current_pair_is_exposed:
                return
            identity, case_id = current_pair
            exposure_totals[identity] += 1
            if case_id in event_cases:
                exposed_events[identity] += 1

        target_cursor = connection.execute(BACKGROUND_TARGET_SQL)
        for row in _stream_rows(target_cursor):
            (
                case_value,
                target_value,
                identity_value,
                candidate_value,
                component_value,
                unmapped_value,
                primary_value,
            ) = row
            case_id = str(case_value or "")
            target = str(target_value or "")
            identity = str(identity_value or "")
            if not case_id or not target or not identity:
                raise ValueError("target PS mapping contains an empty identity key")
            if target != identity or identity not in allowed:
                raise ValueError("target PS mapping is outside the formal 479 bridge")
            try:
                candidate_count = int(candidate_value)
                component_count = int(component_value)
                unmapped_count = int(unmapped_value)
                primary = int(primary_value)
            except (TypeError, ValueError) as error:
                raise ValueError("target PS identity gate is not integral") from error
            if primary not in {0, 1}:
                raise ValueError("primary_ic_eligible is not binary")
            gate = (
                candidate_count == 1
                and component_count == 1
                and unmapped_count == 0
            )
            if primary == 1 and not gate:
                raise ValueError("primary_ic_eligible contradicts the frozen identity gate")
            pair = (identity, case_id)
            if pair != current_pair:
                flush_pair()
                current_pair = pair
                current_pair_is_exposed = False
            current_pair_is_exposed = current_pair_is_exposed or (primary == 1 and gate)
        flush_pair()
    finally:
        connection.close()

    event_total = len(event_cases)
    feature_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    for identity in identities:
        a = int(exposed_events[identity])
        target_total = int(exposure_totals[identity])
        b = target_total - a
        c = event_total - a
        d = background_n - a - b - c
        if min(a, b, c, d) < 0 or a + b + c + d != background_n:
            raise ArithmeticError("invalid target-specific contingency partition")
        score = bcpnn_ic025(a, b, c, d)
        feature_rows.append(
            {
                "analysis_active_moiety_id": identity,
                FEATURE_NAME: score["ic025"],
                "target_total_ps_reports": target_total,
            }
        )
        audit_rows.append(
            {
                "analysis_active_moiety_id": identity,
                "a": a,
                "b": b,
                "c": c,
                "d": d,
                "N": background_n,
                "target_total_ps_reports": target_total,
                **score,
            }
        )
    if len(feature_rows) != expected_rows or len(audit_rows) != expected_rows:
        raise AssertionError("feature builder failed to emit the complete bridge universe")
    return feature_rows, audit_rows


def write_feature_table(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    schema = pa.schema(
        [
            ("analysis_active_moiety_id", pa.string()),
            (FEATURE_NAME, pa.float64()),
            ("target_total_ps_reports", pa.int64()),
        ]
    )
    table = pa.Table.from_pylist(list(rows), schema=schema)
    if table.column_names != FEATURE_COLUMNS:
        raise AssertionError("feature output schema drift")
    pq.write_table(
        table,
        path,
        compression="zstd",
        use_dictionary=False,
        write_statistics=False,
    )


def write_audit_table(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    schema = pa.schema(
        [("analysis_active_moiety_id", pa.string())]
        + [(column, pa.int64()) for column in ["a", "b", "c", "d", "N", "target_total_ps_reports"]]
        + [(column, pa.float64()) for column in ["gamma", "expected_ic", "variance_ic", "ic025"]]
    )
    table = pa.Table.from_pylist(list(rows), schema=schema)
    if table.column_names != AUDIT_COLUMNS:
        raise AssertionError("contingency audit schema drift")
    pq.write_table(
        table,
        path,
        compression="zstd",
        use_dictionary=False,
        write_statistics=False,
    )


def build_formal(config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    if config_path.resolve() != DEFAULT_CONFIG.resolve():
        raise ValueError("formal execution forbids alternate feature configs")
    config = load_config(config_path, production=True)
    output_contract = config["outputs"]
    run_root = resolve_path(output_contract["canonical_run_root"])
    if run_root.exists():
        raise FileExistsError(f"canonical FAERS feature run is immutable: {run_root}")

    dependencies = verify_formal_dependencies(config, production=True)
    feature_rows, audit_rows = compute_feature_tables(
        dependencies["sqlite_path"],
        dependencies["bridge_path"],
        dependencies["terms"],
        expected_rows=int(config["dependencies"]["formal_identity_bridge"]["expected_rows"]),
    )
    if run_root.exists():
        raise FileExistsError(f"canonical FAERS feature run is immutable: {run_root}")
    run_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".faers_ic025_feature_v1.tmp-", dir=run_root.parent))
    canonical_label = str(Path(output_contract["canonical_run_root"])).replace("\\", "/")
    try:
        feature_path = staging / output_contract["feature_table"]
        audit_path = staging / output_contract["contingency_audit"]
        write_feature_table(feature_path, feature_rows)
        write_audit_table(audit_path, audit_rows)
        manifest: dict[str, Any] = {
            "status": output_contract["required_status"],
            "protocol_id": config["protocol_id"],
            "protocol_version": config["protocol_version"],
            "processing_version": PROCESSING_VERSION,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "outcome_blind": True,
            "feature_build_authorized": True,
            "feature_build_authorized_scope": config["result_blinding"]["feature_build_authorized_semantics"],
            "phenotype": {
                "canonical_name": PHENOTYPE_NAME,
                **dependencies["source_summary"],
            },
            "score_contract": {
                "name": FEATURE_NAME,
                "prior_constants": config["score"]["prior_constants"],
                "support_count": "target_total_ps_reports=a+b",
                "complete_bridge_rows": len(feature_rows),
                "thresholding_performed": False,
                "signal_selection_performed": False,
                "quarter_selection_performed": False,
            },
            "bindings": {
                "config": file_record(config_path),
                "builder": file_record(Path(__file__).resolve()),
                "tests": file_record(CANONICAL_TEST),
                "maturity_protocol_lock": file_record(dependencies["maturity_path"]),
                "publisher_jats": file_record(dependencies["publisher_path"]),
                "normalization_output_manifest": file_record(dependencies["normalization_manifest_path"]),
                "normalization_run_complete": file_record(dependencies["normalization_complete_path"]),
                "normalized_sqlite": file_record(dependencies["sqlite_path"]),
                "identity_bridge_output_manifest": file_record(dependencies["bridge_manifest_path"]),
                "identity_bridge_run_complete": file_record(dependencies["bridge_complete_path"]),
                "identity_bridge_table": file_record(dependencies["bridge_path"], rows=len(feature_rows)),
            },
            "access_assertions": {
                "normalized_sqlite_tables_read": sorted(RUNTIME_READ_COLUMNS),
                "normalized_sqlite_columns_read": {
                    key: sorted(value) for key, value in RUNTIME_READ_COLUMNS.items()
                },
                "publisher_term_text_persisted_or_emitted": False,
                "revision_outcome_or_later_label_accessed": False,
                "srlc_detail_event_or_count_accessed": False,
                "structure_risk_accessed": False,
                "safe89_accessed": False,
                "case_or_report_identity_emitted": False,
            },
            "outputs": {
                "feature_table": file_record(
                    feature_path,
                    label=f"{canonical_label}/{output_contract['feature_table']}",
                    rows=len(feature_rows),
                ),
                "contingency_audit": file_record(
                    audit_path,
                    label=f"{canonical_label}/{output_contract['contingency_audit']}",
                    rows=len(audit_rows),
                ),
            },
        }
        manifest["manifest_payload_sha256"] = canonical_json_sha256(manifest)
        manifest_path = staging / output_contract["output_manifest"]
        atomic_json(manifest_path, manifest)
        complete: dict[str, Any] = {
            "status": output_contract["required_status"],
            "protocol_id": config["protocol_id"],
            "outcome_blind": True,
            "feature_build_authorized": True,
            "feature_build_authorized_scope": config["result_blinding"]["feature_build_authorized_semantics"],
            "output_manifest": file_record(
                manifest_path,
                label=f"{canonical_label}/{output_contract['output_manifest']}",
            ),
            "manifest_payload_sha256": manifest["manifest_payload_sha256"],
            "publication_order": "RUN_COMPLETE_WRITTEN_LAST",
        }
        complete["run_complete_payload_sha256"] = canonical_json_sha256(complete)
        atomic_json(staging / output_contract["run_complete"], complete)
        verify_self_hash(manifest, "manifest_payload_sha256", "feature manifest")
        verify_self_hash(complete, "run_complete_payload_sha256", "feature RUN_COMPLETE")
        os.replace(staging, run_root)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return manifest


def validate_only(config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    if config_path.resolve() != DEFAULT_CONFIG.resolve():
        raise ValueError("production validation forbids alternate feature configs")
    config = load_config(config_path, production=True)
    dependencies = verify_formal_dependencies(config, production=True)
    identities = load_bridge_universe(
        dependencies["bridge_path"],
        expected_rows=int(config["dependencies"]["formal_identity_bridge"]["expected_rows"]),
    )
    connection = open_normalized_sqlite_readonly(dependencies["sqlite_path"])
    connection.close()
    return {
        "status": "PASS_RESULT_BLIND_DEPENDENCY_AND_SCHEMA_VALIDATE_ONLY",
        "protocol_id": config["protocol_id"],
        "formal_feature_run_executed": False,
        "event_or_contingency_counts_computed": False,
        "publisher_term_text_emitted": False,
        "bridge_rows": len(identities),
        "feature_build_authorized": False,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--validate-only", action="store_true")
    action.add_argument("--formal", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = build_formal() if args.formal else validate_only()
    safe_result = {
        key: value
        for key, value in result.items()
        if key
        in {
            "status",
            "protocol_id",
            "formal_feature_run_executed",
            "event_or_contingency_counts_computed",
            "publisher_term_text_emitted",
            "bridge_rows",
            "feature_build_authorized",
            "manifest_payload_sha256",
        }
    }
    print(json.dumps(safe_result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
