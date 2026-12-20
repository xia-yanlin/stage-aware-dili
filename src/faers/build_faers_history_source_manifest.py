#!/usr/bin/env python3
"""Freeze and optionally download the 48 official FDA AERS/FAERS ASCII ZIPs."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import requests


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.faers.faers_history_common import (
    PackageSpec,
    atomic_json,
    canonical_json_sha256,
    parse_official_ascii_packages,
    sha256_file,
    validate_official_download_url,
    validate_zip,
)


DEFAULT_CONFIG = ROOT / "configs/faers_history_evidence_protocol_v1.json"
PROCESSING_VERSION = "1.0.0"
USER_AGENT = "JTM-FAERS-history-evidence/1.0 (public FDA data; reproducibility manifest)"


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    source = config["source"]
    if int(source["expected_package_count"]) != 48:
        raise ValueError("historical evidence protocol must freeze exactly 48 packages")
    return config


def fetch_official_page(url: str, destination: Path, timeout: int) -> dict[str, Any]:
    response = requests.get(
        url,
        headers={"User-Agent": USER_AGENT},
        timeout=(30, timeout),
    )
    response.raise_for_status()
    if "fda.gov" not in response.url.casefold():
        raise ValueError(f"official page redirected outside FDA: {response.url}")
    payload = response.content
    if b"aers_ascii_2004q1.zip" not in payload.lower():
        raise ValueError("FDA page response lacks the frozen historical link universe")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)
    return {
        "requested_url": url,
        "final_url": response.url,
        "http_status": int(response.status_code),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "bytes": len(payload),
        "sha256": sha256_file(destination),
    }


def package_path(raw_root: Path, spec: PackageSpec) -> Path:
    return raw_root / "packages" / spec.quarter / spec.filename


def inspect_package(path: Path, spec: PackageSpec) -> dict[str, Any]:
    members = validate_zip(path)
    names = [Path(item["name"]).name.casefold() for item in members]
    for required in ("demo", "drug", "reac"):
        if not any(name.startswith(required) and name.endswith((".txt", ".asc")) for name in names):
            raise ValueError(f"{spec.quarter} ZIP lacks a unique {required.upper()} ASCII table")
    return {
        "downloaded": True,
        "local_path": str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
        "zip_members": members,
    }


def download_package(
    spec: PackageSpec,
    source: Mapping[str, Any],
    raw_root: Path,
    timeout: int,
) -> dict[str, Any]:
    validate_official_download_url(spec.url, source)
    destination = package_path(raw_root, spec)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        result = inspect_package(destination, spec)
        result["download_action"] = "reused_verified_existing_file"
        return result

    temporary = destination.with_name(destination.name + ".part")
    discarded_partial_bytes = 0
    if temporary.exists() and temporary.stat().st_size:
        try:
            validate_zip(temporary)
        except Exception:
            pass
        else:
            os.replace(temporary, destination)
            result = inspect_package(destination, spec)
            result.update(
                {
                    "download_action": "recovered_complete_valid_partial",
                    "resumed_from_bytes": int(destination.stat().st_size),
                }
            )
            return result
        # A prior FDA Range request stalled without a ZIP central directory.
        # Full same-origin retrieval is safer than repeatedly appending to an
        # unverifiable byte prefix.
        discarded_partial_bytes = int(temporary.stat().st_size)
        with temporary.open("wb"):
            pass

    offset = 0
    request_headers = {"User-Agent": USER_AGENT}
    if offset:
        request_headers["Range"] = f"bytes={offset}-"
    response = requests.get(
        spec.url,
        headers=request_headers,
        stream=True,
        timeout=(30, timeout),
        allow_redirects=True,
    )
    if response.status_code == 416 and offset:
        # The partial was not a valid complete ZIP, and the server rejected its
        # byte range.  Truncate it so the next same-URL attempt starts at zero.
        with temporary.open("wb"):
            pass
        raise IOError(f"{spec.quarter} server rejected partial resume range {offset}")
    response.raise_for_status()
    validate_official_download_url(response.url, source)
    resumed = response.status_code == 206 and offset > 0
    if response.status_code not in (200, 206):
        raise IOError(f"{spec.quarter} unexpected HTTP status {response.status_code}")
    if response.status_code == 206:
        content_range = response.headers.get("Content-Range", "")
        if not content_range.startswith(f"bytes {offset}-"):
            raise IOError(
                f"{spec.quarter} invalid Content-Range for resume: {content_range!r}"
            )
    mode = "ab" if resumed else "wb"
    received_bytes = 0
    with temporary.open(mode) as handle:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if not chunk:
                continue
            handle.write(chunk)
            received_bytes += len(chunk)
        handle.flush()
        os.fsync(handle.fileno())
    content_length = response.headers.get("Content-Length", "").strip()
    if content_length.isdigit() and int(content_length) != received_bytes:
        raise IOError(
            f"{spec.quarter} byte mismatch: HTTP {content_length}, received {received_bytes}"
        )
    # Validate before the atomic commit; a bad or intercepted response never
    # becomes the canonical package path.
    validate_zip(temporary)
    os.replace(temporary, destination)
    result = inspect_package(destination, spec)
    result.update(
        {
            "download_action": "downloaded_from_official_fda",
            "http_final_url": response.url,
            "http_content_length": int(content_length) if content_length.isdigit() else None,
            "resumed_from_bytes": offset if resumed else 0,
            "http_range_resume_used": resumed,
            "discarded_invalid_partial_bytes": discarded_partial_bytes,
        }
    )
    return result


def attempt_ledger_path(raw_root: Path) -> Path:
    return raw_root / "download_attempt_ledger_v1.json"


def load_attempt_ledger(raw_root: Path) -> dict[str, Any]:
    path = attempt_ledger_path(raw_root)
    if not path.exists():
        ledger: dict[str, Any] = {
            "ledger_id": "faers_history_official_download_attempt_ledger_v1",
            "revision": 0,
            "maximum_total_attempts_per_package": 3,
            "allowed_source_policy": "same frozen FDA URL only; no mirrors",
            "packages": {},
        }
        atomic_json(path, ledger)
        return ledger
    ledger = json.loads(path.read_text(encoding="utf-8"))
    if int(ledger["maximum_total_attempts_per_package"]) != 3:
        raise ValueError("download attempt ledger maximum is not three")
    changed = False
    for entries in ledger.get("packages", {}).values():
        for entry in entries:
            if entry.get("state") == "started":
                entry["state"] = "failed_orphaned_before_restart"
                entry["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
                entry["error"] = "Prior launcher ended without finishing this claimed attempt."
                changed = True
    if changed:
        write_attempt_ledger(raw_root, ledger)
    return ledger


def write_attempt_ledger(raw_root: Path, ledger: dict[str, Any]) -> None:
    ledger["revision"] = int(ledger.get("revision", 0)) + 1
    atomic_json(attempt_ledger_path(raw_root), ledger)


def counted_attempts(ledger: Mapping[str, Any], quarter: str) -> int:
    entries = ledger.get("packages", {}).get(quarter, [])
    return sum(entry.get("counts_toward_limit", True) for entry in entries)


def claim_attempt(
    raw_root: Path, ledger: dict[str, Any], spec: PackageSpec
) -> int:
    used = counted_attempts(ledger, spec.quarter)
    maximum = int(ledger["maximum_total_attempts_per_package"])
    if used >= maximum:
        raise RuntimeError(
            f"{spec.quarter} has exhausted the persistent {maximum}-attempt limit"
        )
    entries = ledger.setdefault("packages", {}).setdefault(spec.quarter, [])
    attempt_number = used + 1
    entries.append(
        {
            "attempt": attempt_number,
            "launcher": "authorized_max4_full_same_fda_url_scheduler",
            "state": "started",
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "url": spec.url,
            "counts_toward_limit": True,
        }
    )
    write_attempt_ledger(raw_root, ledger)
    return attempt_number


def finish_attempt(
    raw_root: Path,
    ledger: dict[str, Any],
    quarter: str,
    attempt_number: int,
    state: str,
    details: Mapping[str, Any],
) -> None:
    matches = [
        entry
        for entry in ledger["packages"][quarter]
        if int(entry["attempt"]) == attempt_number and entry["state"] == "started"
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"attempt ledger cannot uniquely finish {quarter} attempt {attempt_number}"
        )
    entry = matches[0]
    entry["state"] = state
    entry["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
    entry.update(dict(details))
    write_attempt_ledger(raw_root, ledger)


def attempt_is_started(
    ledger: Mapping[str, Any], quarter: str, attempt_number: int
) -> bool:
    return any(
        int(entry["attempt"]) == attempt_number and entry.get("state") == "started"
        for entry in ledger.get("packages", {}).get(quarter, [])
    )


def download_package_with_retries(
    spec: PackageSpec,
    source: Mapping[str, Any],
    raw_root: Path,
    timeout: int,
    maximum_attempts: int = 3,
) -> dict[str, Any]:
    errors: list[dict[str, Any]] = []
    for attempt in range(1, maximum_attempts + 1):
        try:
            result = download_package(spec, source, raw_root, timeout)
            result["download_attempts_this_launcher"] = attempt
            result["prior_attempt_errors"] = errors
            return result
        except Exception as error:
            errors.append(
                {
                    "attempt": attempt,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "at_utc": datetime.now(timezone.utc).isoformat(),
                }
            )
            if attempt < maximum_attempts:
                time.sleep(attempt)
    failure = {
        "status": "TERMINAL_DOWNLOAD_FAILURE_AFTER_THREE_OFFICIAL_ATTEMPTS",
        "quarter": spec.quarter,
        "url": spec.url,
        "maximum_attempts": maximum_attempts,
        "errors": errors,
        "mirror_fallback_used": False,
    }
    failure_path = raw_root / "download_failures" / f"{spec.quarter}.json"
    atomic_json(failure_path, failure)
    raise RuntimeError(
        f"{spec.quarter} failed {maximum_attempts} official-URL attempts; "
        f"receipt={failure_path}"
    )


def compose_and_write_manifest(
    *,
    config: Mapping[str, Any],
    config_path: Path,
    source: Mapping[str, Any],
    page_path: Path,
    page_record: Mapping[str, Any],
    specs: Sequence[PackageSpec],
    inspection: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    package_records = []
    for spec in specs:
        record = spec.to_dict()
        record.update(inspection[spec.quarter])
        package_records.append(record)
    downloaded = [record for record in package_records if record["downloaded"]]
    raw_root = resolve_path(config["outputs"]["raw_root"])
    audit_records = []
    for path in sorted((raw_root / "download_audits").glob("*.json")):
        audit_records.append(
            {
                "path": str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
                "bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
        )
    ledger_path = attempt_ledger_path(raw_root)
    ledger_record = None
    if ledger_path.exists():
        ledger_record = {
            "path": str(ledger_path.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
            "bytes": int(ledger_path.stat().st_size),
            "sha256": sha256_file(ledger_path),
        }
    retry_cap_block_path = (
        raw_root
        / "download_audits"
        / "retry_cap_violation_formal_block_20260811.json"
    )
    retry_cap_deviation = None
    if retry_cap_block_path.exists():
        retry_cap_block = json.loads(
            retry_cap_block_path.read_text(encoding="utf-8")
        )
        expected_status = "FORMAL_NORMALIZATION_BLOCKED_PENDING_INDEPENDENT_AUDIT"
        if retry_cap_block.get("status") != expected_status:
            raise ValueError(
                "retry-cap deviation audit has an unexpected status; fail closed"
            )
        containment = retry_cap_block.get("containment", {})
        if (
            containment.get("formal_normalization_allowed") is not False
            or containment.get("formal_feature_build_allowed") is not False
        ):
            raise ValueError(
                "retry-cap deviation audit does not explicitly block formal builds"
            )
        retry_cap_deviation = {
            "status": retry_cap_block["status"],
            "path": str(
                retry_cap_block_path.resolve().relative_to(ROOT.resolve())
            ).replace("\\", "/"),
            "bytes": int(retry_cap_block_path.stat().st_size),
            "sha256": sha256_file(retry_cap_block_path),
            "affected_quarters": list(
                retry_cap_block.get("deviation", {}).get(
                    "affected_quarters", []
                )
            ),
            "request_count_authority": (
                "This immutable request-level audit supersedes the launcher-level "
                "attempt ledger only for retry-cap request counting."
            ),
        }
    all_packages_downloaded = len(downloaded) == len(package_records)
    if retry_cap_deviation is not None:
        manifest_status = (
            "SOURCE_DOWNLOAD_COMPLETE_WITH_RETRY_CAP_DEVIATION_"
            "REQUIRES_INDEPENDENT_AUDIT"
            if all_packages_downloaded
            else "SOURCE_MANIFEST_PARTIAL_DOWNLOAD_WITH_RETRY_CAP_DEVIATION"
        )
    else:
        manifest_status = (
            "SOURCE_DOWNLOAD_COMPLETE"
            if all_packages_downloaded
            else "SOURCE_MANIFEST_PARTIAL_DOWNLOAD"
        )
    manifest: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "processing_version": PROCESSING_VERSION,
        "status": manifest_status,
        "outcome_blind": True,
        "formal_normalization_release": (
            all_packages_downloaded and retry_cap_deviation is None
        ),
        "formal_feature_release": (
            all_packages_downloaded and retry_cap_deviation is None
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "path": str(config_path.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
            "bytes": int(config_path.stat().st_size),
            "sha256": sha256_file(config_path),
        },
        "official_page": {
            "path": str(page_path.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
            **page_record,
        },
        "official_legacy_page_url": source["official_legacy_page_url"],
        "expected_package_count": int(source["expected_package_count"]),
        "downloaded_package_count": len(downloaded),
        "downloaded_bytes": int(sum(record["bytes"] for record in downloaded)),
        "download_audits": audit_records,
        "download_attempt_ledger": ledger_record,
        "retry_cap_deviation": retry_cap_deviation,
        "packages": package_records,
    }
    manifest["manifest_payload_sha256"] = canonical_json_sha256(manifest)
    manifest_path = resolve_path(config["outputs"]["source_manifest"])
    atomic_json(manifest_path, manifest)
    return manifest


def build_manifest(
    config_path: Path,
    *,
    refresh_page: bool,
    download: bool,
    selected_quarters: set[str] | None,
    workers: int,
    timeout: int,
) -> dict[str, Any]:
    config = load_config(config_path)
    source = config["source"]
    raw_root = resolve_path(config["outputs"]["raw_root"])
    page_path = raw_root / "official_page" / "FPD-QDE-FAERS.html"
    page_record_path = raw_root / "official_page" / "SOURCE.json"

    if refresh_page or not page_path.exists():
        page_record = fetch_official_page(
            str(source["official_quarterly_page_url"]), page_path, timeout
        )
        atomic_json(page_record_path, page_record)
    else:
        if not page_record_path.exists():
            raise FileNotFoundError("official FDA page exists without its provenance record")
        page_record = json.loads(page_record_path.read_text(encoding="utf-8"))
        if page_record.get("sha256") != sha256_file(page_path):
            raise ValueError("cached official FDA page hash differs from SOURCE.json")

    html = page_path.read_text(encoding="utf-8", errors="strict")
    specs = parse_official_ascii_packages(html, source)
    if selected_quarters is not None:
        unknown = selected_quarters - {spec.quarter for spec in specs}
        if unknown:
            raise ValueError(f"requested quarters outside frozen universe: {sorted(unknown)}")

    inspection: dict[str, dict[str, Any]] = {}
    jobs: list[PackageSpec] = []
    for spec in specs:
        path = package_path(raw_root, spec)
        selected = selected_quarters is None or spec.quarter in selected_quarters
        if path.exists():
            inspection[spec.quarter] = inspect_package(path, spec)
            inspection[spec.quarter]["download_action"] = "verified_existing_file"
        elif download and selected:
            jobs.append(spec)
            inspection[spec.quarter] = {
                "downloaded": False,
                "local_path": str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
                "bytes": None,
                "sha256": None,
                "zip_members": [],
                "download_action": "download_pending",
            }
        else:
            inspection[spec.quarter] = {
                "downloaded": False,
                "local_path": str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
                "bytes": None,
                "sha256": None,
                "zip_members": [],
                "download_action": "not_requested",
            }

    # Reconcile every already-atomic ZIP first.  This is also the initial
    # package-by-package manifest checkpoint for a resumed launcher.
    manifest = compose_and_write_manifest(
        config=config,
        config_path=config_path,
        source=source,
        page_path=page_path,
        page_record=page_record,
        specs=specs,
        inspection=inspection,
    )
    if jobs:
        ledger = load_attempt_ledger(raw_root)
        pool = ThreadPoolExecutor(max_workers=workers)
        queue = deque(jobs)
        futures: dict[Any, tuple[PackageSpec, int]] = {}

        def submit_one(spec: PackageSpec) -> None:
            attempt_number = claim_attempt(raw_root, ledger, spec)
            future = pool.submit(download_package, spec, source, raw_root, timeout)
            futures[future] = (spec, attempt_number)

        while queue and len(futures) < workers:
            submit_one(queue.popleft())
        terminal_error: BaseException | None = None
        try:
            while futures:
                future = next(as_completed(tuple(futures)))
                spec, attempt_number = futures.pop(future)
                try:
                    inspection[spec.quarter] = future.result()
                except BaseException as error:
                    finish_attempt(
                        raw_root,
                        ledger,
                        spec.quarter,
                        attempt_number,
                        "failed",
                        {
                            "error_type": type(error).__name__,
                            "error": str(error),
                        },
                    )
                    if counted_attempts(ledger, spec.quarter) >= int(
                        ledger["maximum_total_attempts_per_package"]
                    ):
                        relative_attempt_path = str(
                            attempt_ledger_path(raw_root)
                            .resolve()
                            .relative_to(ROOT.resolve())
                        ).replace("\\", "/")
                        failure = {
                            "status": "TERMINAL_DOWNLOAD_FAILURE_AFTER_THREE_OFFICIAL_ATTEMPTS",
                            "quarter": spec.quarter,
                            "url": spec.url,
                            "attempt_ledger": relative_attempt_path,
                            "mirror_fallback_used": False,
                        }
                        atomic_json(
                            raw_root / "download_failures" / f"{spec.quarter}.json",
                            failure,
                        )
                        terminal_error = RuntimeError(
                            f"{spec.quarter} exhausted three official attempts; "
                            f"ledger={relative_attempt_path}"
                        )
                        for pending in futures:
                            pending.cancel()
                        break
                    submit_one(spec)
                    continue
                finish_attempt(
                    raw_root,
                    ledger,
                    spec.quarter,
                    attempt_number,
                    "succeeded",
                    {
                        "bytes": inspection[spec.quarter]["bytes"],
                        "sha256": inspection[spec.quarter]["sha256"],
                        "download_action": inspection[spec.quarter][
                            "download_action"
                        ],
                    },
                )
                manifest = compose_and_write_manifest(
                    config=config,
                    config_path=config_path,
                    source=source,
                    page_path=page_path,
                    page_record=page_record,
                    specs=specs,
                    inspection=inspection,
                )
                print(
                    json.dumps(
                        {
                            "event": "package_manifest_committed",
                            "quarter": spec.quarter,
                            "downloaded_package_count": manifest[
                                "downloaded_package_count"
                            ],
                            "package_sha256": inspection[spec.quarter]["sha256"],
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
                if queue:
                    submit_one(queue.popleft())
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        if terminal_error is not None:
            for future, (spec, attempt_number) in list(futures.items()):
                if not attempt_is_started(ledger, spec.quarter, attempt_number):
                    continue
                if future.cancelled():
                    finish_attempt(
                        raw_root,
                        ledger,
                        spec.quarter,
                        attempt_number,
                        "cancelled_before_execution_due_peer_terminal_failure",
                        {"counts_toward_limit": False},
                    )
                    continue
                try:
                    peer_result = future.result()
                except BaseException as peer_error:
                    finish_attempt(
                        raw_root,
                        ledger,
                        spec.quarter,
                        attempt_number,
                        "failed_during_peer_terminal_shutdown",
                        {
                            "error_type": type(peer_error).__name__,
                            "error": str(peer_error),
                        },
                    )
                else:
                    inspection[spec.quarter] = peer_result
                    finish_attempt(
                        raw_root,
                        ledger,
                        spec.quarter,
                        attempt_number,
                        "succeeded_during_peer_terminal_shutdown",
                        {
                            "bytes": peer_result["bytes"],
                            "sha256": peer_result["sha256"],
                        },
                    )
            # Capture any other worker that completed atomically before the
            # stop propagated, then stop without scheduling an alternate URL.
            for spec in specs:
                path = package_path(raw_root, spec)
                if path.exists():
                    inspection[spec.quarter] = inspect_package(path, spec)
                    inspection[spec.quarter]["download_action"] = (
                        "reconciled_after_terminal_peer_failure"
                    )
            compose_and_write_manifest(
                config=config,
                config_path=config_path,
                source=source,
                page_path=page_path,
                page_record=page_record,
                specs=specs,
                inspection=inspection,
            )
            raise terminal_error
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--refresh-page", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--quarter",
        action="append",
        dest="quarters",
        help="download/inspect only this frozen quarter; repeatable",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=900)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not 1 <= args.workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    config_path = resolve_path(args.config)
    manifest = build_manifest(
        config_path,
        refresh_page=bool(args.refresh_page),
        download=bool(args.download),
        selected_quarters=set(args.quarters) if args.quarters else None,
        workers=int(args.workers),
        timeout=int(args.timeout),
    )
    print(json.dumps({
        "status": manifest["status"],
        "downloaded_package_count": manifest["downloaded_package_count"],
        "downloaded_bytes": manifest["downloaded_bytes"],
        "manifest_payload_sha256": manifest["manifest_payload_sha256"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
