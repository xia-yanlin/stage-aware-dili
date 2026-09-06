#!/usr/bin/env python
"""Download the official FDA FAERS ASCII quarterly packages for 2016-2025.

The package URLs and advertised sizes are parsed from the locally saved FDA
quarterly-data page. Downloads are resumable, ZIP integrity is checked, and a
machine-readable manifest is written after every completed quarter.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path


URL_RE = re.compile(
    r'href=["\'](?P<url>https://fis\.fda\.gov/content/Exports/'
    r'faers_ascii_(?P<year>20(?:1[6-9]|2[0-5]))(?P<quarter>[qQ][1-4])\.zip)'
    r'["\'][^>]*>.*?\(ZIP\s*-\s*(?P<size>[0-9.]+)\s*MB\)',
    flags=re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class PackageSpec:
    period: str
    url: str
    advertised_mb: float


def parse_package_specs(html_path: Path) -> list[PackageSpec]:
    html = html_path.read_text(encoding="utf-8", errors="replace")
    by_period: dict[str, PackageSpec] = {}
    for match in URL_RE.finditer(html):
        year = int(match.group("year"))
        quarter = int(match.group("quarter")[1])
        period = f"{year}Q{quarter}"
        spec = PackageSpec(
            period=period,
            url=match.group("url"),
            advertised_mb=float(match.group("size")),
        )
        old = by_period.get(period)
        if old is not None and old != spec:
            raise ValueError(f"Conflicting FDA entries for {period}: {old} vs {spec}")
        by_period[period] = spec

    expected = {f"{year}Q{quarter}" for year in range(2016, 2026) for quarter in range(1, 5)}
    observed = set(by_period)
    if observed != expected:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        raise ValueError(f"Expected 40 quarters; missing={missing}, extra={extra}")
    return [by_period[period] for period in sorted(by_period)]


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_zip(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise zipfile.BadZipFile(f"CRC failure in {bad_member}")
        return archive.namelist()


def download_one_attempt(spec: PackageSpec, output_root: Path, timeout: int) -> dict[str, object]:
    quarter_dir = output_root / spec.period
    quarter_dir.mkdir(parents=True, exist_ok=True)
    filename = Path(urllib.parse.urlparse(spec.url).path).name
    final_path = quarter_dir / filename
    partial_path = final_path.with_suffix(final_path.suffix + ".part")

    if final_path.exists():
        try:
            members = inspect_zip(final_path)
            return {
                **asdict(spec),
                "path": str(final_path.resolve()),
                "size_bytes": final_path.stat().st_size,
                "sha256": sha256_file(final_path),
                "zip_members": members,
                "status": "already_present",
            }
        except (OSError, zipfile.BadZipFile):
            quarantine = final_path.with_suffix(final_path.suffix + f".invalid-{int(time.time())}")
            final_path.replace(quarantine)

    resume_at = partial_path.stat().st_size if partial_path.exists() else 0
    headers = {"User-Agent": "DILI-dynamic-model/1.0 (official FDA data download)"}
    if resume_at:
        headers["Range"] = f"bytes={resume_at}-"
    request = urllib.request.Request(spec.url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        append = resume_at > 0 and response.status == 206
        mode = "ab" if append else "wb"
        with partial_path.open(mode) as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)

    members = inspect_zip(partial_path)
    partial_path.replace(final_path)
    return {
        **asdict(spec),
        "path": str(final_path.resolve()),
        "size_bytes": final_path.stat().st_size,
        "sha256": sha256_file(final_path),
        "zip_members": members,
        "status": "downloaded",
    }


def download_one(
    spec: PackageSpec,
    output_root: Path,
    timeout: int,
    retries: int,
) -> dict[str, object]:
    last_error: Exception | None = None
    for attempt in range(1, retries + 2):
        try:
            return download_one_attempt(spec, output_root, timeout)
        except Exception as exc:
            last_error = exc
            if attempt > retries:
                break
            delay = min(30, 2 ** min(attempt - 1, 5))
            print(
                f"RETRY {spec.period} {attempt}/{retries}: {exc}; waiting {delay}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
    assert last_error is not None
    raise last_error


def write_manifest(path: Path, specs: list[PackageSpec], records: dict[str, dict[str, object]]) -> None:
    payload = {
        "source": "FDA FAERS Quarterly Data Extract Files",
        "period_start": specs[0].period,
        "period_end": specs[-1].period,
        "expected_quarters": len(specs),
        "advertised_total_mb": round(sum(item.advertised_mb for item in specs), 1),
        "completed_quarters": len(records),
        "packages": [records[key] for key in sorted(records)],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=10)
    parser.add_argument("--list-only", action="store_true")
    args = parser.parse_args()

    specs = parse_package_specs(args.html)
    total_mb = sum(item.advertised_mb for item in specs)
    print(f"Validated {len(specs)} official packages: {specs[0].period}-{specs[-1].period}", flush=True)
    print(f"Advertised compressed total: {total_mb:.1f} MB", flush=True)
    if args.list_only:
        for spec in specs:
            print(f"{spec.period}\t{spec.advertised_mb:.1f} MB\t{spec.url}")
        return 0

    records: dict[str, dict[str, object]] = {}
    if args.manifest.exists():
        old = json.loads(args.manifest.read_text(encoding="utf-8"))
        records = {item["period"]: item for item in old.get("packages", [])}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {
            executor.submit(
                download_one, spec, args.output_root, args.timeout, args.retries
            ): spec
            for spec in specs
        }
        for future in concurrent.futures.as_completed(futures):
            spec = futures[future]
            try:
                record = future.result()
            except Exception as exc:
                print(f"FAILED {spec.period}: {exc}", file=sys.stderr, flush=True)
                continue
            records[spec.period] = record
            write_manifest(args.manifest, specs, records)
            print(
                f"{record['status'].upper()} {spec.period}: "
                f"{record['size_bytes'] / 1_000_000:.1f} MB, {len(record['zip_members'])} members",
                flush=True,
            )

    write_manifest(args.manifest, specs, records)
    if len(records) != len(specs):
        print(f"Completed {len(records)}/{len(specs)} quarters; rerun to resume.", file=sys.stderr)
        return 1
    print(f"Completed all {len(specs)} quarters.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
