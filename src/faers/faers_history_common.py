#!/usr/bin/env python3
"""Shared, outcome-blind utilities for the historical FDA AERS/FAERS layer."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import date, datetime
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any, Iterator, Mapping
from urllib.parse import urlparse
import zipfile


QUARTER_RE = re.compile(r"^(?P<year>\d{4})Q(?P<quarter>[1-4])$", re.I)
ASCII_LINK_RE = re.compile(
    r'href=["\'](?P<url>https://fis\.fda\.gov/content/Exports/'
    r'(?P<family>aers|faers)_ascii_(?P<year>\d{4})q(?P<quarter>[1-4])\.zip)["\']',
    re.I,
)
POSTED_RE = re.compile(r"posted\s+on\s+([0-9]{1,2}-[A-Za-z]{3}-[0-9]{4})", re.I)
SIZE_RE = re.compile(r"ZIP\s*-\s*([0-9]+(?:\.[0-9]+)?)\s*MB", re.I)


@dataclass(frozen=True)
class PackageSpec:
    quarter: str
    year: int
    quarter_number: int
    ordinal: int
    schema_family: str
    url: str
    filename: str
    period_start: str
    period_end: str
    official_display_period: str
    official_posted_on: str | None
    advertised_size_mb: float | None
    period_exception: bool
    coverage_status: str
    official_period_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
        handle.flush()
    temporary.replace(path)


def parse_quarter(value: str) -> tuple[int, int]:
    match = QUARTER_RE.fullmatch(value.strip())
    if not match:
        raise ValueError(f"invalid quarter: {value!r}")
    return int(match.group("year")), int(match.group("quarter"))


def quarter_ordinal(year: int, quarter: int) -> int:
    return year * 4 + quarter - 1


def expected_quarters(first: str, last: str) -> list[str]:
    first_year, first_quarter = parse_quarter(first)
    last_year, last_quarter = parse_quarter(last)
    start = quarter_ordinal(first_year, first_quarter)
    stop = quarter_ordinal(last_year, last_quarter)
    if stop < start:
        raise ValueError("last quarter precedes first quarter")
    values: list[str] = []
    for ordinal in range(start, stop + 1):
        year, offset = divmod(ordinal, 4)
        values.append(f"{year:04d}Q{offset + 1}")
    return values


def _quarter_period(year: int, quarter: int) -> tuple[str, str, str]:
    starts = {1: (1, 1), 2: (4, 1), 3: (7, 1), 4: (10, 1)}
    ends = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}
    names = {
        1: "January - March",
        2: "April - June",
        3: "July - September",
        4: "October - December",
    }
    start_month, start_day = starts[quarter]
    end_month, end_day = ends[quarter]
    return (
        date(year, start_month, start_day).isoformat(),
        date(year, end_month, end_day).isoformat(),
        f"{names[quarter]} {year}",
    )


def validate_official_download_url(url: str, source: Mapping[str, Any]) -> None:
    parsed = urlparse(url)
    allowed = urlparse(str(source["allowed_download_origin"]))
    if parsed.scheme != "https" or parsed.netloc.casefold() != allowed.netloc.casefold():
        raise ValueError(f"non-official FAERS origin rejected: {url}")
    prefix = str(source["allowed_download_path_prefix"])
    if not parsed.path.startswith(prefix):
        raise ValueError(f"unexpected official download path rejected: {url}")
    if not re.search(r"/(?:aers|faers)_ascii_\d{4}q[1-4]\.zip$", parsed.path, re.I):
        raise ValueError(f"non-ASCII quarterly package rejected: {url}")


def parse_official_ascii_packages(
    html: str, source: Mapping[str, Any]
) -> list[PackageSpec]:
    """Extract the exact target ASCII links from the FDA page snapshot.

    Period bounds are deterministic calendar metadata.  The single shortened
    2012Q3 legacy period is applied from the protocol's verbatim FDA note.
    """

    wanted = expected_quarters(str(source["first_quarter"]), str(source["last_quarter"]))
    wanted_set = set(wanted)
    found: dict[str, tuple[str, str, int, int, int]] = {}
    for match in ASCII_LINK_RE.finditer(html):
        year = int(match.group("year"))
        quarter = int(match.group("quarter"))
        quarter_id = f"{year:04d}Q{quarter}"
        if quarter_id not in wanted_set:
            continue
        url = match.group("url")
        validate_official_download_url(url, source)
        family = match.group("family").casefold()
        if quarter_id in found and found[quarter_id][0].casefold() != url.casefold():
            raise ValueError(f"multiple official ASCII URLs for {quarter_id}")
        found[quarter_id] = (url, family, match.start(), match.end(), quarter)

    missing = sorted(wanted_set - set(found))
    extra_count = len(found) - len(wanted)
    if missing or extra_count:
        raise ValueError(
            f"FDA page target package mismatch: missing={missing}, extra_count={extra_count}"
        )
    expected_count = int(source["expected_package_count"])
    if len(found) != expected_count:
        raise ValueError(f"expected {expected_count} FDA packages, found {len(found)}")

    legacy_last = quarter_ordinal(*parse_quarter(str(source["legacy_schema_last_quarter"])))
    faers_first = quarter_ordinal(*parse_quarter(str(source["faers_schema_first_quarter"])))
    if faers_first != legacy_last + 1:
        raise ValueError("schema boundary is not contiguous")
    exception = source.get("known_period_exception", {})

    specs: list[PackageSpec] = []
    for index, quarter_id in enumerate(wanted):
        year, quarter = parse_quarter(quarter_id)
        url, family, start_offset, end_offset, _ = found[quarter_id]
        expected_family = (
            "aers"
            if quarter_ordinal(year, quarter) <= legacy_last
            else "faers"
        )
        if family != expected_family:
            raise ValueError(
                f"{quarter_id} has {family} URL but protocol requires {expected_family}"
            )
        period_start, period_end, display = _quarter_period(year, quarter)
        is_exception = quarter_id == str(exception.get("quarter", ""))
        note = ""
        coverage_status = "complete_quarter"
        if is_exception:
            period_start = str(exception["actual_period_start"])
            period_end = str(exception["actual_period_end"])
            note = str(exception["official_note"])
            coverage_status = str(exception.get("coverage_status", "partial_migration_gap"))

        # The relevant <tr> is short; this bounded window avoids accidentally
        # borrowing a posted date or advertised size from a different quarter.
        row_start = html.rfind("<tr", max(0, start_offset - 1200), start_offset)
        row_end = html.find("</tr>", end_offset, min(len(html), end_offset + 1200))
        context = html[row_start if row_start >= 0 else start_offset - 500 : row_end + 5 if row_end >= 0 else end_offset + 500]
        posted_match = POSTED_RE.search(context)
        size_match = SIZE_RE.search(context)
        posted_on: str | None = None
        if posted_match:
            posted_on = datetime.strptime(posted_match.group(1), "%d-%b-%Y").date().isoformat()

        specs.append(
            PackageSpec(
                quarter=quarter_id,
                year=year,
                quarter_number=quarter,
                ordinal=index,
                schema_family=expected_family,
                url=url,
                filename=PurePosixPath(urlparse(url).path).name,
                period_start=period_start,
                period_end=period_end,
                official_display_period=display,
                official_posted_on=posted_on,
                advertised_size_mb=float(size_match.group(1)) if size_match else None,
                period_exception=is_exception,
                coverage_status=coverage_status,
                official_period_note=note,
            )
        )
    return specs


def validate_zip(path: Path) -> list[dict[str, Any]]:
    members: list[dict[str, Any]] = []
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            pure = PurePosixPath(info.filename.replace("\\", "/"))
            if pure.is_absolute() or ".." in pure.parts:
                raise ValueError(f"unsafe ZIP member path: {info.filename}")
            members.append(
                {
                    "name": info.filename,
                    "bytes_uncompressed": int(info.file_size),
                    "bytes_compressed": int(info.compress_size),
                    "crc32": f"{info.CRC:08x}",
                    "is_directory": bool(info.is_dir()),
                }
            )
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"ZIP CRC failure in {bad}")
    return members


def normalize_header(value: Any) -> str:
    text = str(value or "").replace("\ufeff", "").strip().casefold()
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def detect_delimiter(header: bytes) -> str:
    decoded = header.decode("latin-1", errors="strict")
    counts = {delimiter: decoded.count(delimiter) for delimiter in ("$", "~", "\t")}
    delimiter, count = max(counts.items(), key=lambda item: item[1])
    if count < 1:
        raise ValueError(f"unable to detect ASCII delimiter in header: {decoded[:200]!r}")
    return delimiter


def find_table_member(archive: zipfile.ZipFile, table_prefix: str) -> str:
    prefix = table_prefix.casefold()
    candidates = []
    for info in archive.infolist():
        name = PurePosixPath(info.filename.replace("\\", "/")).name
        lowered = name.casefold()
        if not info.is_dir() and lowered.startswith(prefix) and lowered.endswith((".txt", ".asc")):
            candidates.append(info.filename)
    if len(candidates) != 1:
        raise ValueError(
            f"expected one {table_prefix} ASCII member, found {sorted(candidates)}"
        )
    return candidates[0]


def iter_ascii_rows(
    archive: zipfile.ZipFile, member: str
) -> tuple[list[str], Iterator[dict[str, str]]]:
    """Return normalized headers and a streaming row iterator.

    FDA legacy files are byte-oriented and may not be UTF-8.  Latin-1 gives a
    lossless one-byte-to-one-codepoint decode, while newline='' lets the csv
    module handle CRLF safely.
    """

    raw = archive.open(member, "r")
    first = raw.readline()
    delimiter = detect_delimiter(first)
    text = io.TextIOWrapper(raw, encoding="latin-1", errors="strict", newline="")
    header_text = first.decode("latin-1", errors="strict").rstrip("\r\n")
    original_headers = next(csv.reader([header_text], delimiter=delimiter))
    headers = [normalize_header(value) for value in original_headers]
    if len(headers) != len(set(headers)):
        raise ValueError(f"duplicate normalized headers in {member}: {headers}")

    reader = csv.reader(text, delimiter=delimiter)

    def rows() -> Iterator[dict[str, str]]:
        try:
            for values in reader:
                # A trailing delimiter creates one surplus empty field in many
                # legacy rows.  It is harmless and explicitly discarded.
                while len(values) > len(headers) and values[-1] == "":
                    values.pop()
                if len(values) < len(headers):
                    values.extend([""] * (len(headers) - len(values)))
                if len(values) > len(headers):
                    raise ValueError(
                        f"row has {len(values)} values for {len(headers)} columns in {member}"
                    )
                yield {headers[index]: value.strip() for index, value in enumerate(values)}
        finally:
            text.close()

    return headers, rows()


def first_present(row: Mapping[str, Any], *names: str) -> str:
    for name in names:
        value = str(row.get(name, "") or "").strip()
        if value:
            return value
    return ""


def digits_or_none(value: Any) -> int | None:
    text = str(value or "").strip()
    if not text or not text.isdigit():
        return None
    return int(text)


def normalize_fda_date(value: Any) -> str | None:
    text = re.sub(r"[^0-9]", "", str(value or ""))
    if len(text) != 8:
        return None
    try:
        return datetime.strptime(text, "%Y%m%d").date().isoformat()
    except ValueError:
        return None
