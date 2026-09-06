"""Build an official English-Japanese drug-name bridge for the formal 264 drugs.

The source is the Japanese Accepted Names for Pharmaceuticals (JAN) database
maintained by Japan's National Institute of Health Sciences. Only exact full-name
or exact salt-stripped English matches are retained; unresolved drugs remain
explicitly unresolved. The raw JADER files are not modified.
"""

from __future__ import annotations

import html
import json
import re
import string
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd
import requests


WORKSPACE_ROOT = next(
    candidate
    for candidate in [*Path(__file__).resolve().parents]
    if (candidate / "02_REPRODUCIBILITY_PROJECT/scripts/run_stage_specific_knowledge_model_gate.py").is_file()
)
PROJECT_ROOT = WORKSPACE_ROOT / "02_REPRODUCIBILITY_PROJECT"
ANALYSIS_ROOT = PROJECT_ROOT / "work/cohort_812_264_model_upgrade_v1"
PREDICTIONS = ANALYSIS_ROOT / "outputs/target_predictions.csv"
OUTPUT = ANALYSIS_ROOT / "outputs/jader_264"

JAN_ENDPOINT = "https://jpdb.nihs.go.jp/jan/DetailList_ja"
JAN_LIST_ENDPOINT = "https://jpdb.nihs.go.jp/jan/SimpleList_ja"
SALT_WORDS = {
    "acetate", "besilate", "besylate", "bitartrate", "bromide", "calcium",
    "citrate", "dihydrate", "dipotassium", "disodium", "fumarate", "gluconate",
    "hemifumarate", "hemihydrate", "hydrobromide", "hydrochloride", "hydrate",
    "lactate", "maleate", "mesilate", "mesylate", "monohydrate", "phosphate",
    "potassium", "sodium", "succinate", "sulfate", "tartrate", "tosilate",
    "tosylate",
}
NON_INGREDIENT_WORDS = {"for", "injection", "anhydrous"}


def normalize_english(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    text = re.sub(r"\([^)]*\)|\[[^]]*\]", " ", text)
    return " ".join(re.findall(r"[a-z0-9]+", text))


def base_english(value: object) -> str:
    words = [word for word in normalize_english(value).split() if word not in NON_INGREDIENT_WORDS]
    while len(words) > 1 and words[-1] in SALT_WORDS:
        words.pop()
    return " ".join(words)


def clean_html(value: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", value)).strip()


def parse_jan_page(content: str) -> list[dict[str, str]]:
    japanese = [
        clean_html(value)
        for value in re.findall(
            r"<span[^>]*font-weight:\s*bold;?[^>]*>(.*?)</span>",
            content,
            flags=re.IGNORECASE | re.DOTALL,
        )
    ]
    english = [
        clean_html(value)
        for value in re.findall(
            r"<span[^>]*font-family:'arial';font-size:smaller;[^>]*>(.*?)</span>",
            content,
            flags=re.IGNORECASE | re.DOTALL,
        )
    ]
    return [
        {"jan_name_ja": ja, "jan_name_en": en}
        for ja, en in zip(japanese, english)
        if ja and en
    ]


def fetch_query(query: str) -> dict[str, Any]:
    url = f"{JAN_ENDPOINT}?keyword={quote(query)}&submit=all_alp%E6%A4%9C%E7%B4%A2"
    try:
        response = requests.get(
            url,
            timeout=30,
            headers={"User-Agent": "JTM-scientific-research/1.0 (JAN identity mapping)"},
        )
        response.raise_for_status()
        # The JAN pages are UTF-8 but the HTTP response does not always declare
        # a charset, so requests otherwise falls back to ISO-8859-1.
        response.encoding = "utf-8"
        return {
            "query": query,
            "url": url,
            "http_status": int(response.status_code),
            "records": parse_jan_page(response.text),
            "error": None,
        }
    except Exception as exc:  # preserve all failures as explicit unresolved queries
        return {
            "query": query,
            "url": url,
            "http_status": None,
            "records": [],
            "error": f"{type(exc).__name__}: {exc}",
        }


def fetch_catalog_letter(letter: str) -> dict[str, Any]:
    url = f"{JAN_LIST_ENDPOINT}?display=jan_name_e_disp&keyword={letter}&submit=all_alp"
    try:
        response = requests.get(
            url,
            timeout=30,
            headers={"User-Agent": "JTM-scientific-research/1.0 (JAN identity mapping)"},
        )
        response.raise_for_status()
        response.encoding = "utf-8"
        names = [
            clean_html(name)
            for _, name in re.findall(
                r'<a\s+href="([^"]*DetailList_ja\?[^"]+)"[^>]*>(.*?)</a>',
                response.text,
                flags=re.IGNORECASE | re.DOTALL,
            )
        ]
        return {
            "letter": letter,
            "url": url,
            "http_status": int(response.status_code),
            "names": sorted({name for name in names if name}),
            "error": None,
        }
    except Exception as exc:
        return {
            "letter": letter,
            "url": url,
            "http_status": None,
            "names": [],
            "error": f"{type(exc).__name__}: {exc}",
        }


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target = pd.read_csv(PREDICTIONS)[
        ["analysis_active_moiety_id", "compound_names"]
    ].copy()
    if len(target) != 264 or not target["analysis_active_moiety_id"].is_unique:
        raise RuntimeError("Expected the formal 264-drug target prediction table")

    target_aliases: dict[str, list[str]] = {}
    for row in target.itertuples(index=False):
        aliases = sorted(
            {
                alias.strip()
                for alias in str(row.compound_names).split("|")
                if alias.strip()
            }
        )
        target_aliases[row.analysis_active_moiety_id] = aliases
    catalog_results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(fetch_catalog_letter, letter): letter
            for letter in string.ascii_uppercase
        }
        for future in as_completed(futures):
            result = future.result()
            catalog_results[result["letter"]] = result
    jan_catalog = sorted(
        {
            name
            for result in catalog_results.values()
            for name in result["names"]
        }
    )
    if not jan_catalog:
        raise RuntimeError("No JAN English-name catalog entries were retrieved")

    catalog_full: dict[str, set[str]] = {}
    catalog_base: dict[str, set[str]] = {}
    for name in jan_catalog:
        catalog_full.setdefault(normalize_english(name), set()).add(name)
        catalog_base.setdefault(base_english(name), set()).add(name)

    target_jan_candidates: dict[str, dict[str, str]] = {}
    for active_id, aliases in target_aliases.items():
        candidates: dict[str, str] = {}
        for alias in aliases:
            full_hits = catalog_full.get(normalize_english(alias), set())
            base_hits = catalog_base.get(base_english(alias), set())
            hits = full_hits if full_hits else base_hits
            method = "exact_jan_english" if full_hits else "exact_salt_stripped_jan_english"
            for name in hits:
                candidates[name] = method
        target_jan_candidates[active_id] = candidates

    selected_jan_names = sorted(
        {
            name
            for candidates in target_jan_candidates.values()
            for name in candidates
        }
    )
    query_results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(fetch_query, query): query for query in selected_jan_names
        }
        for future in as_completed(futures):
            result = future.result()
            query_results[result["query"]] = result

    bridge_rows: list[dict[str, Any]] = []
    status_rows: list[dict[str, Any]] = []
    for active_id, aliases in target_aliases.items():
        accepted: dict[tuple[str, str], dict[str, Any]] = {}
        attempts = []
        for jan_query, catalog_method in target_jan_candidates[active_id].items():
            result = query_results[jan_query]
            attempts.append(
                {
                    "query": jan_query,
                    "http_status": result["http_status"],
                    "record_n": len(result["records"]),
                    "error": result["error"],
                }
            )
            exact_detail_hits = [
                record
                for record in result["records"]
                if normalize_english(record["jan_name_en"])
                == normalize_english(jan_query)
            ]
            for record in exact_detail_hits:
                key = (record["jan_name_ja"], record["jan_name_en"])
                accepted[key] = {
                    "analysis_active_moiety_id": active_id,
                    "compound_names": "|".join(aliases),
                    "target_query_alias": jan_query,
                    "jan_name_ja": record["jan_name_ja"],
                    "jan_name_en": record["jan_name_en"],
                    "jan_match_method": catalog_method,
                    "jan_query_url": result["url"],
                }
        bridge_rows.extend(accepted.values())
        status_rows.append(
            {
                "analysis_active_moiety_id": active_id,
                "compound_names": "|".join(aliases),
                "jan_mapped": bool(accepted),
                "jan_alias_count": len(accepted),
                "query_attempts": json.dumps(attempts, ensure_ascii=False),
            }
        )

    bridge = pd.DataFrame.from_records(bridge_rows)
    status = pd.DataFrame.from_records(status_rows)
    bridge.to_csv(OUTPUT / "jan_target_264_bridge.csv", index=False, encoding="utf-8-sig")
    status.to_csv(OUTPUT / "jan_target_264_status.csv", index=False, encoding="utf-8-sig")
    query_log = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": "NIHS Japanese Accepted Names for Pharmaceuticals (JAN) database",
        "source_url": "https://jpdb.nihs.go.jp/jan/",
        "target_n": 264,
        "jan_catalog_entries": len(jan_catalog),
        "catalog_pages": len(catalog_results),
        "catalog_page_failures": sum(
            result["error"] is not None for result in catalog_results.values()
        ),
        "unique_detail_queries": len(selected_jan_names),
        "successful_http_queries": sum(
            result["http_status"] == 200 for result in query_results.values()
        ),
        "failed_queries": sum(result["error"] is not None for result in query_results.values()),
        "mapped_target_drugs": int(status["jan_mapped"].sum()),
        "unmapped_target_drugs": int((~status["jan_mapped"]).sum()),
        "mapping_rule": "Match against the complete A-Z JAN English-name catalog by exact full name, else exact salt-stripped name; then require an exact English name on the JAN detail page. No fuzzy acceptance.",
        "catalog": list(catalog_results.values()),
        "queries": list(query_results.values()),
    }
    (OUTPUT / "jan_query_log.json").write_text(
        json.dumps(query_log, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in query_log.items()
                if key not in {"queries", "catalog"}
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
