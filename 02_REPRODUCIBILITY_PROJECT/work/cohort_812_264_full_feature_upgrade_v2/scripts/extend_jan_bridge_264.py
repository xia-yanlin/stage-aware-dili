#!/usr/bin/env python
"""Extend the JAN bridge by exact active-base matching of official JAN names."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import unicodedata

import pandas as pd


WORKSPACE = next(
    path for path in [*Path(__file__).resolve().parents]
    if (path / "02_REPRODUCIBILITY_PROJECT/scripts").is_dir()
)
PROJECT = WORKSPACE / "02_REPRODUCIBILITY_PROJECT"
OLD_SCRIPT = PROJECT / "work/cohort_812_264_model_upgrade_v1/scripts"
if str(OLD_SCRIPT) not in sys.path:
    sys.path.insert(0, str(OLD_SCRIPT))

from build_jan_bridge_264 import fetch_query, normalize_english


ROOT = PROJECT / "work/cohort_812_264_full_feature_upgrade_v2"
TARGET = ROOT / "outputs/target_feature_matrix.parquet"
JADER = PROJECT / "work/cohort_812_264_model_upgrade_v1/outputs/jader_264"
BRIDGE = JADER / "jan_target_264_bridge.csv"
STATUS = JADER / "jan_target_264_status.csv"
QUERY_LOG = JADER / "jan_query_log.json"

SUFFIX_PHRASES = {
    ("fumaric", "acid"),
    ("methanesulfonate",),
    ("dihydrochloride",),
    ("diphosphate",),
    ("dimaleate",),
    ("diaspartate",),
    ("s", "malate"),
    ("acetonate",),
    ("ethanolate",),
    ("meglumine",),
    ("tromethamine",),
    ("camsilate",),
    ("camsylate",),
    ("maleate",),
    ("malate",),
    ("mesilate",),
    ("mesylate",),
    ("tosilate",),
    ("tosylate",),
    ("succinate",),
    ("fumarate",),
    ("phosphate",),
    ("hydrochloride",),
    ("bromide",),
    ("oxalate",),
    ("tartrate",),
    ("sulfate",),
    ("acetate",),
    ("sodium",),
    ("potassium",),
    ("calcium",),
    ("monohydrate",),
    ("dihydrate",),
    ("hydrate",),
}


def active_base(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    text = re.sub(r"\([^)]*\)|\[[^]]*\]", " ", text)
    words = re.findall(r"[a-z0-9]+", text)
    changed = True
    while changed and len(words) > 1:
        changed = False
        for phrase in sorted(SUFFIX_PHRASES, key=len, reverse=True):
            if len(words) > len(phrase) and tuple(words[-len(phrase):]) == phrase:
                words = words[:-len(phrase)]
                changed = True
                break
    return " ".join(words)


def main() -> int:
    target = pd.read_parquet(TARGET, columns=["analysis_active_moiety_id", "compound_names"])
    bridge = pd.read_csv(BRIDGE, encoding="utf-8-sig")
    status = pd.read_csv(STATUS, encoding="utf-8-sig")
    log = json.loads(QUERY_LOG.read_text(encoding="utf-8"))
    catalog = sorted({name for page in log["catalog"] for name in page.get("names", [])})
    catalog_by_base: dict[str, set[str]] = {}
    for name in catalog:
        catalog_by_base.setdefault(active_base(name), set()).add(name)
    mapped = set(bridge["analysis_active_moiety_id"])
    candidates: dict[str, tuple[str, str]] = {}
    candidate_rows = []
    for row in target.itertuples(index=False):
        if row.analysis_active_moiety_id in mapped:
            continue
        names = set()
        aliases = [alias.strip() for alias in str(row.compound_names).split("|") if alias.strip()]
        for alias in aliases:
            names.update(catalog_by_base.get(active_base(alias), set()))
        method = "unique_exact_active_base_official_jan_english"
        if len(names) == 1:
            jan_name = next(iter(names))
            candidates[row.analysis_active_moiety_id] = (jan_name, "|".join(aliases))
        candidate_rows.append({
            "analysis_active_moiety_id": row.analysis_active_moiety_id,
            "compound_names": "|".join(aliases),
            "active_bases": "|".join(sorted({active_base(alias) for alias in aliases})),
            "official_jan_candidate_names": "|".join(sorted(names)),
            "candidate_count": len(names),
            "candidate_method": method if len(names) == 1 else "ambiguous_or_absent",
        })
    query_names = sorted({value[0] for value in candidates.values()})
    query_results = {}
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(fetch_query, name): name for name in query_names}
        for future in as_completed(futures):
            query_results[futures[future]] = future.result()
    additions = []
    for active_id, (jan_query, aliases) in candidates.items():
        result = query_results[jan_query]
        exact = [
            record for record in result["records"]
            if normalize_english(record["jan_name_en"]) == normalize_english(jan_query)
        ]
        for record in exact:
            additions.append({
                "analysis_active_moiety_id": active_id,
                "compound_names": aliases,
                "target_query_alias": jan_query,
                "jan_name_ja": record["jan_name_ja"],
                "jan_name_en": record["jan_name_en"],
                "jan_match_method": "unique_exact_active_base_official_jan_english",
                "jan_query_url": result["url"],
            })
    addition_frame = pd.DataFrame(additions)
    if not (JADER / "jan_target_264_bridge_v1_exact.csv").exists():
        bridge.to_csv(JADER / "jan_target_264_bridge_v1_exact.csv", index=False, encoding="utf-8-sig")
        status.to_csv(JADER / "jan_target_264_status_v1_exact.csv", index=False, encoding="utf-8-sig")
    extended = pd.concat([bridge, addition_frame], ignore_index=True).drop_duplicates(
        ["analysis_active_moiety_id", "jan_name_ja", "jan_name_en"]
    )
    mapped_extended = set(extended["analysis_active_moiety_id"])
    status_extended = target.copy()
    status_extended["jan_mapped"] = status_extended["analysis_active_moiety_id"].isin(mapped_extended)
    counts = extended.groupby("analysis_active_moiety_id").size()
    status_extended["jan_alias_count"] = status_extended["analysis_active_moiety_id"].map(counts).fillna(0).astype(int)
    status_extended["mapping_version"] = "v2_exact_full_salt_or_unique_active_base"
    extended.to_csv(BRIDGE, index=False, encoding="utf-8-sig")
    status_extended.to_csv(STATUS, index=False, encoding="utf-8-sig")
    pd.DataFrame(candidate_rows).to_csv(JADER / "jan_active_base_extension_candidates.csv", index=False, encoding="utf-8-sig")
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "old_mapped_n": int(len(mapped)),
        "unique_active_base_candidates": len(candidates),
        "successful_official_detail_additions": int(addition_frame["analysis_active_moiety_id"].nunique()) if len(addition_frame) else 0,
        "new_mapped_n": int(len(mapped_extended)),
        "remaining_unmapped_n": int(264 - len(mapped_extended)),
        "added_drugs": addition_frame.to_dict(orient="records"),
        "failed_queries": {
            name: result["error"] for name, result in query_results.items() if result["error"] is not None
        },
        "acceptance_rule": (
            "An unresolved target and a complete-catalog JAN English name must reduce to one identical active base "
            "after removal of explicit terminal salt/solvate phrases; the catalog hit must be unique and the official "
            "JAN detail page must return that exact English name."
        ),
        "no_fuzzy_acceptance": True,
    }
    (JADER / "jan_active_base_extension_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
