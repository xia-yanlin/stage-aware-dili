#!/usr/bin/env python
"""Build the 2004Q1-2025Q4 target-drug FAERS dynamic evidence panel."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.faers.build_faers_ic025_feature_v1 import extract_frozen_terms, normalize_match_text


DEFAULT_DATABASE = ROOT / "dynamic_model_v1/faers_2016_2025/faers_2004_2025_target.sqlite"
DEFAULT_OUTPUT = ROOT / "dynamic_model_v1/data/faers_dili_dynamic_panel_2004_2025.parquet"
DEFAULT_TERM_OUTPUT = ROOT / "dynamic_model_v1/data/faers_hepatic_term_counts_by_era_2004_2025.parquet"
DEFAULT_REPORT = ROOT / "dynamic_model_v1/reports/faers_dili_dynamic_panel_2004_2025_report.json"
OLD_PANEL = ROOT / "dynamic_model_v1/data/faers_dili_visibility_quarter_panel.parquet"
COMPONENTS = ROOT / "work/dilirank_dual_axis_core/faers_evidence_components.parquet"
CONFIG = ROOT / "configs/faers_ic025_feature.json"
JATS = ROOT / "dynamic_model_v1/sources/frontiers_2026_dili_smq47.xml"


QUERY = """
SELECT t.analysis_active_moiety_id,
       l.source_quarter,
       l.case_id,
       r.pt
FROM latest_cases AS l
JOIN target_drugs AS t
  ON t.source_quarter = l.source_quarter
 AND t.report_id = l.report_id
JOIN reactions AS r
  ON r.source_quarter = l.source_quarter
 AND r.report_id = l.report_id
WHERE t.primary_ic_eligible = 1
  AND t.candidate_parent_count = 1
  AND t.component_count = 1
  AND t.unmapped_component_count = 0
ORDER BY t.analysis_active_moiety_id,
         l.source_quarter,
         l.case_id,
         r.pt
"""


def quarters() -> list[str]:
    return [f"{year}Q{quarter}" for year in range(2004, 2026) for quarter in range(1, 5)]


def era(quarter: str) -> str:
    year = int(quarter[:4])
    if year <= 2015:
        return "2004_2015"
    if year <= 2019:
        return "2016_2019"
    if year <= 2024:
        return "2020_2024"
    return "2025"


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def atomic_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def load_terms() -> frozenset[str]:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    contract = config["dependencies"]["publisher_jats"]
    terms, _ = extract_frozen_terms(JATS, contract)
    return frozenset(terms)


def extract_counts(
    database: Path, terms: frozenset[str]
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    total: defaultdict[tuple[str, str], int] = defaultdict(int)
    dili: defaultdict[tuple[str, str], int] = defaultdict(int)
    term_sets: dict[tuple[str, str], set[str]] = defaultdict(set)
    term_counts: defaultdict[tuple[str, str, str], int] = defaultdict(int)
    current_case: tuple[str, str, str] | None = None
    current_terms: set[str] = set()
    reaction_rows = 0

    def flush() -> None:
        nonlocal current_case, current_terms
        if current_case is None:
            return
        identity, quarter, _ = current_case
        key = (identity, quarter)
        total[key] += 1
        if current_terms:
            dili[key] += 1
            term_sets[key].update(current_terms)
            period = era(quarter)
            for term in current_terms:
                term_counts[(identity, period, term)] += 1

    uri = database.resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True, timeout=300)
    try:
        cursor = connection.execute(QUERY)
        while True:
            batch = cursor.fetchmany(100_000)
            if not batch:
                break
            reaction_rows += len(batch)
            for identity_value, quarter_value, case_value, pt_value in batch:
                case = (str(identity_value), str(quarter_value), str(case_value))
                if case != current_case:
                    flush()
                    current_case = case
                    current_terms = set()
                term = normalize_match_text(pt_value)
                if term in terms:
                    current_terms.add(term)
        flush()
    finally:
        connection.close()

    identities = (
        pd.read_parquet(COMPONENTS, columns=["analysis_active_moiety_id"])
        ["analysis_active_moiety_id"]
        .astype(str)
        .sort_values()
        .tolist()
    )
    all_quarters = quarters()
    rows = []
    for identity in identities:
        for quarter_index, quarter in enumerate(all_quarters):
            key = (identity, quarter)
            total_value = total[key]
            dili_value = dili[key]
            rows.append(
                {
                    "analysis_active_moiety_id": identity,
                    "quarter": quarter,
                    "quarter_index": quarter_index,
                    "era": era(quarter),
                    "total_ps_cases": total_value,
                    "dili_ps_cases": dili_value,
                    "non_dili_ps_cases": total_value - dili_value,
                    "dili_pt_breadth_quarter": len(term_sets[key]),
                }
            )

    ordered_eras = ["2004_2015", "2016_2019", "2020_2024", "2025"]
    ordered_terms = sorted(terms)
    term_rows = [
        {
            "analysis_active_moiety_id": identity,
            "era": period,
            "hepatic_term_id": term_index + 1,
            "hepatic_term": term,
            "case_count": term_counts[(identity, period, term)],
        }
        for identity in identities
        for period in ordered_eras
        for term_index, term in enumerate(ordered_terms)
    ]
    return pd.DataFrame(rows), pd.DataFrame(term_rows), reaction_rows


def add_dynamic_features(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.sort_values(["analysis_active_moiety_id", "quarter_index"]).reset_index(drop=True)
    grouped = panel.groupby("analysis_active_moiety_id", sort=False)
    for column in ("total_ps_cases", "dili_ps_cases", "non_dili_ps_cases"):
        panel[f"cumulative_{column}"] = grouped[column].cumsum()
        for window in (4, 8):
            panel[f"rolling_{window}q_{column}"] = (
                grouped[column]
                .rolling(window, min_periods=1)
                .sum()
                .reset_index(level=0, drop=True)
            )

    global_rate = (panel["dili_ps_cases"].sum() + 0.5) / (panel["total_ps_cases"].sum() + 1.0)
    prior_strength = 20.0
    panel["quarter_dili_fraction_eb"] = (
        panel["dili_ps_cases"] + global_rate * prior_strength
    ) / (panel["total_ps_cases"] + prior_strength)
    panel["cumulative_dili_fraction_eb"] = (
        panel["cumulative_dili_ps_cases"] + global_rate * prior_strength
    ) / (panel["cumulative_total_ps_cases"] + prior_strength)
    panel["log1p_total_ps_cases"] = np.log1p(panel["total_ps_cases"])
    panel["log1p_dili_ps_cases"] = np.log1p(panel["dili_ps_cases"])
    return panel


def validate(panel: pd.DataFrame) -> dict:
    counts = panel.groupby("analysis_active_moiety_id")["quarter"].size()
    if len(counts) != 479 or counts.nunique() != 1 or int(counts.iloc[0]) != 88:
        raise RuntimeError("Extended panel is not balanced at 479 drugs x 88 quarters")
    if (panel["dili_ps_cases"] > panel["total_ps_cases"]).any():
        raise RuntimeError("A DILI-specific count exceeds its total count")

    old = pd.read_parquet(OLD_PANEL)[
        ["analysis_active_moiety_id", "quarter", "total_ps_cases", "dili_ps_cases"]
    ].rename(
        columns={"total_ps_cases": "old_total", "dili_ps_cases": "old_dili"}
    )
    rebuilt_old_period = panel[panel["quarter_index"] < 48].merge(
        old, on=["analysis_active_moiety_id", "quarter"], validate="one_to_one"
    )
    total_difference = rebuilt_old_period["total_ps_cases"] - rebuilt_old_period["old_total"]
    dili_difference = rebuilt_old_period["dili_ps_cases"] - rebuilt_old_period["old_dili"]

    return {
        "parents": int(panel["analysis_active_moiety_id"].nunique()),
        "rows": int(len(panel)),
        "quarters_per_parent": 88,
        "total_ps_cases": int(panel["total_ps_cases"].sum()),
        "dili_ps_cases": int(panel["dili_ps_cases"].sum()),
        "parents_with_any_dili_case": int(
            panel.groupby("analysis_active_moiety_id")["dili_ps_cases"].sum().gt(0).sum()
        ),
        "pre2016_cells_changed_after_adding_later_case_versions_total": int(total_difference.ne(0).sum()),
        "pre2016_cells_changed_after_adding_later_case_versions_dili": int(dili_difference.ne(0).sum()),
        "pre2016_net_total_case_difference": int(total_difference.sum()),
        "pre2016_net_dili_case_difference": int(dili_difference.sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--term-output", type=Path, default=DEFAULT_TERM_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    terms = load_terms()
    panel, term_counts, reaction_rows = extract_counts(args.database, terms)
    panel = add_dynamic_features(panel)
    metrics = validate(panel)
    report = {
        "build_id": "faers_dili_dynamic_panel_2004_2025_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_period": ["2004Q1", "2025Q4"],
        "hepatic_term_count": len(terms),
        "joined_reaction_rows_scanned": reaction_rows,
        "metrics": metrics,
        "output": str(args.output.resolve()),
        "term_output": str(args.term_output.resolve()),
    }
    atomic_parquet(panel, args.output)
    atomic_parquet(term_counts, args.term_output)
    atomic_json(report, args.report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
