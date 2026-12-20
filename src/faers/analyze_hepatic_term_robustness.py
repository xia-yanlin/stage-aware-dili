#!/usr/bin/env python
"""Test whether convergence enrichment is driven by individual hepatic terms."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import fisher_exact


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.faers.build_faers_2004_2025_dynamic_panel import QUERY, load_terms
from src.faers.build_faers_ic025_feature_v1 import normalize_match_text


DATABASE = ROOT / "dynamic_model_v1/faers_2016_2025/faers_2004_2025_target.sqlite"
PANEL = ROOT / "dynamic_model_v1/data/faers_dili_dynamic_panel_2004_2025.parquet"
SCORES = ROOT / "dynamic_model_v1/model_results/dynamic_state_space_drug_scores.parquet"
OUTPUT_DIR = ROOT / "dynamic_model_v1/model_results"


def extract_case_masks(
    identities: list[str], terms: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    identity_index = {identity: index for index, identity in enumerate(identities)}
    quarter_index = {
        f"{year}Q{quarter}": (year - 2004) * 4 + quarter - 1
        for year in range(2004, 2026)
        for quarter in range(1, 5)
    }
    term_bit = {term: np.uint64(1) << np.uint64(index) for index, term in enumerate(terms)}
    drug_values: list[int] = []
    quarter_values: list[int] = []
    mask_values: list[np.uint64] = []
    current_case: tuple[str, str, str] | None = None
    current_mask = np.uint64(0)

    def flush() -> None:
        nonlocal current_case, current_mask
        if current_case is None:
            return
        identity, quarter, _ = current_case
        index = quarter_index[quarter]
        if 32 <= index < 84:
            drug_values.append(identity_index[identity])
            quarter_values.append(index)
            mask_values.append(current_mask)

    connection = sqlite3.connect(DATABASE.resolve().as_uri() + "?mode=ro", uri=True, timeout=300)
    try:
        cursor = connection.execute(QUERY)
        while True:
            rows = cursor.fetchmany(100_000)
            if not rows:
                break
            for identity_value, quarter_value, case_value, pt_value in rows:
                case = (str(identity_value), str(quarter_value), str(case_value))
                if case != current_case:
                    flush()
                    current_case = case
                    current_mask = np.uint64(0)
                term = normalize_match_text(pt_value)
                bit = term_bit.get(term)
                if bit is not None:
                    current_mask |= bit
        flush()
    finally:
        connection.close()

    drugs = np.asarray(drug_values, dtype=np.int32)
    quarters = np.asarray(quarter_values, dtype=np.int16)
    masks = np.asarray(mask_values, dtype=np.uint64)
    term_case_counts = np.asarray(
        [np.sum((masks & (np.uint64(1) << np.uint64(index))) != 0) for index in range(len(terms))],
        dtype=np.int64,
    )
    return drugs, quarters, masks, term_case_counts


def counts_for_mask(
    drug_index: np.ndarray,
    quarter_index: np.ndarray,
    case_masks: np.ndarray,
    retained_mask: np.uint64,
    n_drugs: int,
) -> tuple[np.ndarray, np.ndarray]:
    is_dili = (case_masks & retained_mask) != 0
    pre = np.bincount(
        drug_index[is_dili & (quarter_index < 48)], minlength=n_drugs
    )
    post = np.bincount(
        drug_index[is_dili & (quarter_index >= 48)], minlength=n_drugs
    )
    return pre.astype(float), post.astype(float)


def evidence_change(
    pre_event: np.ndarray,
    post_event: np.ndarray,
    pre_total: np.ndarray,
    post_total: np.ndarray,
) -> np.ndarray:
    pre_fraction = (pre_event + 0.5) / (pre_total + 1.0)
    post_fraction = (post_event + 0.5) / (post_total + 1.0)
    return logit(post_fraction) - logit(pre_fraction)


def gate_result(
    scores: pd.DataFrame,
    outcome: np.ndarray,
    structure_high: np.ndarray,
    change: np.ndarray,
) -> dict[str, object]:
    series = pd.Series(change, index=scores.index)
    threshold = series.groupby(scores["old_label_stratum"]).transform("median")
    gate = structure_high & (change >= threshold.to_numpy(float))
    event_gate = int(outcome[gate].sum())
    event_other = int(outcome[~gate].sum())
    table = [
        [event_gate, int(gate.sum() - event_gate)],
        [event_other, int((~gate).sum() - event_other)],
    ]
    odds_ratio, p_value = fisher_exact(table)
    return {
        "gate_drugs": int(gate.sum()),
        "gate_revisions": event_gate,
        "gate_revision_rate": float(outcome[gate].mean()),
        "other_revision_rate": float(outcome[~gate].mean()),
        "odds_ratio": float(odds_ratio),
        "fisher_p": float(p_value),
        "contingency": table,
    }


def semantic_masks(terms: list[str]) -> dict[str, np.uint64]:
    def include(selected: list[str]) -> np.uint64:
        mask = np.uint64(0)
        for index, term in enumerate(terms):
            if term in selected:
                mask |= np.uint64(1) << np.uint64(index)
        return mask

    explicit = [
        term
        for term in terms
        if (
            "injury" in term
            or "hepatotoxicity" in term
            or term in {"hepatitis toxic", "hepatic necrosis"}
        )
    ]
    acute_severe = [
        term
        for term in terms
        if term
        in {
            "hepatic failure",
            "acute hepatic failure",
            "subacute hepatic failure",
            "hepatic encephalopathy",
            "hepatic necrosis",
            "hepatitis fulminant",
            "liver transplant",
            "coma hepatic",
            "hepatorenal syndrome",
            "hepatorenal failure",
        }
    ]
    chronic_or_neoplastic_tokens = (
        "ascites",
        "cirrhosis",
        "cancer",
        "carcinoma",
        "neoplasm",
        "cyst",
        "haemangioma",
        "focal nodular",
        "steatosis",
        "steatohepatitis",
        "fibrosis",
        "varices",
    )
    acute_focused = [
        term for term in terms if not any(token in term for token in chronic_or_neoplastic_tokens)
    ]
    return {
        "explicit_injury_terms": include(explicit),
        "acute_severe_outcome_terms": include(acute_severe),
        "exclude_chronic_neoplastic_background": include(acute_focused),
    }


def main() -> int:
    scores = pd.read_parquet(SCORES).sort_values("analysis_active_moiety_id").reset_index(drop=True)
    identities = scores["analysis_active_moiety_id"].astype(str).tolist()
    outcome = scores["revision_event"].to_numpy(int)
    structure_threshold = scores.groupby("old_label_stratum")["structure_z"].transform("median")
    structure_high = scores["structure_z"].to_numpy(float) >= structure_threshold.to_numpy(float)
    terms = sorted(load_terms())
    drug_index, quarter_index, case_masks, term_case_counts = extract_case_masks(identities, terms)

    panel = pd.read_parquet(PANEL)
    pre_total = (
        panel[(panel["quarter_index"] >= 32) & (panel["quarter_index"] < 48)]
        .groupby("analysis_active_moiety_id")["total_ps_cases"]
        .sum()
        .reindex(identities)
        .to_numpy(float)
    )
    post_total = (
        panel[(panel["quarter_index"] >= 48) & (panel["quarter_index"] < 84)]
        .groupby("analysis_active_moiety_id")["total_ps_cases"]
        .sum()
        .reindex(identities)
        .to_numpy(float)
    )
    all_mask = (np.uint64(1) << np.uint64(len(terms))) - np.uint64(1)
    pre_all, post_all = counts_for_mask(
        drug_index, quarter_index, case_masks, all_mask, len(identities)
    )
    original = gate_result(
        scores,
        outcome,
        structure_high,
        evidence_change(pre_all, post_all, pre_total, post_total),
    )

    leave_one_out = []
    for index, term in enumerate(terms):
        retained = all_mask & ~(np.uint64(1) << np.uint64(index))
        pre, post = counts_for_mask(
            drug_index, quarter_index, case_masks, retained, len(identities)
        )
        result = gate_result(
            scores,
            outcome,
            structure_high,
            evidence_change(pre, post, pre_total, post_total),
        )
        leave_one_out.append(
            {"excluded_term": term, "term_case_count": int(term_case_counts[index]), **result}
        )

    frequency_order = np.argsort(-term_case_counts)
    top_k = []
    for k in (1, 3, 5, 10):
        retained = all_mask
        excluded = []
        for index in frequency_order[:k]:
            retained &= ~(np.uint64(1) << np.uint64(index))
            excluded.append(terms[int(index)])
        pre, post = counts_for_mask(
            drug_index, quarter_index, case_masks, retained, len(identities)
        )
        result = gate_result(
            scores,
            outcome,
            structure_high,
            evidence_change(pre, post, pre_total, post_total),
        )
        top_k.append({"excluded_top_k": k, "excluded_terms": excluded, **result})

    semantic = {}
    for name, retained in semantic_masks(terms).items():
        pre, post = counts_for_mask(
            drug_index, quarter_index, case_masks, retained, len(identities)
        )
        semantic[name] = {
            "retained_term_count": int(int(retained).bit_count()),
            "pre_dili_cases": int(pre.sum()),
            "post_dili_cases": int(post.sum()),
            **gate_result(
                scores,
                outcome,
                structure_high,
                evidence_change(pre, post, pre_total, post_total),
            ),
        }

    leave_frame = pd.DataFrame(leave_one_out).sort_values("fisher_p", ignore_index=True)
    report = {
        "analysis_id": "hepatic_term_robustness_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "case_level_input": {
            "cases_in_2012_2024_windows": int(len(case_masks)),
            "cases_with_any_of_47_terms": int(np.sum(case_masks != 0)),
            "terms": len(terms),
        },
        "original_47_term_result": original,
        "leave_one_term_out_summary": {
            "analyses": len(leave_frame),
            "minimum_odds_ratio": float(leave_frame["odds_ratio"].min()),
            "maximum_fisher_p": float(leave_frame["fisher_p"].max()),
            "all_odds_ratios_above_one": bool((leave_frame["odds_ratio"] > 1).all()),
            "all_fisher_p_below_0_05": bool((leave_frame["fisher_p"] < 0.05).all()),
            "least_favorable_exclusion": leave_frame.sort_values(
                ["odds_ratio", "fisher_p"]
            ).iloc[0].to_dict(),
        },
        "exclude_most_frequent_terms": top_k,
        "semantic_subset_sensitivity": semantic,
        "interpretation": "Leave-one-out tests whether any single SMQ preferred term creates the convergence result; semantic subsets test narrower clinical meanings without selecting terms from revision outcomes.",
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    temporary_csv = OUTPUT_DIR / "hepatic_term_leave_one_out.tmp.csv"
    leave_frame.to_csv(temporary_csv, index=False)
    os.replace(temporary_csv, OUTPUT_DIR / "hepatic_term_leave_one_out.csv")
    temporary_json = OUTPUT_DIR / "hepatic_term_robustness_report.json.tmp"
    temporary_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary_json, OUTPUT_DIR / "hepatic_term_robustness_report.json")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
