#!/usr/bin/env python
"""Assemble prespecified static, dynamic, context and phenotype feature blocks."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


WORKSPACE = next(
    p for p in [*Path(__file__).resolve().parents]
    if (p / "02_REPRODUCIBILITY_PROJECT/scripts").is_dir()
)
PROJECT = WORKSPACE / "02_REPRODUCIBILITY_PROJECT"
ROOT = PROJECT / "work/cohort_812_264_full_feature_upgrade_v2"
OUTPUT = ROOT / "outputs"

CORE = ["raw_dili_log_rate", "log_observed_dili", "log_total_cases"]
PV = [
    "log_ror_haldane", "log_ror_lower95", "log_prr_haldane", "ic_expected",
    "ic025", "log_observed_expected_shrunk",
]


def atomic_json(value: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(path.stem + ".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def slope(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        return 0.0
    x = np.linspace(-1.0, 1.0, len(values))
    return float(np.polyfit(x, values, 1)[0])


def smoothed_log_rate(events: float, total: float, prior: float, strength: float) -> float:
    return float(math.log((events + prior * strength) / (total + strength)))


def burst_ratio(recent: np.ndarray, history: np.ndarray) -> float:
    recent = np.asarray(recent, float)
    history = np.asarray(history, float)
    baseline = float(np.median(history)) if len(history) else 0.0
    return float((float(recent.max()) + 0.5) / (baseline + 0.5)) if len(recent) else 1.0


def z_shift(recent: np.ndarray, history: np.ndarray) -> float:
    recent = np.asarray(recent, float)
    history = np.asarray(history, float)
    if not len(recent) or not len(history):
        return 0.0
    return float((recent.mean() - history.mean()) / max(history.std(ddof=0), 1.0))


def panel_features(panel: pd.DataFrame, prior: float) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for identity, group in panel.groupby("analysis_active_moiety_id", sort=True):
        group = group.sort_values("quarter_index").reset_index(drop=True)
        total = group["total_ps_cases"].to_numpy(float)
        dili = group["dili_ps_cases"].to_numpy(float)
        version_total = group["version_total_ps_cases"].to_numpy(float)
        version_dili = group["version_dili_ps_cases"].to_numpy(float)
        final_total = float(total.sum())
        final_dili = float(dili.sum())
        active = np.flatnonzero(total > 0)
        dili_active = np.flatnonzero(dili > 0)
        values: dict[str, Any] = {
            "analysis_active_moiety_id": str(identity),
            "active_history_quarters": float(len(group) - active[0]) if len(active) else 0.0,
            "quarters_since_first_ps": float(len(group) - 1 - active[0]) if len(active) else float(len(group)),
            "quarters_since_first_dili": float(len(group) - 1 - dili_active[0]) if len(dili_active) else float(len(group)),
            "quarters_since_last_dili": float(len(group) - 1 - dili_active[-1]) if len(dili_active) else float(len(group)),
            "ps_active_fraction_history": float(np.mean(total > 0)),
            "dili_active_fraction_history": float(np.mean(dili > 0)),
            "mean_quarterly_total_active": float(total[total > 0].mean()) if np.any(total > 0) else 0.0,
            "cv_quarterly_total_active": float(total[total > 0].std() / max(total[total > 0].mean(), 1.0)) if np.any(total > 0) else 0.0,
            "max_quarter_total_share": float(total.max() / max(final_total, 1.0)),
            "max_quarter_dili_share": float(dili.max() / max(final_dili, 1.0)),
            "selected_version_total_fraction": float(version_total.sum() / max(final_total, 1.0)),
            "selected_version_dili_fraction": float(version_dili.sum() / max(final_dili, 1.0)),
        }
        for width in (4, 8, 12, 16):
            recent_total = total[-width:]
            recent_dili = dili[-width:]
            previous_total = total[-2 * width : -width]
            previous_dili = dili[-2 * width : -width]
            history_total = total[: -width]
            history_dili = dili[: -width]
            n_total, n_dili = float(recent_total.sum()), float(recent_dili.sum())
            p_total, p_dili = float(previous_total.sum()), float(previous_dili.sum())
            values.update(
                {
                    f"recent{width}_log_total": float(np.log1p(n_total)),
                    f"recent{width}_log_dili": float(np.log1p(n_dili)),
                    f"recent{width}_log_rate": smoothed_log_rate(n_dili, n_total, prior, 20.0),
                    f"previous{width}_log_rate": smoothed_log_rate(p_dili, p_total, prior, 20.0),
                    f"recent{width}_rate_change": smoothed_log_rate(n_dili, n_total, prior, 20.0)
                    - smoothed_log_rate(p_dili, p_total, prior, 20.0),
                    f"recent{width}_dili_growth": float(np.log1p(n_dili) - np.log1p(p_dili)),
                    f"recent{width}_volume_growth": float(np.log1p(n_total) - np.log1p(p_total)),
                    f"recent{width}_volume_share": float(n_total / max(final_total, 1.0)),
                    f"recent{width}_dili_share": float(n_dili / max(final_dili, 1.0)),
                    f"recent{width}_active_fraction": float(np.mean(recent_total > 0)),
                    f"recent{width}_dili_active_fraction": float(np.mean(recent_dili > 0)),
                    f"recent{width}_total_slope": slope(np.log1p(recent_total)),
                    f"recent{width}_dili_slope": slope(np.log1p(recent_dili)),
                    f"recent{width}_rate_slope": slope(
                        np.log((recent_dili + prior * 5.0) / (recent_total + 5.0))
                    ),
                    f"recent{width}_total_burst": burst_ratio(recent_total, history_total),
                    f"recent{width}_dili_burst": burst_ratio(recent_dili, history_dili),
                    f"recent{width}_total_zshift": z_shift(recent_total, history_total),
                    f"recent{width}_dili_zshift": z_shift(recent_dili, history_dili),
                    f"recent{width}_version_log_total": float(np.log1p(version_total[-width:].sum())),
                    f"recent{width}_version_log_dili": float(np.log1p(version_dili[-width:].sum())),
                    f"recent{width}_pt_diversity_mean": float(
                        group["quarterly_hepatic_pt_diversity"].tail(width).mean()
                    ),
                    f"recent{width}_pt_breadth_mean": float(
                        group["mean_hepatic_pt_breadth"].tail(width).mean()
                    ),
                }
            )
        rows.append(values)
    return pd.DataFrame(rows)


def context_recent_features(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.loc[panel["time_axis"].eq("first_case_visibility")].copy()
    rows: list[dict[str, Any]] = []
    numerators = ["serious", "death", "hospital", "life_threat", "hcp", "consumer", "us"]
    for identity, group in panel.groupby("analysis_active_moiety_id", sort=True):
        group = group.sort_values("quarter_index")
        values: dict[str, Any] = {"analysis_active_moiety_id": str(identity)}
        max_quarter = int(group["quarter_index"].max())
        for width in (8, 16):
            recent = group.loc[group["quarter_index"].ge(max_quarter - width + 1)]
            n = float(recent["n_cases"].sum())
            nd = float(recent["n_dili"].sum())
            values[f"context_recent{width}_log_cases"] = float(np.log1p(n))
            values[f"context_recent{width}_log_dili"] = float(np.log1p(nd))
            for column in numerators:
                values[f"context_recent{width}_{column}_fraction_all"] = float(recent[column].sum() / max(n, 1.0))
                values[f"context_recent{width}_{column}_fraction_dili"] = float(recent[f"dili_{column}"].sum() / max(nd, 1.0))
            values[f"context_recent{width}_completeness_all"] = float(
                recent["completeness_sum"].sum() / max(5.0 * n, 1.0)
            )
            values[f"context_recent{width}_completeness_dili"] = float(
                recent["dili_completeness_sum"].sum() / max(5.0 * nd, 1.0)
            )
        rows.append(values)
    return pd.DataFrame(rows)


def build(name: str, prior: float) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    analysis = pd.read_parquet(OUTPUT / f"{name}_strict_snapshot_analysis.parquet")
    panel = pd.read_parquet(OUTPUT / f"{name}_strict_snapshot_quarter_panel.parquet")
    context = pd.read_parquet(OUTPUT / f"{name}_report_context_features.parquet")
    context_panel = pd.read_parquet(OUTPUT / f"{name}_report_context_quarter_panel.parquet")
    dynamic = panel_features(panel, prior)
    recent_context = context_recent_features(context_panel)
    frame = analysis.merge(dynamic, on="analysis_active_moiety_id", validate="one_to_one")
    frame = frame.merge(context, on="analysis_active_moiety_id", validate="one_to_one")
    frame = frame.merge(recent_context, on="analysis_active_moiety_id", validate="one_to_one")
    frame["log_observed_expected_shrunk"] = np.log(frame["observed_expected_shrunk"].clip(lower=1e-12))

    metadata = [
        "analysis_active_moiety_id", "state", "compound_names", "ltkb_ids",
        "identity_type", "parent_structure_id", "registry_drug_ids", "label_v1",
        "label_v2", "label_v1_conflict", "label_v2_conflict", "alias_rows",
        "quarter", "quarter_index",
    ]
    phenotype = [
        column for column in frame.columns
        if column.startswith("hepatic_")
        or column.startswith("explicit_")
        or column.startswith("severe_")
        or column.startswith("acute_focused_")
        or column in {"total_dili_cases"}
        or "pt_diversity" in column
        or "pt_breadth" in column
    ]
    context_columns = [
        column for column in frame.columns
        if column.startswith("context_")
        or column.endswith("_fraction_all")
        or column.endswith("_fraction_dili")
        or column.startswith("mean_age_")
        or column.startswith("female_fraction_")
        or column.startswith("mean_completeness_")
    ]
    static_exclusions = set(metadata + CORE + PV + phenotype + context_columns)
    dynamic_columns = [
        column for column in frame.columns
        if column not in static_exclusions
        and column not in {
            "total_ps_cases", "dili_ps_cases", "cumulative_total_ps_cases",
            "cumulative_dili_ps_cases", "a_dili_exposed", "b_other_exposed",
            "c_dili_unexposed", "d_other_unexposed", "background_N",
            "background_dili", "ror_haldane", "prr_haldane",
            "observed_expected_shrunk", "n_cases", "n_dili",
        }
        and pd.api.types.is_numeric_dtype(frame[column])
    ]
    blocks = {
        "core": CORE,
        "pv": PV,
        "dynamic": sorted(set(dynamic_columns)),
        "context": sorted(set(context_columns)),
        "phenotype": sorted(set(phenotype)),
    }
    feature_columns = sorted(set(sum(blocks.values(), [])))
    if frame[feature_columns].isna().any().any():
        missing = frame[feature_columns].isna().sum()
        raise RuntimeError(f"Missing feature values: {missing[missing.gt(0)].to_dict()}")
    if not np.isfinite(frame[feature_columns].to_numpy(float)).all():
        raise RuntimeError("Non-finite feature values")
    ordered_meta = [column for column in metadata if column in frame.columns]
    return frame[ordered_meta + feature_columns].copy(), blocks


def main() -> int:
    source_analysis = pd.read_parquet(OUTPUT / "source_strict_snapshot_analysis.parquet")
    prior = float(
        source_analysis["cumulative_dili_ps_cases"].sum()
        / source_analysis["cumulative_total_ps_cases"].sum()
    )
    source, source_blocks = build("source", prior)
    target, target_blocks = build("target", prior)
    if source_blocks != target_blocks:
        raise RuntimeError("Source and target feature block schemas differ")
    if len(source) != 812 or len(target) != 264:
        raise RuntimeError("Frozen matrix row counts changed")
    feature_columns = sorted(set(sum(source_blocks.values(), [])))
    if list(source[feature_columns].columns) != list(target[feature_columns].columns):
        raise RuntimeError("Source and target feature order differs")
    atomic_parquet(source, OUTPUT / "source_feature_matrix.parquet")
    atomic_parquet(target, OUTPUT / "target_feature_matrix.parquet")
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_rows": len(source),
        "target_rows": len(target),
        "source_state_counts": {str(k): int(v) for k, v in source["state"].value_counts().sort_index().items()},
        "target_state_counts": {str(k): int(v) for k, v in target["state"].value_counts().sort_index().items()},
        "source_smoothing_prior": prior,
        "blocks": source_blocks,
        "block_sizes": {name: len(values) for name, values in source_blocks.items()},
        "total_unique_features": len(feature_columns),
        "no_missing_or_infinite_values": True,
    }
    atomic_json(report, OUTPUT / "feature_matrix_manifest.json")
    print(json.dumps({key: report[key] for key in ["source_rows", "target_rows", "block_sizes", "total_unique_features"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
