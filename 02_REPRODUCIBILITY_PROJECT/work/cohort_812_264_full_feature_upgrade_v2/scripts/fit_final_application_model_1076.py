#!/usr/bin/env python
"""Refit the locked full CatBoost on all 1,076 labelled drugs for application."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


WORKSPACE = next(
    path for path in [*Path(__file__).resolve().parents]
    if (path / "02_REPRODUCIBILITY_PROJECT/scripts").is_dir()
)
PROJECT = WORKSPACE / "02_REPRODUCIBILITY_PROJECT"
LOCAL = PROJECT / "work/cohort_812_264_full_feature_upgrade_v2/scripts"
if str(LOCAL) not in sys.path:
    sys.path.insert(0, str(LOCAL))

from run_model_benchmark import (
    SEED,
    Candidate,
    apply_temperature,
    ensure_probability,
    fit_model,
    fit_temperature,
    metrics,
)


ROOT = PROJECT / "work/cohort_812_264_full_feature_upgrade_v2"
OUTPUT = ROOT / "outputs"


def main() -> int:
    manifest = json.loads((OUTPUT / "feature_matrix_manifest.json").read_text(encoding="utf-8"))
    blocks = manifest["blocks"]
    columns = sorted(set(sum((blocks[name] for name in ("core", "pv", "dynamic", "context", "phenotype")), [])))
    source = pd.read_parquet(
        OUTPUT / "source_feature_matrix.parquet",
        columns=["analysis_active_moiety_id", "state", *columns],
    ).assign(training_cohort="source_2015q4")
    target = pd.read_parquet(
        OUTPUT / "target_feature_matrix.parquet",
        columns=["analysis_active_moiety_id", "state", *columns],
    ).assign(training_cohort="target_2022q4")
    if set(source["analysis_active_moiety_id"]) & set(target["analysis_active_moiety_id"]):
        raise RuntimeError("Source and target identities overlap")
    frame = pd.concat([source, target], ignore_index=True)
    if len(frame) != 1076 or frame["analysis_active_moiety_id"].nunique() != 1076:
        raise RuntimeError("Final application training cohort is not 1,076 unique drugs")
    X = frame[columns].to_numpy(float)
    y = frame["state"].to_numpy(int)
    candidate = Candidate("catboost_full_d5_application", "catboost", "full", 5)

    oof = np.zeros((len(frame), 3), dtype=float)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 1400)
    for fold, (fit_index, test_index) in enumerate(splitter.split(X, y)):
        fitted = fit_model(candidate, columns, X[fit_index], y[fit_index], SEED + 1410 + fold)
        oof[test_index] = ensure_probability(fitted.predict_proba(X[test_index]))
        print(f"OOF fold {fold + 1}/5", flush=True)
    temperature = fit_temperature(y, oof)

    models = []
    in_sample = []
    for offset in range(5):
        fitted = fit_model(candidate, columns, X, y, SEED + 1500 + offset)
        models.append(fitted)
        in_sample.append(ensure_probability(fitted.predict_proba(X)))
        print(f"final ensemble {offset + 1}/5", flush=True)
    in_sample_probability = ensure_probability(np.mean(in_sample, axis=0))

    predictions = frame[["analysis_active_moiety_id", "training_cohort", "state"]].copy()
    for label, probability in (
        ("oof_raw", oof),
        ("oof_temperature", apply_temperature(oof, temperature)),
        ("training_fit_raw", in_sample_probability),
        ("training_fit_temperature", apply_temperature(in_sample_probability, temperature)),
    ):
        for state in range(3):
            predictions[f"{label}_probability_state_{state}"] = probability[:, state]
    predictions.to_parquet(OUTPUT / "final_application_model_1076_predictions.parquet", index=False)

    artifact = {
        "model_name": "catboost_full_d5_application_1076",
        "candidate": candidate,
        "feature_columns": columns,
        "models": models,
        "temperature": temperature,
        "training_class_prior": np.bincount(y, minlength=3).astype(float) / len(y),
        "source_cutoff": "2015Q4",
        "target_cutoff": "2022Q4",
        "probability_policy": (
            "Apply the stored source-and-target OOF temperature for same-population use. "
            "For a future population with different class prevalence, retain ranking as primary "
            "and recalibrate intercepts using independent labelled calibration data."
        ),
    }
    joblib.dump(artifact, OUTPUT / "final_application_model_1076.joblib", compress=3)
    report = {
        "analysis_id": "final_application_refit_1076",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_n": len(frame),
        "source_n": len(source),
        "target_n": len(target),
        "identity_overlap": 0,
        "state_counts": {str(key): int(value) for key, value in frame["state"].value_counts().sort_index().items()},
        "feature_count": len(columns),
        "locked_model": "CatBoost depth 5 with all five feature blocks",
        "temperature": temperature,
        "five_fold_oof_raw": metrics(y, oof),
        "five_fold_oof_temperature": metrics(y, apply_temperature(oof, temperature)),
        "evaluation_boundary": (
            "These combined-cohort OOF metrics describe refit stability and are not a replacement for "
            "the locked 812-to-264 temporal/drug-out validation."
        ),
        "external_validation_model": "The external analyses retain the source-trained model; the 1,076-drug refit is application-only.",
    }
    temporary = OUTPUT / "final_application_model_1076_report.json.tmp"
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(OUTPUT / "final_application_model_1076_report.json")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
