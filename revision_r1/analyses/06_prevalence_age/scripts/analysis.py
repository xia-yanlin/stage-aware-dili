from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
ANALYSES = REPO_ROOT / "revision_r1/analyses"
MODULE = ANALYSES / "06_prevalence_age"
RESULTS = MODULE / "results"
CONFIG = Path(__file__).with_name("spec.json")
import sys
sys.path.insert(0, str(REPO_ROOT / "revision_r1"))
from raw_inputs import raw_data_dir

import json
import numpy as np
import pandas as pd

WP = MODULE
OUT = RESULTS
SPEC = json.loads((CONFIG).read_text())
REPO = REPO_ROOT
DATA = REPO / "data/modeling_outputs"
PROJECT = raw_data_dir()
ID = "analysis_active_moiety_id"
METHODS = ["locked", "case_count", "IC025"]
KS = [10, 20, 40]


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False)


def json_save(name, data):
    (OUT / (name + ".json")).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def losses(y, p):
    return ((p.cumsum(axis=1)[:, :2] - (y[:, None] <= np.arange(2))) ** 2).mean(axis=1)


def review(y, scores, index):
    hits = np.cumsum(y[index[np.argsort(-scores[index], axis=0, kind="stable")]] == 2, axis=0)
    return hits[np.array(KS)-1], (hits >= np.ceil((y[index] == 2).sum()/2)).argmax(axis=0)+1


def inputs():
    t = pd.read_parquet(DATA / "target_evaluated_predictions.parquet")
    assert t[ID].is_unique and t[ID].is_monotonic_increasing
    y = t.state.to_numpy()
    p = t[[f"raw_probability_state_{j}" for j in range(3)]].to_numpy()
    scores = t[SPEC["ranks"]].to_numpy()
    h, k = review(y, scores, np.arange(len(y)))
    rps = losses(y, p).mean()
    gate = SPEC["gate"]
    passed = bool(abs(rps-gate["rps"]) <= gate["tolerance"] and
                  [*h[:, 0], k[0]] == gate["model"] and
                  [h[-1, 1], k[1]] == gate["case_count"] and
                  [h[-1, 2], k[2]] == gate["IC025"])
    json_save("reproduction", dict(rps=rps, hits=h.T.tolist(), k50=k.tolist(), ks=KS, methods=METHODS, n=len(y), counts=np.bincount(y).tolist(), passed=passed))
    if not passed:
        raise SystemExit("Reproduction failed")
    return t, y, p, scores


if __name__ == "__main__":
    inputs()
