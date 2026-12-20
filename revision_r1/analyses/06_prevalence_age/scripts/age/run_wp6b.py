from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
ANALYSES = REPO_ROOT / "revision_r1/analyses"
MODULE = ANALYSES / "06_prevalence_age"
RESULTS = MODULE / "results/age"
CONFIG = Path(__file__).with_name("spec.json")

import json

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WP = MODULE
OUT = RESULTS
SPEC = json.loads((CONFIG).read_text())
DATA = REPO_ROOT / 'data/modeling_outputs'
ID = "analysis_active_moiety_id"


def rps(y, p):
    return np.mean((p.cumsum(1)[:, :2] - (y[:, None] <= np.arange(2))) ** 2, axis=1)


def ranks(y, score):
    hits = (y[np.argsort(-score, kind="stable")] == 2).cumsum()
    out = {"k50": np.searchsorted(hits, np.ceil(hits[-1]/2)) + 1}
    for k in [10, 20, 40]:
        h = hits[k-1]
        out.update({f"hits{k}": h, f"precision{k}": h/k, f"recall{k}": h/hits[-1]})
    return out


def draws(y, count):
    rng = np.random.default_rng(SPEC["seed"])
    return np.sort(np.column_stack([rng.choice(np.flatnonzero(y == c), (count, sum(y == c))) for c in range(3)]), axis=1)


def ece(y, s):
    bins = np.searchsorted(np.linspace(0, 1, 11)[1:-1], s, side="right")
    return np.abs(np.bincount(bins, weights=y-s)).sum()/len(y)


def metrics(y, p):
    out = dict(rps=rps(y, p).mean(), multiclass_brier=np.square(p-np.eye(3)[y]).sum(1).mean(),
               log_loss=-np.log(p[np.arange(len(y)), y]).mean())
    any_score = p[:, 1:].sum(1)
    keep = y >= 1
    for name, label, score in [("any", keep, any_score), ("conditional", y[keep] == 2, p[keep, 2]/any_score[keep])]:
        out[name+"_auroc"] = roc_auc_score(label, score)
        out[name+"_auprc"] = average_precision_score(label, score)
        out[name+"_ece"] = ece(label, score)
    for c in range(3):
        out[f"mean_p{c}"] = p[:, c].mean()
        out[f"observed_fraction_{c}"] = (y == c).mean()
    return out


def delong(y, a, b):
    def kernel(p):
        s = p[:, 2]/p[:, 1:].sum(1)
        diff = s[y == 2, None] - s[y == 1]
        return (diff > 0) + 0.5*(diff == 0)
    d = kernel(a)-kernel(b)
    variance = sum(v.var(ddof=1)/len(v) for v in [d.mean(0), d.mean(1)])
    return 2*norm.sf(abs(d.mean())/np.sqrt(variance))


def model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=.3, max_iter=5000, random_state=20260826))


def verify(data, passed):
    data["passed"] = bool(passed)
    (OUT/"reproduction.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    if not passed:
        raise SystemExit("Reproduction failed")


def main():
    target = pd.read_parquet(DATA/"target_evaluated_predictions.parquet")
    assert target[ID].is_unique and target[ID].is_monotonic_increasing
    y = target.state.to_numpy()
    locked = target[[f"raw_probability_state_{c}" for c in range(3)]].to_numpy()
    check = dict(n_target=len(y), counts=np.bincount(y).tolist(), locked_rps=rps(y, locked).mean())
    for name, col in zip(["locked","case_count","IC025"], SPEC["ranks"]):
        review = ranks(y, target[col].to_numpy())
        check[name] = [int(review[k]) for k in ["hits10","hits20","hits40","k50"]]
    gate = SPEC["gate"]
    verify(check, abs(check["locked_rps"]-gate["rps"]) <= gate["tolerance"] and check["locked"] == gate["model"]
           and all(check[k][-2:] == gate[k] for k in ["case_count","IC025"]) and check["counts"] == SPEC["cohorts"]["target"])

    identity = pd.read_csv(ANALYSES / '06_prevalence_age' / 'results/identity_mapping.csv')
    frames = []
    for cohort in ["source","target"]:
        f = pd.read_parquet(DATA/f"{cohort}_feature_matrix.parquet").set_index(ID, verify_integrity=True)
        ids = identity.loc[identity.cohort == cohort].set_index(ID, verify_integrity=True).loc[f.index]
        assert np.array_equal(f.state, ids.state)
        frames.append(f.assign(log_age=ids.log_age))
    source, t = frames
    t = t.loc[target[ID]]
    assert np.array_equal(t.state, y) and len(source) == 812 and source.index.intersection(t.index).empty
    sy = source.state.to_numpy()
    check["n_source"] = len(source)
    probs = {}
    features = {"base": SPEC["base"], "base_plus_age": SPEC["base"]+["log_age"]}
    for name, cols in features.items():
        fitted = model().fit(source[cols].to_numpy(), sy)
        probs[name] = fitted.predict_proba(t[cols].to_numpy())
        check[name+"_rps"] = rps(y, probs[name]).mean()
    verify(check, all(abs(check[name+"_rps"]-SPEC["age_gate"][name]) <= 1e-4 for name in features))
    print("Both reproduction gates passed", flush=True)
    probs["locked"] = locked
    perf = draws(y, 2000)
    review = draws(y, 5000)
    rows = []
    paired = []
    samples = {}
    points = {}

    def add(cohort, name, metric, point, sample, n):
        low, high = np.quantile(sample, [.025,.975])
        rows.append(dict(cohort=cohort, model=name, metric=metric, estimate=point, lo=low, hi=high, n=n, draws=len(sample)))

    for name, p in probs.items():
        points[name] = metrics(y,p) | ranks(y,p[:,2])
        distributions = pd.DataFrame([metrics(y[i],p[i]) for i in perf])
        ranking = pd.DataFrame([ranks(y[i],p[i,2]) for i in review])
        samples[name] = {}
        for table in [distributions, ranking]:
            for key in table:
                v = table[key].to_numpy()
                samples[name][key] = v
                add("target",name,key,points[name][key],v,sum(y>=1) if key.startswith("conditional") else len(y))

    em = target[[f"label_shift_probability_state_{c}" for c in range(3)]].to_numpy()
    loss = rps(y,em)
    add("target","locked_em","rps",loss.mean(),loss[perf].mean(1),len(y))
    src_draws = draws(sy, 2000)
    for name, cols in features.items():
        x = source[cols].to_numpy()
        oof = np.zeros((len(x),3))
        for seed in range(20260826,20260831):
            for train,test in StratifiedKFold(5, shuffle=True, random_state=seed).split(x,sy):
                oof[test] += model().fit(x[train],sy[train]).predict_proba(x[test])/5
        loss = rps(sy,oof)
        add("source_oof",name,"rps",loss.mean(),loss[src_draws].mean(1),len(sy))
    for key in ["rps","conditional_auroc","hits40","k50"]:
        a,b = "base_plus_age","locked"
        delta = samples[a][key]-samples[b][key]
        low, high = np.quantile(delta,[.025,.975])
        paired.append(dict(comparison=a+"_minus_"+b,metric=key,estimate=points[a][key]-points[b][key],
                           lo=low,hi=high,draws=len(delta),delong_p=delong(y,probs[a],probs[b]) if key=="conditional_auroc" else None))
    pd.DataFrame(rows).to_csv(OUT/"age_model_metrics.csv",index=False)
    pd.DataFrame(paired).to_csv(OUT/"age_model_paired.csv",index=False)


if __name__ == "__main__":
    main()
