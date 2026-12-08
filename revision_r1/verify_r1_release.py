"""Verify archived R1 estimates and regenerate supplementary figures offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
REVISION = REPO_ROOT / "revision_r1"
ANALYSES = REVISION / "analyses"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(module, filename):
    folder, = ANALYSES.glob(f"{module:02d}_*")
    return pd.read_csv(folder / "results" / filename, float_precision="round_trip")


def equal_display(actual, expected, digits):
    require(f"{actual:.{digits}f}" == expected, f"Expected {expected}, observed {actual!r}")


def verify_tables():
    em = table(5, "em_adjusted_review.csv").query("method == 'em'").set_index("metric")
    for metric, value in zip(("rps", "conditional_ece", "any_ece"),
                             ("0.1559185368", "0.1701557138", "0.1362313351")):
        equal_display(em.at[metric, "estimate"], value, 10)
    print("EM RPS 0.1559185368; conditional ECE 0.1701557138; any ECE 0.1362313351")
    murphy = table(8, "rps_em_and_murphy.csv")
    require(len(murphy) == 48 and murphy.model.nunique() == 12 and
            murphy.method.nunique() == 4 and not murphy.duplicated(["model","method"]).any(),
            "Missing or duplicate Murphy decomposition")
    error = (murphy.reliability_10bin - murphy.resolution_10bin + murphy.uncertainty +
             murphy.within_forecast_variance - 2 * murphy.within_forecast_outcome_covariance - murphy.rps)
    require((error.abs() < 1e-12).all() and (murphy.exact_identity_error.abs() < 1e-12).all(),
            "Murphy identity failure")
    paired = table(8, "em_paired_diffs.csv").query("method == 'EM_WP5'").set_index("comparison")
    for model, value in zip(("base_plus_age", "F1", "F2"), ("-0.0288", "-0.0102", "-0.0049")):
        equal_display(paired.at["F0_minus_" + model, "delta_rps"], value, 4)
    drugs = table(8, "burst_shap_analysis.csv")
    for top, size, share in [(True, 15, "30.4"), (False, 249, "25.0")]:
        group = drugs.loc[drugs.top15.eq(top)]
        require(len(group) == size, "Burst group size")
        equal_display(100 * group.dynamic_abs_shap_sum.sum() / group.all_abs_shap_sum.sum(), share, 1)
    require((drugs.loc[drugs.top15, "dynamic_state2_net_shap"] < 0).sum() == 15, "Burst net attribution")
    print(f"S15: 48 Murphy identities; maximum residual {error.abs().max():.3g}; "
          "delta RPS -0.0288/-0.0102/-0.0049; burst shares 30.4%/25.0%, 15/15 negative")
    metrics = table(1, "comparator_metrics_target.csv")
    comparisons = table(1, "paired_differences.csv")
    for data, count in ((metrics, 176), (comparisons, 75)):
        require(len(data) == count and data.bootstrap_replicates.eq(200000).all(), "S9 target draws")
    spec = json.loads((ANALYSES / "01_comparators/scripts/spec.json").read_text())
    require(spec["bootstrap"]["seed"] == 20261207, "S9 target seed")
    family = comparisons.loc[comparisons.in_holm_family].set_index(["comparator", "metric"])
    require(len(family) == 34 and family.index.is_unique, "S9 Holm family")
    for comparator, metric, expected in (("legacy_rate_then_count", "rps", "0.0668"),
                                         ("legacy_rate_then_count", "k50", "0.0483"),
                                         ("vigirank_supervised", "conditional_auroc", "0.0478")):
        equal_display(family.at[(comparator, metric), "p_holm"], expected, 4)
    print("S9: 200,000 target draws, seed 20261207, Holm p 0.0668/0.0483/0.0478")
    subset = table(9, "subset_metrics_common236.csv").set_index("method")
    membership = table(9, "reconciliation_target.csv")
    common = membership.loc[(membership.serious_size >= 20) & (membership.non_serious_size >= 20)]
    require(len(membership) == 264 and len(common) == 236 and common.state.eq(2).sum() == 47,
            "S16 threshold membership")
    require(subset.population.eq("common236").all(), "S16 common population")
    for method, rps, hits in [("full_report_F0", "0.1572", 27), ("serious_retrained_196", "0.1506", 26),
                              ("non_serious_retrained_196", "0.1620", 25)]:
        row = subset.loc[method]
        require(row.n == 236 and row.n_state_2 == 47 and row.top40 == hits, method)
        equal_display(row.rps_EM_T1, rps, 4)
    skew = table(9, "severity/severity_skew_metrics.csv").query(
        "score == 'F0_minus_F4_rho' and severity == 'death_fraction_all' and n == 264")
    equal_display(skew.rho.item(), "-0.068", 3)
    sensitivity = ANALYSES / "09_serious_nonserious_subsets/results/primary_7code_ot_sensitivity.json"
    equal_display(json.loads(sensitivity.read_text())["target_full_fit"]["spearman_p2_vs_locked_F0"], "0.999", 3)
    print("S16: common236, 47 State-2, EM RPS 0.1572/0.1506/0.1620, Top-40 27/26/25, "
          "all-264 death-fraction delta rho -0.068, primary sensitivity rho 0.999")
    regressions = table(10, "adjusted_regressions.csv").query(
        "endpoint == 'conditional' and method == 'MLE' and term == 'F0_logit'").set_index(["system","model"])
    draws = table(10, "permutation_draws.csv").query("scope == 'all_unmapped_fixed'")
    summaries = table(10, "within_class_permutations.csv").query("scope == 'all_unmapped_fixed'")
    for system, count, model, odds in [("LiverTox",18,"M1",("3.20","2.98")), ("FAERS_SOC",22,"M2",("3.54","3.08"))]:
        for key, value in zip((model,"M3"), odds):
            equal_display(regressions.at[(system + "_class",key),"OR"], value, 2)
        values = draws.loc[draws.system.eq(system + "_fine")]
        require(sorted(values.draw) == list(range(1,5001)), system + " draw IDs")
        for metric in ("conditional_auc","top40"):
            row, = summaries.loc[summaries.system.eq(system+"_fine") & summaries.metric.eq(metric)].itertuples()
            extremes = int((values[metric] >= row.observed).sum())
            require(row.B == 5000 and row.fine_mapped_classes == count and extremes == row.extreme_count == 0,
                    system + " " + metric)
            equal_display((1 + extremes) / 5001, "0.0002", 4)
            equal_display(row.p, "0.0002", 4)
    print("S17: 18/22 fine classes; four histograms each 0/5000 extreme; p=0.0002; OR 3.20/2.98/3.54/3.08")


def hygiene():
    # Include public files in a source archive, as well as additions in a Git checkout.
    if (REPO_ROOT / ".git").exists():
        raw = subprocess.check_output(["git", "-C", str(REPO_ROOT), "ls-files", "-z", "--cached",
                                       "--others", "--exclude-standard"])
        files = {REPO_ROOT / os.fsdecode(n) for n in raw.split(bytes(1)) if n}
    else:
        files = {p for p in REPO_ROOT.rglob("*") if p.is_file() and ".venv" not in p.parts}
    # A numeric account token must be distinguished from digits inside scientific measurements.
    account = "13" + "006"
    forbidden = re.compile(r"(?:[a-z]:[/\\](?:jtm|users)(?:[/\\]|\b)|(?<![0-9])" + account + r"(?![0-9]))", re.I)
    drive_path = re.compile(r"(?<![a-z0-9])[a-z]:[/\\](?![/\\])", re.I)
    files.update(p for p in REVISION.rglob("*") if p.is_file())
    for p in sorted(files):
        rel = p.relative_to(REPO_ROOT)
        require(p.stat().st_size <= 50_000_000, f"Oversized file: {rel}")
        require(not {x.lower() for x in rel.parts} & {"__pycache__","mplconfig",".mplconfig"}
                and p.suffix.lower() not in {".log",".pyc"}, f"Runtime artifact: {rel}")
        if p.is_relative_to(REVISION):
            data = p.read_bytes()
            require(not forbidden.search(data.decode("latin1")), f"Local identifier: {rel}")
            if p.suffix.lower() in {".py", ".csv", ".json", ".md", ".txt"}:
                require(not drive_path.search(data.decode("utf-8-sig")), f"Local drive path: {rel}")
    print(f"Hygiene: {len(files)} release files; zero prohibited paths, account identifiers, oversized files or runtime artifacts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out.resolve()
    require(not out.exists() or (out.is_dir() and not any(out.iterdir())), "Choose a new or empty output directory")
    require(not out.is_relative_to(REVISION) and not out.is_relative_to(REPO_ROOT / ".git"),
            "Choose a separate output directory")
    if out.is_relative_to(REPO_ROOT):
        require(out.parent == REPO_ROOT and not out.name.startswith("."), "Use a fresh top-level output directory or a directory outside the repository")
    hygiene()
    expected = json.loads((REVISION / "checksums.json").read_text())
    files = {p.relative_to(REVISION).as_posix() for p in REVISION.rglob("*") if p.is_file()}
    require(set(expected) == files - {"checksums.json"}, "Incomplete revision checksum manifest")
    for name, digest in expected.items():
        require(hashlib.sha256((REVISION / name).read_bytes()).hexdigest() == digest, "Checksum mismatch: " + name)
    print(f"SHA-256 verified for {len(expected)} revision files")
    verify_tables()
    figures = out / "figures"
    for tag in ("S2", "S3"):
        script = REVISION / "figures" / ("draw_figure_" + tag.lower() + ".py")
        subprocess.run([sys.executable, "-B", str(script), "--out", str(figures)], check=True,
                       env={**os.environ, "PYTHONDONTWRITEBYTECODE":"1"})
        pdf = (figures / f"Figure_{tag}.pdf").read_bytes()
        require(pdf.startswith(b"%PDF-1.4") and not re.search(rb"/Subtype\s*/Image\b", pdf)
                and b"/FontFile2" in pdf, tag + " vector PDF")
        with Image.open(figures / f"Figure_{tag}.png") as image:
            require(image.format == "PNG" and all(abs(d - 600) < 0.02 for d in image.info["dpi"]), tag + " PNG")
            print(f"{tag}: vector PDF 1.4; 600 dpi PNG {image.width} x {image.height}")
    (out / "verification.json").write_text(json.dumps({"all_pass": True, "verified_inputs": len(expected)}, indent=2))
    print("all_pass=true")


if __name__ == "__main__":
    main()
