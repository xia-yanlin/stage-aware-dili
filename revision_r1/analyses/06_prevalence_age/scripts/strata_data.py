from collections import defaultdict
import re
import xml.etree.ElementTree as ET
import zipfile
import csv
from analysis import DATA, PROJECT, ID, OUT, json_save, pd, np


def norm(s):
    return " ".join(str(s).strip().upper().split()) if pd.notna(s) else ""


def diril_rows():
    path = next((PROJECT / "data/raw/fda").rglob("DIRIL.xlsx"))
    with zipfile.ZipFile(path) as z:
        strings = ["".join(el.itertext()) for el in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        with z.open("xl/worksheets/sheet1.xml") as stream:
            for _, row in ET.iterparse(stream, events=["end"]):
                if not row.tag.endswith("}row"):
                    continue
                fields = {}
                for c in row.findall("{*}c"):
                    col = re.sub(r"\d+", "", c.get("r"))
                    if col in ["D", "E", "U"]:
                        v = c.findtext("{*}v", "")
                        fields[col] = strings[int(v)] if c.get("t") == "s" else v
                if fields.get("D") and fields["D"] != "name":
                    yield fields
                row.clear()


def mapping():
    frames = []
    for cohort, cutoff in [("source", 2015), ("target", 2022)]:
        f = pd.read_parquet(DATA / f"{cohort}_feature_matrix.parquet")
        frames.append(f.assign(cohort=cohort, cutoff=cutoff))
    drugs = pd.concat(frames, ignore_index=True)
    assert drugs[ID].is_unique
    registry = pd.read_parquet(PROJECT / "data/processed/drug_registry_api_enriched.parquet").set_index("drug_id")
    owners = defaultdict(set)
    keys = defaultdict(set)
    for row in drugs.itertuples():
        ident = getattr(row, ID)
        names = set(row.compound_names.split("|"))
        for key in str(row.registry_drug_ids).split("|"):
            if key in registry.index:
                names.update(registry.loc[key, ["preferred_name", "pubchem_title", "chembl_pref_name"]].dropna())
        for name in filter(None, map(norm, names)):
            owners[name].add(ident)
        if norm(row.parent_structure_id):
            keys[norm(row.parent_structure_id)].add(ident)

    raw = next((PROJECT/"data/raw/fda").rglob("Products.txt")).parent
    def read(stem):
        return pd.read_csv(raw/(stem+".txt"), sep="\t", encoding="latin1", dtype=str, quoting=csv.QUOTE_NONE)
    apps = read("Applications").query("ApplType in ['NDA','BLA']")
    orig = read("Submissions").query("SubmissionType=='ORIG' and SubmissionStatus=='AP'")
    dates = orig[orig.ApplNo.isin(apps.ApplNo)].groupby("ApplNo").SubmissionStatusDate.min()
    products = read("Products").join(dates, on="ApplNo").dropna(subset=["SubmissionStatusDate","ActiveIngredient"])
    approvals = defaultdict(list)
    for row in products.itertuples():
        for name in row.ActiveIngredient.split(";"):
            matches = owners.get(norm(name), set())
            if len(matches) == 1:
                approvals[next(iter(matches))].append((row.SubmissionStatusDate[:10], row.ApplNo, norm(name)))

    codes = defaultdict(set)
    for rec in diril_rows():
        matches = keys.get(norm(rec.get("E")), set()) | owners.get(norm(rec["D"]), set())
        if len(matches) == 1:
            codes[next(iter(matches))].update(re.findall(r"\b[ABCDGHJLMNPRSV]\d{2}[A-Z]{2}\d{2}\b", norm(rec.get("U"))))

    records = []
    for ident in drugs[ID]:
        events = sorted(set(approvals[ident]))
        first = events[0][0] if events else ""
        atc = sorted({c[0] for c in codes[ident]})
        records.append(dict(first_approval_date=first, first_approval_year=int(first[:4]) if first else np.nan,
                            earliest_fda_applications="|".join(sorted({a for d,a,n in events if d==first})),
                            matched_ingredients="|".join(sorted({n for d,a,n in events})),
                            atc_codes="|".join(sorted(codes[ident])),atc=atc[0] if len(atc)==1 else ""))
    drugs = pd.concat([drugs, pd.DataFrame(records)], axis=1)
    year = drugs.first_approval_year
    drugs["era"] = np.select([year<=2010, year<=2015, year>=2016], ["≤2010","2011–2015","≥2016"], default="missing")
    age = drugs.cutoff-year
    drugs["log_age"] = np.log1p(age.where(age>=0))
    cols = [ID,"cohort","state","compound_names","parent_structure_id","cutoff",*records[0],"era","log_age"]
    drugs[cols].to_csv(OUT/"identity_mapping.csv",index=False)
    coverage = []
    for cohort, g in drugs.groupby("cohort"):
        for name, flag in [("approval",g.first_approval_year.notna()),("atc",g.atc.ne("")),("age_at_cutoff",g.log_age.notna())]:
            coverage.append(dict(cohort=cohort, field=name, mapped=int(flag.sum()), n=len(g), coverage=flag.mean()))
    pd.DataFrame(coverage).to_csv(OUT/"mapping_coverage.csv",index=False)
    return drugs


def exposure(target):
    cms = PROJECT/"configs/dilirank_cms_partd_utilization_v1.json"
    meps = PROJECT/"configs/dilirank_evidence_deepening_v1.json"
    cms_path = json.loads(cms.read_text())["source"]["raw_archive"]
    meps_path = json.loads(meps.read_text())["meps_utilization"]["raw_archive"]
    partial = next((PROJECT/"data").rglob("cms_partd_utilization_analysis_cohort.csv"))
    f = pd.read_csv(partial)
    positive = f.loc[f.cms_total_30day_fill_count.gt(0),"parent_structure_id"].dropna()
    flag = target.parent_structure_id.isin(positive)
    archives = {path: (PROJECT/path).exists() for path in (cms_path,meps_path)}
    if any(archives.values()):
        raise ValueError("Full utilization archive present: inspect and map before assessing gate")
    json_save("exposure_feasibility", dict(archives=archives, partial_cms=str(partial), partial_cms_rows=len(f),
        target_n=len(target),partial_cms_positive_matches=int(flag.sum()),partial_coverage=flag.mean(),
        threshold=.5,full_source_available=False,adjustment_performed=False,
        meps_partial="chen_2025_dilin_meps_dili_incidence.tsv (published selected-drug estimates)",
        conclusion="Full national CMS and MEPS utilization data were unavailable."))


import json
