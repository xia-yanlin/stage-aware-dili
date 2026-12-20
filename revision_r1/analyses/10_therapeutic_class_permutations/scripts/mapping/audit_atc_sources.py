"""Offline WP12A audit. Run with the revision venv and -B."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
ANALYSES = REPO_ROOT / "revision_r1/analyses"
MODULE = ANALYSES / "10_therapeutic_class_permutations"
RESULTS = MODULE / "results/mapping"
import sys
sys.path.insert(0, str(REPO_ROOT / "revision_r1"))
from raw_inputs import raw_data_dir

import csv, gzip, io, json, re, sqlite3, zipfile, tarfile
from collections import Counter, defaultdict
import xml.etree.ElementTree as ET
import pandas as pd
import pyarrow.parquet as pq

W = MODULE
P = raw_data_dir()
FROZEN = REPO_ROOT / 'data'
F = FROZEN / "modeling_outputs"
ID = "analysis_active_moiety_id"
files = sorted(p for p in P.rglob("*") if p.is_file())
def one(name):
    matches = [p for p in files if p.name == name]
    if not matches:
        raise SystemExit(f"Missing external analysis input: {name} under {P}")
    return matches[0]
def norm(s):
    return " ".join(str(s).upper().split()) if pd.notna(s) else ""
def parts(s):
    return str(s).split("|") if pd.notna(s) else []
coh = pd.concat([pd.read_parquet(F/f"{g}_feature_matrix.parquet",columns=[ID,"state","compound_names","registry_drug_ids","parent_structure_id"]).assign(group=g) for g in ("source","target")]).set_index(ID)
assert coh.index.is_unique and coh.group.value_counts().to_dict()=={"source":812,"target":264}
ids=set(coh.index)
owners, keys, ltid, cid, extkeys = [defaultdict(set) for _ in range(5)]
registry=pd.read_parquet(one("drug_registry_api_enriched.parquet")).set_index("drug_id")
for i,r in coh.iterrows():
    names=parts(r.compound_names)
    if norm(r.parent_structure_id): keys[norm(r.parent_structure_id)].add(i)
    for k in parts(r.registry_drug_ids):
        if k not in registry.index: continue
        a=registry.loc[k]
        names.extend([a.preferred_name,a.pubchem_title,a.chembl_pref_name])
        for v in parts(a.livertox_ids):
            if v: ltid[v].add(i)
        for v in (a.inchikey,a.pubchem_inchikey,a.chembl_standard_inchi_key):
            if norm(v): extkeys[norm(v)].add(i)
        if pd.notna(a.pubchem_cid): cid[str(a.pubchem_cid).split(".")[0]].add(i)
    for n in filter(None,map(norm,names)): owners[n].add(i)
def unique(s):
    return next(iter(s)) if len(s)==1 else None
def csvrows(z,kind):
    name=next(n for n in z.namelist() if re.search(r"(?:^|/)"+kind+r"\d.*\.txt$",n,re.I))
    stream=z.open(name)
    header=stream.readline().decode("utf-8-sig").strip().lower().split("$")
    return header,stream
db=one("faers_2004_2025_target.sqlite")
def connect():
    assert Path(str(db)+"-wal").stat().st_size==0
    return sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1",uri=True)
# Each counted observation is a distinct quarter/report-version/drug/PT.
# Preserve tie information; do not use cohort state to choose a term.
bad={"UNKNOWN","UNKNOWN INDICATION","PRODUCT USED FOR UNKNOWN INDICATION","DRUG USE FOR UNKNOWN INDICATION","INDICATION UNKNOWN","NOT REPORTED","NOT SPECIFIED","NONE","OTHER","N/A","UNK"}
def informative(t):
    return t and t not in bad
def faers():
    exact={n.encode("latin1"):unique(v) for n,v in owners.items() if len(v)==1 and n.isascii()}
    # Drugs@FDA brand bridge. Reject brand strings attached to mixtures,
    # unrecognized ingredients, or multiple frozen identities.
    products=pd.read_csv(one("Products.txt"),sep="\t",encoding="latin1",dtype=str,quoting=csv.QUOTE_NONE)
    brand=defaultdict(set)
    for r in products.itertuples():
        n=norm(r.DrugName);ingredient=norm(r.ActiveIngredient)
        if n and n.isascii():brand[n.encode()].add(unique(owners[ingredient]))
    for n,v in brand.items():
        if n in exact:v.add(exact[n])
        if len(v)==1 and None not in v:exact[n]=next(iter(v))
    out=defaultdict(Counter)
    timing=defaultdict(Counter)
    audit={}
    with connect() as con:
        for p in sorted([p for p in files if re.search(r'ers_ascii_.*zip$',p.name,re.I)],key=lambda x:x.name[-10:-4].upper()):
            q=p.name[-10:-4].upper()
            linked={}
            for report,seq,i in con.execute("select report_id,drug_seq,analysis_active_moiety_id from target_drugs where source_quarter=? and primary_ic_eligible=1",(q,)):
                if i in ids: linked[(report.encode(),seq.encode())]=i
            with zipfile.ZipFile(p) as z:
                h,d=csvrows(z,"drug")
                ai=h.index("prod_ai") if "prod_ai" in h else None
                seq=h.index("drug_seq");role=h.index("role_cod");name=h.index("drugname")
                with d:
                    for line in d:
                        a=line.rstrip(b"\r\n").split(b"$", max(name,ai or 0)+1)
                        if len(a)<=max(name,ai or 0) or a[role].strip().upper()!=b"PS": continue
                        v=exact.get(a[name].strip().upper())
                        u=exact.get(a[ai].strip().upper()) if ai else None
                        if not (u or v):continue
                        k=(a[0],a[seq]); new=u or v
                        if (v and u and v!=u) or (k in linked and linked[k]!=new): linked[k]=None
                        else: linked[k]=new
                h,d=csvrows(z,"indi"); seq=next(j for j,s in enumerate(h) if s in ("drug_seq","indi_drug_seq")); pt=h.index("indi_pt")
                seen=set()
                with d:
                    for line in d:
                        a=line.rstrip(b"\r\n").split(b"$")
                        if len(a)<=pt:continue
                        i=linked.get((a[0],a[seq]))
                        if i and (t:=norm(a[pt].decode("latin1"))):seen.add((a[0],i,t))
                for _,i,t in seen:
                    out[i][t]+=1
                    if q<=("2015Q4" if i in source_ids else "2022Q4"):timing[i][t]+=1
                audit[q]=len(seen)
    assert len(audit)==88
    return {"all":out,"cutoff":timing,"quarters":audit}
source_ids=set(coh[coh.group=="source"].index)



def workbook(z, sheet, strings):
    with z.open(sheet) as stream:
        for _,row in ET.iterparse(stream):
            if row.tag.endswith("}row"):
                cells={}
                for c in row.findall("{*}c"):
                    v=c.findtext("{*}v","")
                    if c.get("t")=="s" and v:v=strings[int(v)]
                    if c.get("t")=="inlineStr":v="".join(c.itertext())
                    if v: cells[re.sub(r"\d+","",c.get("r")) if c.get("r") else str(len(cells))]=v
                yield cells
                row.clear()
def shared(z):
    if "xl/sharedStrings.xml" not in z.namelist():return []
    return ["".join(n.itertext()) for n in ET.fromstring(z.read("xl/sharedStrings.xml"))]
S={}
def summarize(label, assignments):
    record={}
    for g,df in coh.groupby("group"):
        states=defaultdict(Counter)
        for i,r in df.iterrows():
            if i in assignments:states[str(assignments[i])][str(r.state)]+=1
        n=sum(sum(c.values()) for c in states.values())
        record[g]=dict(n=n,total=len(df),pct=round(n*100/len(df),3),class_by_state=states,
                       mapped_state={k:sum(c[k] for c in states.values()) for k in "012"})
    S[label]=record
def simple(label, bag):
    summarize(label,{i:v for i,vals in bag.items() if (v:=unique(vals))})
def tops(label,counters):
    winners={};ties=set();details={}
    for i,ts in counters.items():
        if i not in ids:continue
        ts={t:int(n) for t,n in ts.items() if informative(t) and n>0}
        if not ts:continue
        high=max(ts.values());tied=sorted(t for t,n in ts.items() if n==high)
        winners[i]=tied[0]
        if len(tied)>1:ties.add(i)
        details[i]=[tied[0],high,len(tied)]
    summarize(label,winners)
    for g,r in S[label].items():
        r["top20"]=sorted(((t,sum(v.values()),[v[str(k)] for k in range(3)]) for t,v in r["class_by_state"].items()),key=lambda a:(-a[1],a[0]))[:20]
        r["ties"]=sum(coh.at[i,"group"]==g for i in ties)
    return details
def static():
    master=pd.read_parquet(one("master_list.parquet"))
    struct=defaultdict(set)
    for r in pd.read_parquet(one("livertox_orthogonal_benchmark.parquet")).itertuples():
        for k in parts(r.livertox_source_record_ids):
            for val in parts(r.full_parent_variants):struct[k].update(keys[norm(val)])
    pk,sk,chap=[defaultdict(set) for _ in range(3)]
    for r in master.itertuples():
        k=str(r.source_record_id); i=unique(ltid[k]|owners[norm(r.ingredient)]|struct[k])
        if not i:continue
        if norm(r.primary_classification):pk[i].add(norm(r.primary_classification))
        if norm(r.secondary_classification):sk[i].add(norm(r.secondary_classification))
        if norm(r.chapter_title):chap[norm(r.chapter_title)].add(i)
    simple("LiverTox primary",pk);simple("LiverTox secondary",sk)
    xt=defaultdict(set)
    inline=defaultdict(set)
    for p in files:
        if p.suffix!=".nxml" or "livertox" not in str(p).lower():continue
        root=ET.parse(p).getroot()
        title=norm("".join(root.find(".//book-part-meta/title-group/title").itertext())) if root.find(".//book-part-meta/title-group/title") is not None else ""
        vals=set()
        for box in root.iter("boxed-text"):
            ps=[norm("".join(e.itertext())) for e in box.findall("p")]
            vals.update(b for a,b in zip(ps,ps[1:]) if a=="DRUG CLASS" and b and "LABELING" not in b)
        # Exact ingredient/unique chapter only, never spread a group chapter across constituents.
        i=unique(owners[title]|chap[title])
        if i:
            xt[i].update(vals)
            for para in root.iter("p"):
                v=norm("".join(para.itertext()))
                m=re.fullmatch(r"DRUG CLASS\s*:\s*(.{1,180})",v)
                if m:inline[i].add(m[1].strip(" ."))
    simple("LiverTox chapter inline Drug Class",inline)
    simple("LiverTox chapter DRUG CLASS",xt)
    d=defaultdict(set);enh=defaultdict(set);diag=defaultdict(set);rows=Counter()
    atcre=re.compile(r"\b[ABCDGHJLMNPRSV]\d{2}[A-Z]{2}\d{2}\b")
    with zipfile.ZipFile(one("DIRIL.xlsx")) as z:
        for r in workbook(z,"xl/worksheets/sheet1.xml",shared(z)):
            name=norm(r.get("D"));key=norm(r.get("E"))
            if not name or name=="NAME":continue
            rows["named_rows"]+=1
            codes=set(atcre.findall(norm(r.get("U"))))
            rows["coded_rows"]+=bool(codes)
            a=owners[name];b=keys[key];i=unique(a|b)
            if i:
                diag["identity, any code status"].add(i)
                if codes:
                    diag["name and key" if a and b else "name only" if a else "key only"].add(i)
                    d[i].update(codes)
            j=unique(a|b|extkeys[key]|cid[r.get("B","")]|owners[norm(r.get("T"))])
            if j and codes:enh[j].update(codes)
    for name,v in diag.items():summarize("DIRIL "+name,{i:"matched" for i in v})
    for name,bag in [("WP6",d),("extended",enh)]:
        summarize("DIRIL any code "+name,{i:"|".join(sorted(v)) for i,v in bag.items()})
        simple("DIRIL unique ATC1 "+name,{i:{c[0] for c in v} for i,v in bag.items()})
    wp=pd.read_csv(ANALYSES / '06_prevalence_age' / 'results/identity_mapping.csv',keep_default_na=False)
    assert set(wp[ID])==ids and all(set(parts(r.atc_codes))-{""}==d.get(getattr(r,ID),set()) for r in wp.itertuples())
    return dict(diril=rows,liver_master_rows=len(master),primary_conflicts=len([1 for v in pk.values() if len(v)>1]))
def other_sources():
    for p in files:
        if p.suffix!=".parquet":continue
        cs=pq.read_schema(p).names
        tc=next((c for c in ["indication_terms","indication_term"] if c in cs),None)
        if not tc:continue
        ic=ID if ID in cs else "medication"
        weight=next((c for c in ["cell_cases","total_cases"] if c in cs),None)
        result=defaultdict(Counter)
        for batch in pq.ParquetFile(p).iter_batches(columns=[ic,tc]+([weight] if weight else [])):
            for row in batch.to_pandas().itertuples(index=False,name=None):
                i=row[0] if ic==ID else unique(owners[norm(row[0])])
                if i not in ids:continue
                for t in ([row[1]] if tc=="indication_term" else row[1]):
                    if informative(norm(t)):result[i][norm(t)]+=int(row[2]) if weight else 1
        tops(p.name,result)
    for filename,field in [("cms_partd_utilization_analysis_cohort.csv","cms_total_30day_fill_count"),("chen_2025_dilin_meps_dili_incidence.tsv","new_users_millions"),("de_abajo_2004_gprd_acute_liver_injury.tsv","prescriptions"),("sylvestre_2025_indiana_possible_dili_incidence.tsv","exposed"),("torgersen_2024_severe_ali_rates.tsv","initiators")]:
        f=pd.read_csv(one(filename),sep="\t" if filename.endswith("tsv") else ",")
        matched={}
        for r in f.to_dict("records"):
            if pd.to_numeric(r[field],errors="coerce")>0:
                i=unique(keys[norm(r["parent_structure_id"])]) if "parent_structure_id" in r else unique(owners[norm(r["medication"])])
                if i:matched[i]="positive"
        summarize(filename,matched)
    products=defaultdict(set)
    def canada(name):
        with one(name).open(encoding="utf8",errors="replace",newline="") as f:
            for record in csv.reader(f,delimiter="$"):
                if record: yield record
    for r in canada("drug_product_ingredients.txt"):
        products[r[1]].add(norm(r[4]))
    prod={k:unique(owners[next(iter(v))]) for k,v in products.items() if len(v)==1}
    ca=defaultdict(Counter)
    for r in canada("report_drug_indication.txt"):
        i=prod.get(r[2]);t=norm(r[4])
        if i and informative(t):ca[i][t]+=1
    tops("Canada indication all roles",ca)
    soc=defaultdict(set)
    for r in canada("reactions.txt"):
        if norm(r[5]) and norm(r[7]):soc[norm(r[5])].add(norm(r[7]))
    for r in pd.read_csv(one("australia_daen_official_reaction_summary.csv")).itertuples():
        if norm(r.meddra_reaction_term) and norm(r.meddra_system_organ_class):soc[norm(r.meddra_reaction_term)].add(norm(r.meddra_system_organ_class))
    jader()
    return soc

def jader():
    bridge=pd.read_csv(FROZEN/"external_outputs/jader_264/jan_target_264_bridge.csv")
    jan=defaultdict(set)
    for r in bridge.itertuples():
        if r.jan_name_ja and pd.notna(r.jan_name_ja):jan[norm(r.jan_name_ja)].add(getattr(r,ID))
    ja=defaultdict(Counter)
    for f in pd.read_csv(one("drug202608.csv"),encoding="cp932",encoding_errors="replace",usecols=[4,12],chunksize=200000):
        for (name,t),n in f.value_counts().items():
            i=unique(jan[norm(name)]|owners[norm(name)])
            if i and not re.search(r"適応症不明|UNKNOWN INDICATION|^(不明|不詳|記載なし)",norm(t)) and informative(norm(t)):ja[i][norm(t)]+=int(n)
    tops("JADER indication (target JAN bridge)",ja)


def inventory():
    paths={}
    def keypaths(obj,found,prefix=""):
        if isinstance(obj,dict):
            for k,v in obj.items():
                path=prefix+"."+str(k) if prefix else str(k)
                found.add(path);keypaths(v,found,path)
        elif isinstance(obj,list):
            for v in obj:keypaths(v,found,prefix)
    def decode(b):
        for enc in ("utf-8-sig","cp932","latin1"):
            try:return b.decode(enc).strip()
            except UnicodeDecodeError:pass
    for p in files:
        ext=p.suffix.lower()
        k=p.relative_to(P).as_posix()
        record={"bytes":p.stat().st_size}
        if ext==".parquet":record["columns"]=pq.read_schema(p).names
        elif ext==".sqlite":
            with connect() as con:record["tables"]={t:[r[1] for r in con.execute(f'pragma table_info("{t}")')] for t, in con.execute("select name from sqlite_master where type='table'")}
        elif ext in (".json",".jsonl",".ndjson"):
            found=set()
            try:
                with p.open(encoding="utf-8-sig") as f:
                    if ext==".json":keypaths(json.load(f),found)
                    else:
                        for line in f:
                            if line.strip():keypaths(json.loads(line),found)
                record["fields"]=sorted(found)
            except (ValueError,UnicodeError) as e:record["parse_error"]=str(e)
        elif ext==".docx":
            with zipfile.ZipFile(p) as z:
                tree=ET.fromstring(z.read("word/document.xml"))
                record["table_headers"]=[[" ".join(c.itertext()) for c in row.findall("{*}tc")] for table in tree.findall(".//{*}tbl") for row in table.findall("{*}tr")[:1]]
        elif ext==".xlsx":
            with zipfile.ZipFile(p) as z:
                ss=shared(z);info=ET.fromstring(z.read("xl/workbook.xml")).findall(".//{*}sheet")
                def sheet_preview(j):
                    from itertools import islice
                    return [list(c.values())[:100] for c in islice(workbook(z,f"xl/worksheets/sheet{j}.xml",ss),3)]
                record["sheets"]={n.get("name"):sheet_preview(j) for j,n in enumerate(info,1)}
        elif ext in (".zip",".npz"):
            if zipfile.is_zipfile(p):
                with zipfile.ZipFile(p) as z:
                    record["members"]={n:(decode(z.open(n).readline(2048)) if re.search(r'\.(txt|csv|tsv)$',n,re.I) else None) for n in z.namelist()}
            else:
                b=p.read_bytes()
                record["partial_zip_local_members"]=[decode(b[m.start()+30:m.start()+30+int.from_bytes(b[m.start()+26:m.start()+28],"little")]) for m in re.finditer(b"PK\x03\x04",b)]
        elif p.name.endswith(".tar.gz"):
            with tarfile.open(p,"r|gz") as t:record["members"]=[m.name for m in t]
        elif ext in (".gz",".txt",".tsv",".csv",".asc",".html",".yml",".yaml"):
            with (gzip.open(p,"rb") if ext==".gz" else p.open("rb")) as f:record["first_line"]=decode(f.readline(16384))[:8192]
        elif ext in (".xml",".nxml"):
            try:
                tree=ET.parse(p)
                record["root"]=tree.getroot().tag
                record["fields"]=sorted(set(n.tag for n in tree.iter()))
            except ET.ParseError as e:record["parse_error"]=str(e)
        paths[k]=record
    return paths


def torgersen_derivatives():
    prefix="torgersen_dilimap_identity_bridge.csv"
    ident=defaultdict(set)
    for r in pd.read_csv(one(prefix)).itertuples():
        if r.semantics!="single_active_moiety":continue
        bag=set(keys[norm(r.torgersen_parent_inchikey)])|owners[norm(r.medication)]
        for v in parts(r.members):bag.update(owners[norm(v)])
        ident[r.group_id]=bag
    for p in files:
        if p.suffix!=".csv":continue
        with p.open("rb") as stream:header=stream.readline().decode("utf-8-sig",errors="replace").strip().split(",")
        if "clinical_person_years" not in header or "group_id" not in header:continue
        f=pd.read_csv(p,usecols=["group_id","clinical_person_years"])
        summarize("person_years / "+p.relative_to(P).as_posix(),{i:"positive" for k in f.loc[f.clinical_person_years.gt(0),"group_id"] if (i:=unique(ident[k]))})
    return {key:{"archive":str(path),"present":(P/path).is_file()} for key,path in [
        ("CMS",json.loads(one("dilirank_cms_partd_utilization_v1.json").read_text())["source"]["raw_archive"]),
        ("MEPS",json.loads(one("dilirank_evidence_deepening_v1.json").read_text())["meps_utilization"]["raw_archive"])]}
def finish(data,details,soc,inventory_data):
    exposure=torgersen_derivatives()
    drug_pt={}
    for mode in ("cutoff","all"):
        bag=data[mode]
        raw={i:sorted(v,key=lambda t:(-v[t],t))[0] for i,v in bag.items() if v}
        summarize("FAERS recorded "+mode,raw)
        for g,stats in S["FAERS recorded "+mode].items():
            stats["top20"]=sorted(((t,sum(c.values()),[c[str(j)] for j in range(3)]) for t,c in stats["class_by_state"].items()), key=lambda a:(-a[1],a[0]))[:20]
        label="FAERS informative "+mode
        drug_pt[mode]=tops(label,bag)
        selected={i:v for i,(t,_,_) in drug_pt[mode].items() if (v:=unique(soc.get(t,set())))}
        summarize("FAERS top PT to observed SOC "+mode,selected)
        for i,rec in drug_pt[mode].items():rec.extend([raw[i],selected.get(i)])
    complete=dict(drug_pt["cutoff"])
    for i,row in details["raw_salt_fallback"].items():
        assert i not in complete
        complete[i]=list(row)+[None,unique(soc.get(row[0],set()))]
    drug_pt["cutoff_with_salt_fallback"]=complete
    label="FAERS raw with unique salt fallback cutoff"
    summarize(label,{i:row[0] for i,row in complete.items()})
    for g,r in S[label].items():
        r["ties"]=sum(row[2]>1 and coh.at[i,"group"]==g for i,row in complete.items())
        r["top20"]=sorted(((t,sum(c.values()),[c.get(str(j),0) for j in range(3)]) for t,c in r["class_by_state"].items()),key=lambda a:(-a[1],a[0]))[:20]
    lex=pd.read_csv(one("faers_hepatic_indication_lexicon_v1.csv"))
    lookup={norm(r.normalized_indication_term):("hepatic" if str(r.hepatic_related_indication).lower()=="true" else "nonhepatic") for r in lex.itertuples()}
    for mode,rows in drug_pt.items():
        summarize("hepatic indication lexicon / "+mode,{i:lookup[r[0]] for i,r in rows.items() if r[0] in lookup})
    for absent in ["FDA EPC / MOA","complete WHO ATC dictionary","complete MedDRA PT-SOC hierarchy","CMS full raw archive","MEPS full raw archive"]:
        summarize(absent,{})
    output=dict(coverage_unit="unique frozen analysis_active_moiety_id; absent source = 0 locally assignable drugs",root=str(P),cohorts=str(F),file_count=len(files),extensions=Counter(p.suffix.lower() for p in files),
        inventory=inventory_data,sources=S,static_audit=details,exposure=exposure,
        frozen_drugs=coh[["compound_names","group","state"]].to_dict("index"),
        faers=dict(quarters=data["quarters"],excluded_exact_terms=sorted(bad),per_drug_fields=["top_indi_pt_excluding_placeholders","report_version_count_for_top","n_tied_terms","top_indi_pt_as_recorded","observed_soc_for_filtered_top"],per_drug=drug_pt),
        soc=dict(observed_pt_count=len(soc),single_soc_pt=sum(len(v)==1 for v in soc.values()),ambiguous_pt=sum(len(v)>1 for v in soc.values())),
        cohort_state={g:{str(k):int(v) for k,v in f.state.value_counts().items()} for g,f in coh.groupby("group")})
    (RESULTS / 'atc_sources_summary.json').write_text(json.dumps(output,ensure_ascii=False,allow_nan=False,indent=1),encoding="utf8")



def salt_sensitivity():
    # Remove only terminal counterions / hydrates, never ester or prodrug suffixes.
    tokens=set("HYDROCHLORIDE DIHYDROCHLORIDE HYDROBROMIDE MESYLATE MESILATE TOSYLATE BESYLATE BESILATE SULFATE SULPHATE FUMARATE MALEATE TARTRATE SUCCINATE CITRATE LACTATE MALATE CAMSYLATE SODIUM DISODIUM POTASSIUM MONOHYDRATE DIHYDRATE TRIHYDRATE HCL".split())
    def base(name):
        words=name.split()
        while len(words)>1 and words[-1] in tokens:words.pop()
        return " ".join(words)
    bases=defaultdict(set)
    for name,v in owners.items():
        if name:bases[base(name)].update(v)
    struct=defaultdict(set)
    for r in pd.read_parquet(one("livertox_orthogonal_benchmark.parquet")).itertuples():
        for k in parts(r.livertox_source_record_ids):
            for key in parts(r.full_parent_variants):struct[k].update(keys[norm(key)])
    maps=[defaultdict(set),defaultdict(set)]
    for r in pd.read_parquet(one("master_list.parquet")).itertuples():
        name=norm(r.ingredient);k=str(r.source_record_id)
        strict=owners[name]|ltid[k]|struct[k]
        i=unique(strict if strict else bases[base(name)])
        if i:
            for vals,c in zip(maps,[r.primary_classification,r.secondary_classification]):
                if norm(c):vals[i].add(norm(c))
    for label,bag in zip(["primary","secondary"],maps):simple("LiverTox "+label+" salt sensitivity",bag)
    bag=defaultdict(set)
    with zipfile.ZipFile(one("DIRIL.xlsx")) as z:
        for r in workbook(z,"xl/worksheets/sheet1.xml",shared(z)):
            name=norm(r.get("D"));key=norm(r.get("E"))
            strict=keys[key]|owners[name]
            extra=extkeys[key]|cid[r.get("B","")]|bases[base(name)]|bases[base(norm(r.get("T")))]
            i=unique(strict if strict else extra)
            codes=re.findall(r"\b[ABCDGHJLMNPRSV]\d{2}[A-Z]{2}\d{2}\b",norm(r.get("U")))
            if i and codes:bag[i].update(c[0] for c in codes)
    simple("DIRIL unique ATC1 salt sensitivity",bag)
    return sorted(tokens)


def derived_cutoff(raw,soc):
    result={}
    for g,name,cut in [("source","faers_target_drug_indication_cases_2012_2024.parquet","2015Q4"),("target","faers_v2_new_drug_nonhepatic_indication_cases_2012_2024.parquet","2022Q4")]:
        cnt=defaultdict(Counter);full=defaultdict(Counter)
        for batch in pq.ParquetFile(one(name)).iter_batches(columns=[ID,"quarter","indication_terms"]):
            for i,q,ts in batch.to_pandas().itertuples(index=False,name=None):
                if i not in ids:continue
                for t in ts:
                    t=norm(t)
                    if informative(t):
                        full[i][t]+=1
                        if q<=cut:cnt[i][t]+=1
        result[g]=tops("cached cutoff "+g,cnt)
        details=tops("cached full "+g,full)
        if g=="target":
            full_target=details
    base={i:sorted((t for t in v if informative(t)),key=lambda t:(-v[t],t))[0] for i,v in raw["cutoff"].items() if any(informative(t) for t in v)}
    labels=base.copy()
    supplements={}
    for d in result.values():
        for i,(t,*_) in d.items():
            if i not in labels:
                labels[i]=t;supplements[i]=t
    summarize("FAERS cutoff with cached fallback",labels)
    summarize("FAERS cutoff with cached fallback to SOC",{i:s for i,t in labels.items() if (s:=unique(soc.get(t,set())))})
    return dict(cached_cutoff=result,cached_target_full=full_target,cutoff_fallback=supplements)


def soc_by_source(raw):
    australia=pd.read_csv(one("australia_daen_official_reaction_summary.csv"))
    maps={"Australia DAEN":defaultdict(set),"Canada Vigilance":defaultdict(set)}
    for r in australia.itertuples():
        if norm(r.meddra_reaction_term) and norm(r.meddra_system_organ_class):
            maps["Australia DAEN"][norm(r.meddra_reaction_term)].add(norm(r.meddra_system_organ_class))
    with one("reactions.txt").open(encoding="utf8",errors="replace",newline="") as stream:
        for r in csv.reader(stream,delimiter="$"):
            if r and r[5] and r[7]:maps["Canada Vigilance"][norm(r[5])].add(norm(r[7]))
    for series,terms in raw.items():
        if series=="quarters":continue
        chosen={i:min((t for t in v if informative(t)),key=lambda t:(-v[t],t)) for i,v in terms.items() if any(informative(t) for t in v)}
        for name,m in maps.items():
            summarize(f"{name} observed SOC / FAERS {series}",{i:s for i,t in chosen.items() if (s:=unique(m.get(t,set())))})
    return {name:len(m) for name,m in maps.items()}

def main():
    (RESULTS).mkdir(exist_ok=True)
    scanned=inventory()
    details=static()
    soc=other_sources()
    details["salt_suffixes"]=salt_sensitivity()
    raw=faers()
    details["raw_salt_fallback"]=raw_salt_fallback(raw,soc,details["salt_suffixes"])
    details.update(derived_cutoff(raw,soc))
    details["soc_terms_by_source"]=soc_by_source(raw)
    finish(raw,details,soc,scanned)






def raw_salt_fallback(data,soc,suffixes):
    # Revisit only identities lacking a known PT by their frozen cutoff.
    # Apply the same counterion list and require a unique owner across BOTH cohorts.
    known={k:min((t for t in v if informative(t)),key=lambda t:(-v[t],t)) for k,v in data["cutoff"].items() if any(informative(t) for t in v)}
    missing=ids-known.keys()
    bases=defaultdict(set)
    def base(n):
        words=n.split()
        while len(words)>1 and words[-1] in suffixes:words.pop()
        return " ".join(words)
    for n,v in owners.items():
        if n:bases[base(n)].update(v)
    allowed={n:i for n,v in bases.items() if (i:=unique(v)) in missing and n.isascii()}
    probes=[n.encode() for n in allowed]
    probe=re.compile(b"|".join(re.escape(n) for n in probes))
    counts=defaultdict(Counter)
    for p in files:
        if not probes or not re.search(r"ers_ascii_.*zip$",p.name,re.I):continue
        q=p.name[-10:-4].upper()
        if q>"2022Q4":continue
        with zipfile.ZipFile(p) as z:
            h,stream=csvrows(z,"drug");seq=h.index("drug_seq");role=h.index("role_cod")
            fields=[h.index(f) for f in ("drugname","prod_ai") if f in h]
            matched={}
            with stream:
                for line in stream:
                    u=line.upper()
                    if probe.search(u) is None:continue
                    a=u.rstrip(b"\r\n").split(b"$",max(fields)+1)
                    if len(a)<=max(fields) or a[role]!=b"PS":continue
                    named=set()
                    for j in fields:
                        val=a[j].decode("latin1").strip()
                        if val:named.update(bases.get(base(val),set()))
                    i=unique(named)
                    if i in missing and q<=("2015Q4" if i in source_ids else "2022Q4"):
                        k=(a[0],a[seq])
                        matched[k]=i if k not in matched or matched[k]==i else None
            if not matched:continue
            h,stream=csvrows(z,"indi");seq=next(j for j,s in enumerate(h) if s in ("drug_seq","indi_drug_seq"));pt=h.index("indi_pt")
            hits=set()
            with stream:
                for line in stream:
                    a=line.rstrip(b"\r\n").split(b"$")
                    if len(a)>pt and (i:=matched.get((a[0],a[seq]))) and informative(t:=norm(a[pt].decode("latin1"))):
                        hits.add((i,a[0],t))
            for i,_,t in hits:counts[i][t]+=1
    records=tops("raw salt fallback only",counts)
    known.update({i:r[0] for i,r in records.items()})
    summarize("FAERS raw with unique salt fallback cutoff",known)
    summarize("FAERS raw with unique salt fallback SOC cutoff",{i:v for i,t in known.items() if (v:=unique(soc.get(t,set())))})
    return records

if __name__=="__main__":
    main()
