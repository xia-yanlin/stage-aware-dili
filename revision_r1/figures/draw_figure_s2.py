"""Render Figure S2 from the archived source data."""
import argparse
import os
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "revision_r1/figures/data"
ANALYSES = REPO_ROOT / "revision_r1/analyses"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
OUT = args.out.resolve()
OUT.mkdir(parents=True, exist_ok=True)
cache = tempfile.TemporaryDirectory(dir=OUT)
os.environ["MPLCONFIGDIR"] = cache.name
import hashlib
import io
import json
import os
import re
import tempfile
import zlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.cbook import boxplot_stats
from PIL import Image
from fontTools.ttLib import TTFont
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
SRC = ANALYSES / '08_rps_calibration_burst/results'
def csv(name):
    return pd.read_csv(SRC / (name + ".csv"), float_precision="round_trip")


meta = json.loads((SRC / "summary.json").read_text(encoding="utf-8-sig"))
a = csv("em_paired_diffs").set_index(["comparison", "method"])
b = csv("rps_em_and_murphy").set_index(["model", "method"])
assert a.index.is_unique and b.index.is_unique
drugs = csv("burst_shap_analysis")
groups = csv("burst_group_summary").set_index("group")
tests = csv("burst_group_tests").set_index("metric")
cases = csv("burst_top15_state2")
idcol = "analysis_active_moiety_id"
assert len(drugs) == drugs[idcol].nunique() == 264
pd.testing.assert_frame_equal(cases.reset_index(drop=True),
    drugs.loc[drugs.top15 & drugs.state.eq(2)].reset_index(drop=True))
assert cases.shape[0] == 2
assert drugs.sort_values(["burst_value", idcol], ascending=[False, True]).top15.tolist() == [True]*15 + [False]*249
blue, teal, amber, red, gray, ink = "#2456c9", "#0f8a7a", "#d48806", "#c9364b", "#5f6b73", "#172334"
rule = "#d9dfe3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
    "axes.labelcolor": ink, "xtick.color": gray, "ytick.color": gray, "axes.edgecolor": rule,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white"})
fig = plt.figure(figsize=(13, 9.6))


def label(x, y, s, size=10, **kw):
    fig.text(x, y, s, fontsize=size, va="center", **kw)


def panel(x, y, letter, title):
    label(x, y, letter, 18, weight="bold", color=blue)
    label(x+.033, y, title, 15, weight="bold")


def legend(x, y, items, cols):
    handles = [Line2D([], [], color=c, marker=m, markerfacecolor=f, lw=0, markersize=6)
               for _, c, m, f in items]
    fig.legend(handles, [v[0] for v in items], loc="upper left", bbox_to_anchor=(x,y),
               ncol=cols, frameon=False, columnspacing=1.2, handlelength=1, borderaxespad=0,
               handletextpad=.45, fontsize=9)


def minus(v, n):
    return f"{v:.{n}f}".replace("-", "−")


def ptext(p):
    return "p < 0.001" if p < .001 else f"p = {p:.3f}"


panel(.031,.962,"A","Paired differences in ranked probability score")
panel(.525,.962,"B","Murphy decomposition of RPS")
methods = ["raw","EM_WP5","EM_T1","oracle_prior"]
styles = [("Raw",gray,"o","white"), ("EM prior-shift",blue,"o",blue),
          ("EM (T = 1)",teal,"D",teal), ("Oracle prior",amber,"s",amber)]
legend(.042,.937,styles,4)
legend(.543,.937,[("Raw",gray,"o","white"),styles[1]],2)
ax = fig.add_axes([.049,.558,.297,.324])
ax.set(xlim=(-.042,.012), ylim=(-.6,14.7), yticks=[], xticks=[-.04,-.03,-.02,-.01,0,.01],
       xlabel="ΔRPS  (F0 − comparator)")
ax.tick_params(length=3)
ax.axvline(0,ls=(0,(3,3)),color=gray,lw=.9)
label(.048,.897,"← Favors full model (F0)",10,color=blue)
label(.359,.897,"EM prior-shift  ·  ΔRPS, p",9,color=blue,weight="bold")
comparators = ["base_plus_age","F1","F2"]
titles = ["vs Base + market age", "vs F1 (no phenotype block)", "vs F2 (no explicit DILI terms)"]
arows, brows, crows, boxes = [], [], [], []
for g,(model,title) in enumerate(zip(comparators,titles)):
    y = 13.5-5*g
    ax.text(-.042,y+.72,title,fontsize=10,weight="bold",va="center",
            bbox=dict(facecolor="white",edgecolor="none",pad=1))
    for j,(method,(_,color,marker,fill)) in enumerate(zip(methods,styles)):
        r = a.loc["F0_minus_"+model, method]
        v,lo,hi,p = r[["delta_rps","ci_low","ci_high","p_two_sided_centered_bootstrap"]]
        np.testing.assert_allclose(v,b.loc[("F0",method),"rps"]-b.loc[(model,method),"rps"],atol=1e-14,rtol=0)
        assert lo <= v <= hi and (hi < 0 if method != "raw" else v > 0)
        pos = y-j*.84-.15
        ax.errorbar(v,pos,xerr=[[v-lo],[hi-v]],fmt=marker,color=color,mfc=fill,ms=6,
                    elinewidth=1.8 if method=="EM_WP5" else 1.2,capsize=2.5)
        annotation = minus(v,4)+", "+ptext(p)
        if method=="EM_WP5":
            ax.text(1.044,pos,annotation,transform=ax.get_yaxis_transform(),va="center",
                    color=blue,fontsize=9.5,weight="bold")
        arows.append([model,method,v,lo,hi,p,annotation if method=="EM_WP5" else "—"])

models = ["F0","base_plus_age","F1","F2","case_count"]
names = ["F0 (full)","Base + market age","F1 (no phenotype)","F2 (no explicit DILI)","Hepatic case count"]
axes_b = []
for k,(col,title,limits,ticks) in enumerate([
        ("reliability_10bin","Reliability error (REL ↓)",(.012,.071),[.02,.04,.06]),
        ("resolution_10bin","Resolution gain (RES ↑)",(.033,.056),[.035,.045,.055])]):
    bx = fig.add_axes([[.652,.840][k],.582,.131,.279])
    bx.set(xlim=limits,ylim=(4.55,-.55),yticks=range(5),yticklabels=names if k==0 else [],xticks=ticks)
    bx.set_title(title,fontsize=10.5,weight="bold",pad=12)
    bx.tick_params(axis="y",length=0,pad=6,labelsize=9)
    bx.tick_params(axis="x",length=3,labelsize=9)
    bx.grid(axis="x",color=rule,linewidth=.6)
    bx.set_axisbelow(True)
    bx.axhspan(-.49,.49,color="#eef3ff",zorder=-2)
    em = b.loc[[(m,"EM_WP5") for m in models],col].to_numpy()
    assert (em.argmin() if k==0 else em.argmax()) == 0
    for i,m in enumerate(models):
        raw,cal = [b.loc[(m,t),col] for t in ["raw","EM_WP5"]]
        bx.plot([raw,cal],[i,i],color=gray,lw=1.25)
        bx.plot(raw,i,"o",mfc="white",mec=gray,ms=6)
        bx.plot(cal,i,"o",color=blue,ms=6)
        if i==0:
            bx.annotate(minus(cal,5),(cal,i),xytext=(10,-17),textcoords="offset points",
                        ha="center",fontsize=9,color=blue,weight="bold")
    axes_b.append(bx)
for m in models:
    for t in ["raw","EM_WP5"]:
        s=b.loc[m,t]
        np.testing.assert_allclose(s.rps,s.reliability_10bin-s.resolution_10bin+s.uncertainty+s.binning_correction,atol=1e-12,rtol=0)
        brows.append([m,t,s.rps,s.reliability_10bin,s.resolution_10bin,s.binning_correction])

fig.add_artist(Line2D([.031,.972],[.490,.490],transform=fig.transFigure,color=rule,lw=.9))
panel(.031,.454,"C","Dynamic-feature contributions in burst-reporting drugs")
metrics = ["dynamic_abs_shap_share","dynamic_state2_net_shap"]
group_names = ["top15","rest249"]
chunks = [drugs[drugs.top15],drugs[~drugs.top15]]
rng = np.random.default_rng(20261201)
jitter = [rng.uniform(-.105,.105,len(frame)) for frame in chunks]
pooled = groups.dynamic_abs_share_pooled
med = groups.dynamic_net_median
neg = int(groups.loc["top15","dynamic_net_negative_n"])
assert neg == len(chunks[0])
subtitles = [f"Pooled share: {100*pooled.top15:.1f}% vs {100*pooled.rest249:.1f}%",
             f"Median: {minus(med.top15,3)} vs {minus(med.rest249,3)}    ·    {neg}/{len(chunks[0])} burst drugs below zero"]
for k,(metric,title) in enumerate(zip(metrics,["Dynamic-feature |SHAP| share (%)","Net State-2 dynamic SHAP (logit)"])):
    left=[.074,.559][k]
    label(left,.410,title,13,weight="bold")
    label(left,.379,subtitles[k],10,color=ink)
    cx=fig.add_axes([left,.077,.389,.272])
    cx.set(xlim=(-.44,1.44),xticks=[0,1],xticklabels=["Top-15 burst-reporting drugs","Remaining 249 drugs"],
           ylim=[(13,41),(-.7,.4)][k],yticks=[[15,20,25,30,35,40],[-.6,-.4,-.2,0,.2,.4]][k])
    cx.tick_params(axis="both",length=0,pad=6)
    cx.grid(axis="y",lw=.6,color=rule)
    cx.set_axisbelow(True)
    if k: cx.axhline(0,color=gray,ls=(0,(4,3)),lw=1)
    factor=[100,1][k]
    for i,(group,data,color) in enumerate(zip(group_names,chunks,[teal,gray])):
        s=groups.loc[group]
        np.testing.assert_allclose([len(data),data.dynamic_abs_shap_sum.sum()/data.all_abs_shap_sum.sum(),
            data.dynamic_state2_net_shap.median(),sum(data.dynamic_state2_net_shap<0),sum(data.state==2)],
            [s.n,s.dynamic_abs_share_pooled,s.dynamic_net_median,s.dynamic_net_negative_n,s.state2_n],rtol=1e-13)
        vals = data[metric].to_numpy()*factor
        stats = boxplot_stats(vals)[0]
        boxes.append([metric,group]+[stats[x] for x in ["whislo","q1","med","q3","whishi"]])
        cx.bxp([stats],positions=[i-.14],widths=.13,showfliers=False,manage_ticks=False,
            patch_artist=True,boxprops=dict(facecolor="white",edgecolor=color,linewidth=1.4),
            whiskerprops=dict(color=color),capprops=dict(color=color),medianprops=dict(color=color,linewidth=2))
        xs = i+.105+jitter[i]
        cx.scatter(xs,vals,s=19 if i==0 else 12,c=color,alpha=.84 if i==0 else .43,linewidths=0)
        if k and i==0:
            for _,case in cases.iterrows():
                idx=np.flatnonzero(data[idcol].eq(case[idcol]))[0]
                xy=(xs[idx],vals[idx])
                name=case.compound_names.split(" hydrochloride")[0]
                cy=-.115 if name=="Remdesivir" else -.52
                cx.scatter(*xy,s=38,c=red,edgecolors="white",linewidths=.7,zorder=5)
                cx.annotate(f"{name}\nF0 {case.F0_rank} → F3 {case.F3_rank}",xy,xytext=(.33,cy),
                    fontsize=9,color=red,va="center",linespacing=1.35,
                    arrowprops=dict(arrowstyle="->",color=red,lw=1,shrinkB=4),zorder=6)
    p=tests.loc[metric,"p_two_sided"]
    u,calc=mannwhitneyu(chunks[0][metric],chunks[1][metric],alternative="two-sided",method="asymptotic")
    np.testing.assert_allclose([u,calc],[tests.loc[metric,"U"],p],rtol=1e-12,atol=0)
    mant,exp=f"{p:.2e}".split("e")
    sig=mant+" × 10"+str(int(exp)).translate(str.maketrans("-0123456789","⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    cx.text(.99,1.015,"Mann–Whitney p = "+sig,transform=cx.transAxes,ha="right",va="bottom",fontsize=9)
    crows.append([metric,u,p,sig])

# Preserve data and panel geometry; enlarge small labels for the final A4 page.
from matplotlib.text import Text
for artist in fig.findobj(match=Text):
    size = artist.get_fontsize()
    if artist.get_text().strip() and size < 12:
        artist.set_fontsize(max(11.3, size * 1.20))
fig.canvas.draw()
_renderer = fig.canvas.get_renderer()
_outside = []
for artist in fig.findobj(match=Text):
    if not artist.get_visible() or not artist.get_text().strip():
        continue
    bounds = artist.get_window_extent(_renderer)
    if bounds.x0 < -1 or bounds.y0 < -1 or bounds.x1 > fig.bbox.width + 1 or bounds.y1 > fig.bbox.height + 1:
        _outside.append(artist.get_text())
assert not _outside, ("Text outside figure canvas", _outside)

pdf, png = OUT/"Figure_S2.pdf", OUT/"Figure_S2.png"
fig.savefig(pdf,metadata={"Title":"Supplementary Figure S2"})
canvas = io.BytesIO()
fig.savefig(canvas,format="png",dpi=600,facecolor="white")
plt.close(fig)
with Image.open(canvas) as original:
    rgb=original.convert("RGB")
    rgb.save(png,dpi=(600,600))
canvas.close()
with Image.open(png) as check:
    assert check.size==(7800,5760) and check.mode=="RGB" and check.getpixel((0,0))==(255,255,255)
    dpi=check.info["dpi"]
    np.testing.assert_allclose(dpi,600,atol=.01,rtol=0)

# Matplotlib emits a classic PDF xref table. Inspect every referenced object
# dictionary and open each embedded FontFile2 stream with fontTools.
blob=pdf.read_bytes()
version=blob.splitlines()[0].decode()
assert version in ("%PDF-1.4","%PDF-1.5")
start=int(re.search(rb"startxref\s+(\d+)\s+%%EOF\s*$",blob)[1])
xref=blob[start:].splitlines()
assert xref[0]==b"xref"
first,count=map(int,xref[1].split())
assert first==0
offsets=sorted(int(line[:10]) for line in xref[2:2+count] if line.split()[-1]==b"n")
objects={}
for off,end in zip(offsets,offsets[1:]+[start]):
    obj=blob[off:end]
    objects[int(obj.split()[0])]=obj
dicts=b"\n".join(v.partition(b"stream")[0] for v in objects.values())
assert not re.search(rb"/Subtype\s*/(?:Image|Type3)\b",dicts)
refs=re.findall(rb"/FontFile2\s+(\d+) 0 R",dicts)
fonts=re.findall(rb"/Subtype\s*/CIDFontType2\b",dicts)
assert len(refs)==len(fonts)>0
for ref in refs:
    header,stream=objects[int(ref)].split(b"stream\n",1)
    assert b"FlateDecode" in header and "glyf" in TTFont(io.BytesIO(zlib.decompress(stream)))
