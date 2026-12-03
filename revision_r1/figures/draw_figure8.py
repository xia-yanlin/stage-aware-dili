"""Render Figure 8 from the archived source data."""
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
import os
import re
import tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Arc
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
CAL = ANALYSES / '05_external_calibration/results'
OUTPUT = OUT
A,B,C,D,E,S = [pd.read_csv(DATA / f"panel_8{k}.csv", float_precision="round_trip")
               for k in ("A","B","C","D","E","E_summary")]
sources = list(A.sort_values("source_order").source)
metrics = ["AUROC", "Average precision"]
methods = ["Locked model", "Local hepatic count", "Local total reports"]
blue, teal, brown = "#2456c9", "#0f8a7a", "#b4690e"
gray, orange, red = "#5f6b73", "#d48806", "#c9364b"
ink, grid = "#172334", "#dce2e8"
colors = [blue, teal, brown]
states = [gray, orange, red]
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "pdf.fonttype":42,
                     "text.color":ink, "axes.labelcolor":ink, "xtick.color":gray,
                     "ytick.color":ink, "axes.edgecolor":"#a8b3bb", "axes.linewidth":.65,
                     "axes.spines.top":False, "axes.spines.right":False,
                     "lines.solid_capstyle":"round", "axes.axisbelow":True})
W,H = 13.2,12.2
fig = plt.figure(figsize=(W,H),dpi=120,facecolor="white")

def axes(x, top, w, h):
    return fig.add_axes([x/W, 1-(top+h)/H, w/W, h/H])

def label(x,y,s,**kw):
    return fig.text(x/W,1-y/H,s,va="center",**kw)

def heading(x,y,letter,title):
    label(x,y,letter,weight="bold",size=18)
    label(x+.37,y,title,weight="bold",size=13)

def key(x,y,names,cols,markers):
    handles = [Line2D([],[],ls="",marker=m,ms=6,mec=c,mfc="white" if n=="Comparator" else c,
                      label=n) for n,c,m in zip(names,cols,markers)]
    fig.legend(handles=handles,loc="center left",bbox_to_anchor=(x/W,1-y/H),
               borderaxespad=0,ncol=len(names),frameon=False,fontsize=8.7,
               columnspacing=1.2,handlelength=1,handletextpad=.45)

def ticks(ax):
    ax.tick_params(axis="both",length=3,width=.6,labelsize=8.5)
    ax.tick_params(axis="y",length=0,pad=7)
    ax.grid(axis="x",color=grid,lw=.6)

heading(.33,.32,"A","External evaluation design")
heading(6.73,.32,"B","Review burden at 50% recall")
a = axes(.33,.68,6.05,2.95)
a.set(xlim=(0,6.05),ylim=(0,2.95),aspect="equal")
a.axis("off")

def line(points,color,width=1.2):
    a.plot(*zip(*points),color=color,lw=width,solid_joinstyle="round")

def card(x,y,w,h,c,fill):
    shape = FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=0.095",
                           facecolor=fill,edgecolor=c,lw=1.1)
    a.add_patch(shape)
    return shape

def poly(points,color,fill="white",width=1):
    a.add_patch(Polygon(points,closed=True,edgecolor=color,facecolor=fill,lw=width,joinstyle="round"))

def snow(x,y,r,c):
    for angle in np.arange(6)*np.pi/3:
        u=np.array([np.cos(angle),np.sin(angle)])
        v=np.array([-u[1],u[0]])
        origin=np.array([x,y])
        line([origin,origin+r*u],c,1)
        for sign in (-1,1):
            line([origin+.53*r*u,origin+.76*r*u+sign*.23*r*v],c,.9)

def source_icon(i,x,y,c):
    if i==0:
        for side in [-1,1]:
            poly([(x,y+.13),(x+side*.09,y+.17),(x+side*.23,y+.17),
                  (x+side*.23,y-.15),(x+side*.09,y-.15),(x,y-.19)],c)
        poly([(x+.10,y+.16),(x+.16,y+.16),(x+.16,y+.02),(x+.13,y+.05),(x+.10,y+.02)],c,c)
        return
    poly([(x-.17,y+.21),(x+.08,y+.21),(x+.18,y+.11),(x+.18,y-.21),(x-.17,y-.21)],c)
    line([(x+.08,y+.21),(x+.08,y+.11),(x+.18,y+.11)],c,.8)
    if i==1:
        leaf=[(0,1),(.18,.62),(.37,.77),(.30,.25),(.67,.55),(.70,.32),(1,.36),
              (.78,.04),(.91,-.06),(.34,-.48),(.40,-.65),(.07,-.60),(.07,-.94)]
        leaf += [(-u,v) for u,v in reversed(leaf[1:])]
        poly([(x+.13*u,y-.025+.13*v) for u,v in leaf],c,c,.6)
    elif i==2:
        a.add_patch(Circle((x,y-.025),.081,fc=c,ec="none"))
    else:
        angles=np.pi/2+np.arange(14)*np.pi/7
        radii=np.tile([.128,.058],7)
        poly(list(zip(x+radii*np.cos(angles),y-.018+radii*np.sin(angles))),c,c,.65)

card_text = []
box=card(.03,.70,2.25,1.55,blue,"#eff5fc")
x=1.155
a.add_patch(Arc((x,1.90),.33,.44,theta1=0,theta2=180,color=blue,lw=2))
card(x-.25,1.57,.50,.36,blue,blue)
snow(x,1.75,.14,"white")
for y,s,size,weight in [(1.32,"Frozen FAERS model",12,"bold"),(1.04,"Locked weights · no retraining",8.4,"normal")]:
    card_text.append((box,a.text(x,y,s,ha="center",va="center",size=size,weight=weight)))
ys=[2.59,1.85,1.10,.36]
line([(2.28,1.475),(2.62,1.475)],gray)
line([(2.62,ys[-1]),(2.62,ys[0])],gray)
for i,(r,y,c,fill,title) in enumerate(zip(A.itertuples(),ys,[blue,teal,"#6f5899","#c8860a"],
        ["#f2f6fd","#eef8f6","#f5f2f8","#fdf7ea"],["LiverTox","Canada Vigilance","JADER","Australia DAEN"])):
    a.plot(2.62,y,"o",ms=3.2,color=gray)
    a.annotate("",(3.03,y),(2.63,y),arrowprops=dict(arrowstyle="-|>",lw=1,color=gray))
    box=card(3.05,y-.30,2.95,.60,c,fill)
    source_icon(i,3.42,y,c)
    sub=f"n = {r.evaluable_n} · "+("curated reference" if i==0 else "cross-system")
    for dy,s,size,weight in [(.105,title,10.8,"bold"),(-.105,sub,8.1,"normal")]:
        card_text.append((box,a.text(3.80,y+dy,s,size=size,weight=weight,va="center")))

key(7.38,.71,["Model",*methods[1:]],colors,"oDs")
b=axes(7.59,1.00,5.20,2.40)
b.set(xlim=(0,52),ylim=(-.5,2.5),xticks=[0,10,20,30,40],
      xlabel=r"Review fraction ($K_{0.5}/n$, %)")
ticks(b)
aud_b=[]
for i,s in enumerate(sources[1:]):
    center=2-i
    b.axhspan(center-.47,center+.47,color=["#f0f7f5","#f5f2f8","#fcf7ed"][i],lw=0,zorder=-3)
    for j,m in enumerate(methods):
        y=center+.29*(1-j)
        rows=B[(B.source==s)&(B.method==m)]
        txt="Total: NA"
        if len(rows):
            r=rows.iloc[0]
            np.testing.assert_allclose([r.normalized_review_fraction,r.pct/100],r.reviews_for_50pct_recall/r.evaluable_n)
            b.errorbar(r.pct,y,xerr=[[r.pct-r.low_pct],[r.high_pct-r.pct]],fmt="oDs"[j],
                       color=colors[j],ms=5.6,lw=1.4,capsize=3)
            txt=f"{r.reviews_for_50pct_recall}/{r.evaluable_n}"
            aud_b.append(f"| {s} | {m} | {txt} | {r.pct:.3f} [{r.low_pct:.3f}, {r.high_pct:.3f}] |")
        else:
            assert (s,m)==("Australia",methods[2])
        b.text(50.5,y,txt,ha="right",va="center",fontsize=8.8,color=colors[j])
b.set_yticks([2,1,0],[f"{r.source}\nn = {r.evaluable_n}" for r in list(A.itertuples())[1:]])
assert len(B)==len(aud_b)==8

heading(.33,4.12,"C","Model discrimination")
heading(6.73,4.12,"D","Within-source comparison")
key(10.0,4.53,["Model","Comparator"],[blue,gray],"oo")
c_axes=[]
for j,m in enumerate(metrics):
    c=axes(1.19+j*2.72,4.93,2.39,2.58)
    c.set(xlim=(.55,.98),ylim=(-.48,3.45),xticks=[.6,.7,.8,.9],xlabel="Metric value")
    c.set_title(m,fontsize=10.6,weight="bold",pad=9)
    c.set_yticks([3,2,1,0],sources if j==0 else [""]*4)
    ticks(c)
    c_axes.append(c)

d=axes(8.12,4.93,2.42,2.58)
d.set(xlim=(.42,.99),ylim=(-.65,7.65),xticks=[.5,.6,.7,.8,.9],xlabel="Metric value")
d.set_yticks([])
ticks(d)
label(10.78,4.79,"Difference [paired 95% CI]",size=9.1,weight="bold")
metric_wp=pd.read_csv(CAL/"external_metrics_ci.csv")
paired_wp=pd.read_csv(CAL/"external_paired_differences.csv")
comp=["ic025","suspect_hepatic_count","jader_suspect_narrow_hepatic_reports","australia_suspect_hepatobiliary_cases"]
aud_d=[]
delta_labels=[]
assert len(D)==8 and len(C)==4
for r in D.itertuples():
    i,j=sources.index(r.source),metrics.index(r.metric)
    model=C.set_index("source").loc[r.source,["auroc","average_precision"][j]]
    assert r.model_value==model
    metric=["auroc","auprc"][j]
    for score,vals in [("model",[model,r.model_low,r.model_high]),(comp[i],[r.transparent_value,r.comp_low,r.comp_high])]:
        row=metric_wp.query("source==@r.source and score==@score and metric==@metric").iloc[0]
        np.testing.assert_allclose(row[["estimate","ci_low","ci_high"]].astype(float),vals,atol=1e-14,rtol=0)
    row=paired_wp[(paired_wp.source==r.source)&(paired_wp.comparator==comp[i])&(paired_wp.metric==metric)].iloc[0]
    np.testing.assert_allclose(row[["estimate","ci_low","ci_high"]].astype(float),
                               [r.model_minus_transparent,r.diff_low,r.diff_high],atol=1e-14,rtol=0)
    c=c_axes[j]
    c.errorbar(model,3-i,xerr=[[model-r.model_low],[r.model_high-model]],fmt="o",color=blue,ms=6,capsize=3,lw=1.5)
    c.text(model,3-i+.18,f"{model:.3f}",color=blue,ha="center",va="bottom",fontsize=9)
    y=7-2*i-.80*j
    d.plot([r.transparent_value,model],[y,y],lw=1.6,color="#a2adb5")
    d.plot(r.transparent_value,y,"o",mfc="white",mec=gray,mew=1.4,ms=7.5)
    d.plot(model,y,"o",color=blue,ms=4.6)
    transform=d.get_yaxis_transform()
    if j==0:
        d.text(-.56,y-.40,r.source,transform=transform,va="center",fontsize=9.3,weight="bold")
    d.text(-.04,y,["AUROC","AP"][j],transform=transform,va="center",ha="right",fontsize=8.1,color=gray)
    delta=f"{r.model_minus_transparent:+.3f} [{r.diff_low:+.3f}, {r.diff_high:+.3f}]"
    delta_labels.append(d.text(1.10,y,delta,transform=transform,va="center",fontsize=9))
    aud_d.append(f"| {r.source} | {r.metric} | {model:.3f} [{r.model_low:.3f}, {r.model_high:.3f}] | {r.transparent_value:.3f} | {delta} |")

heading(.33,8.15,"E","Concordance with local hepatic reports")
key(9.48,8.15,["State 0","State 1","State 2"],states,"o^s")
rng=np.random.default_rng(20261203)
checks=[]
for i,s in enumerate(sources[1:]):
    x=.93+4.08*i
    e=axes(x,9.12,3.66,2.42)
    label(x+1.83,8.60,s,ha="center",size=11.7,weight="bold")
    g=E[E.source==s]
    r=S.set_index("source").loc[s]
    raw=g.log1p_local_hepatic_count.to_numpy()
    zero=raw==0
    plotted=raw.copy()
    plotted[zero]=rng.uniform(-.22,.14,zero.sum())
    assert len(g)==r.n and zero.sum()==r.zeros and set(g.state)=={0,1,2}
    np.testing.assert_allclose(raw,np.log1p(g.local_hepatic_count),rtol=0,atol=2e-14)
    np.testing.assert_allclose(spearmanr(g.raw_probability_state_2,raw).statistic,r.rho,atol=1e-14,rtol=0)
    subtitle=label(x+1.83,8.88,f"ρ = {r.rho:.3f}  |  n = {int(r.n)}  |  zeros = {int(r.zeros)}",
                   ha="center",size=9.4)
    e.set(xlim=(-.025,1.025),ylim=(-.45,7.2),xlabel="State-2 score",xticks=[0,.25,.5,.75,1])
    e.set_xticklabels(["0","0.25","0.5","0.75","1"])
    e.set_yticks([0,2,4,6],["zero","2","4","6"] if i==0 else [""]*4)
    if i==0:
        e.set_ylabel("ln(1 + hepatic reports)")
    ticks(e)
    e.grid(axis="y",color=grid,lw=.55)
    e.axhspan(-.30,.22,fc="#e9edef",lw=0,zorder=.6)
    e.axhline(.22,color="#c7cfd4",lw=.45)
    for st in range(3):
        mask=g.state==st
        points=e.scatter(g.raw_probability_state_2[mask],plotted[mask],s=23,marker="o^s"[st],
                         color=states[st],alpha=.78,edgecolors="white",linewidths=.3,zorder=3+st)
        np.testing.assert_array_equal(points.get_offsets(),np.column_stack([g.raw_probability_state_2[mask],plotted[mask]]))
    checks.append((s,e,r,subtitle,raw.max()))

fig.canvas.draw()
renderer=fig.canvas.get_renderer()
for box,txt in card_text:
    rect=box.get_window_extent(renderer)
    assert all(rect.contains(*p) for p in txt.get_window_extent(renderer).get_points())
rects=[t.get_window_extent(renderer) for t in delta_labels]
assert all(r.x0>d.bbox.x1+10 and r.x1<fig.bbox.x1-20 for r in rects)
assert not any(a.overlaps(b) for i,a in enumerate(rects) for b in rects[i+1:])
aud_e=[]
for s,axis,r,subtitle,maximum in checks:
    bottom=axis.transData.inverted().transform(subtitle.get_window_extent(renderer).p0)[1]
    # Include a conservative marker radius plus stroke, converted from points to y units.
    margin=(np.sqrt(23)/2+.3)*fig.dpi/72*np.diff(axis.get_ylim()).item()/axis.bbox.height
    gap=bottom-maximum-margin
    assert bottom>axis.get_ylim()[1] and gap>=.45
    aud_e.append(f"| {s} | {int(r.n)} | {int(r.zeros)} | {r.rho:.3f} | {maximum:.6f} | {bottom:.6f} | {gap:.6f} |")

pdf=OUTPUT/"Figure8.pdf"
png=OUTPUT/"Figure8.png"
fig.savefig(pdf,facecolor="white")
fig.savefig(png,dpi=600,facecolor="white")
