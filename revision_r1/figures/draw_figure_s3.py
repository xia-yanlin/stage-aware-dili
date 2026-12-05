"""Render Figure S3 from the archived source data."""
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
import os, json, hashlib, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from PIL import Image
DIRS = {'B': ANALYSES/'09_serious_nonserious_subsets/results/severity', 'D': ANALYSES/'09_serious_nonserious_subsets/results', 'E': ANALYSES/'10_therapeutic_class_permutations/results'}
tables={}; audit=[]
for k,p in DIRS.items():
    for f in p.glob('*.csv'):
        tables[k+'/'+f.name]=pd.read_csv(f)
def select(key, **filters):
    t=tables[key]; mask=pd.Series(True,index=t.index)
    for k,v in filters.items(): mask &= t[k].eq(v)
    a=t[mask]; assert len(a)==1,(key,filters,len(a))
    row=a.iloc[0]; audit.append((key,int(a.index[0])+2,filters,row.to_dict()))
    return row
blue,teal,amber,red,gray,ink='#2456c9','#0f8a7a','#d48806','#c9364b','#5f6b73','#172334'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':ink,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':ink,'axes.edgecolor':'#bdc5cc','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'pdf.fonttype':42,'ps.fonttype':42,'pdf.compression':0,'figure.facecolor':'white','savefig.facecolor':'white'})
fig=plt.figure(figsize=(13.4,11.4))
def txt(x,y,s,**kw): return fig.text(x,y,s,**kw)
def heading(x,y,letter,title):
    txt(x,y,letter,fontsize=19,weight='bold');txt(x+.031,y+.002,title,fontsize=12.5,weight='bold')
def axis(rect):
    a=fig.add_axes(rect); a.tick_params(axis='y',length=0);a.grid(axis='x',color='#e9edf1',lw=.6);a.set_axisbelow(True);return a
def point(a,x,lo,hi,y,color,marker='o'):
    a.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt=marker,color=color,ms=5.2,capsize=2.5,lw=1.4,zorder=3)
heading(.035,.958,'A','Performance after subset retraining')
heading(.535,.958,'B','Severity features attenuate reporting skew')
fig.add_artist(plt.Line2D([.035,.965],[.502,.502],transform=fig.transFigure,color='#dce1e6',lw=.9))
heading(.035,.476,'C','Robustness across therapeutic classes')
heading(.535,.476,'D','Signal beyond fine therapeutic classes')

ak='D/subset_metrics_common231.csv'
methods=['full_report_F0','serious_retrained_196','non_serious_retrained_196','serious_case_count','non_serious_case_count']
ar=[select(ak,method=m) for m in methods]
labels=['Full-report F0','Serious-only retrained','Non-serious-only retrained','Serious hepatic count','Non-serious hepatic count']
colors=[blue,red,teal,'#9aa3ac','#9aa3ac']
txt(.066,.925,'Top-40 hits (n = 231):  '+ ' / '.join(f'{int(r.top40)}' for r in ar[:3])+'\nF0 / serious / non-serious',fontsize=9.2,weight='bold')
for j,(metric,title,lim) in enumerate([('rps_EM_T1','EM prior-shift (T = 1) RPS  ↓',(.13,.32)),('any_auroc','Any-concern AUROC  ↑',(.58,.9)),('conditional_auroc','Established | any AUROC  ↑',(.58,.94))]):
    a=axis([.208,.792-j*.124,.274,.082]);a.set_xlim(lim);a.set_ylim(-.6,4.7)
    for i,r in enumerate(ar):
        point(a,r[metric],r[metric+'_lo'],r[metric+'_hi'],4-i,colors[i], 'o' if i<3 else 's')
        a.text(1.015,4-i,f'{r[metric]:.3f}',transform=a.get_yaxis_transform(),va='center',fontsize=8.2,color=colors[i] if i<3 else gray)
    a.set_yticks(range(5),labels[::-1],fontsize=8.2);a.set_title(title,loc='left',fontsize=9.5,weight='bold',pad=4);a.tick_params(axis='x',labelsize=8.2,pad=2)

bk='B/severity_skew_metrics.csv';br=[]
for j,(sev,title) in enumerate([('death_fraction_all','All-report death fraction'),('serious_fraction_all','Overall serious fraction')]):
    a=axis([.738,.784-j*.172,.215,.115]);a.set_xlim(.08,.66);a.set_ylim(-.65,3.7)
    for i,(score,c) in enumerate(zip(['F0_p2','F4_p2','hepatic_case_count','ic025'],[blue,amber,gray,teal])):
        r=select(bk,score=score,severity=sev);br.append(r);point(a,r.rho,r.ci95_low,r.ci95_high,3-i,c)
        a.text(1.02,3-i,f'{r.rho:.3f}',transform=a.get_yaxis_transform(),va='center',fontsize=8.2,color=c)
    a.set_yticks(range(4),['IC025','Hepatic case count','F4: 24 markers removed','F0: 24 markers retained'],fontsize=8.3)
    a.set_title(title,loc='left',fontsize=10,weight='bold',pad=6)
    a.set_xlabel('Spearman ρ',fontsize=8.8,labelpad=3)
delta=select(bk,score='F0_minus_F4_rho',severity='death_fraction_all')
txt(.566,.536,f"Death fraction (F0 − F4):  Δρ = {delta.rho:.3f} [{delta.ci95_low:.3f}, {delta.ci95_high:.3f}]",color=blue,weight='bold',fontsize=9.5)

sk='E/stratified_metrics.csv';sr=[]
neo='NEOPLASMS BENIGN, MALIGNANT AND UNSPECIFIED (INCL CYSTS AND POLYPS)'
for system,group in [('LiverTox_binary','Antineoplastic'),('LiverTox_binary','Non-antineoplastic (mapped)'),('LiverTox_class','Unmapped'),('FAERS_SOC_class',neo),('FAERS_SOC_class','Other_mapped_SOC')]:
    sr.append(select(sk,system=system,group=group,method='F0',metric='conditional_auc'))
a=axis([.278,.268,.201,.154]);a.set_xlim(.5,1.02);a.set_ylim(-.55,4.7)
cl=['LiverTox: antineoplastic','LiverTox: non-antineoplastic','LiverTox: unmapped','FAERS SOC: neoplasms','FAERS SOC: other mapped']
for i,r in enumerate(sr):
    point(a,r.estimate,r.lo,r.hi,4-i,blue if i<3 else teal)
    a.text(1.02,4-i,f'{r.estimate:.3f}',transform=a.get_yaxis_transform(),va='center',fontsize=8.2)
a.set_yticks(range(5),[f'{s} (n={int(r.n)})' for s,r in zip(cl,sr)][::-1],fontsize=8.2)
a.set_title('Conditional AUROC',fontsize=9.5,loc='left',weight='bold',pad=5);a.tick_params(axis='x',labelsize=8.2)
ks=[select(sk,system='LiverTox_binary',group=g,method='F0',metric='k50_fraction') for g in ['Antineoplastic','Non-antineoplastic (mapped)']]

rk='E/adjusted_regressions.csv';rr=[]
for sys,mod in [('LiverTox_class','M1'),('LiverTox_class','M3'),('FAERS_SOC_class','M2'),('FAERS_SOC_class','M3')]:
    rr.append(select(rk,endpoint='conditional',system=sys,model=mod,method='MLE',term='F0_logit'))
a=axis([.278,.066,.201,.132]);a.set_xscale('log');a.set_xlim(.8,8);a.set_ylim(-.6,3.7);a.axvline(1,ls='--',color=gray,lw=1)
for i,r in enumerate(rr):
    point(a,r.OR,r.lo,r.hi,3-i,blue if i<2 else teal)
    a.text(1.02,3-i,f'{r.OR:.2f}',transform=a.get_yaxis_transform(),va='center',fontsize=8.2)
a.set_yticks(range(4),['FAERS: + Era + Class + cases','FAERS: + Era + Class','LiverTox: + Era + Class + cases','LiverTox: + Era + Class'],fontsize=8.2)
a.set_xticks([1,2,4,8]);a.xaxis.set_major_formatter(ScalarFormatter());a.minorticks_off();a.tick_params(axis='x',labelsize=8.2)
a.set_title('Adjusted OR per 1-unit logit(p₂) (n = 165)',fontsize=9.5,loc='left',weight='bold',pad=5)

pk='E/within_class_permutations.csv';draws=tables['E/permutation_draws.csv'];checks=[]
for i,sys in enumerate(['LiverTox_fine','FAERS_SOC_fine']):
    for j,metric in enumerate(['top40','conditional_auc']):
        r=select(pk,system=sys,scope='all_unmapped_fixed',metric=metric)
        ds=draws[(draws.system==sys)&(draws.scope==r.scope)];v=ds[metric].to_numpy()
        assert len(v)==r.B==5000 and ds.draw.nunique()==len(v) and np.isfinite(v).all()
        extreme=int(np.sum(v>=r.observed));q=np.quantile(v,[.025,.5,.975]);p=(1+extreme)/(len(v)+1)
        assert extreme==r.extreme_count and np.allclose(q,[r.null_lo,r.null_median,r.null_hi],atol=1e-12) and np.isclose(p,r.p)
        checks.append({'system':sys,'metric':metric,'draws':len(v),'unique_ids':ds.draw.nunique(),'extreme':extreme,'p_recomputed':p,'quantiles':q.tolist()})
        a=axis([.574+j*.217,.288 if i==0 else .072,.177,.112 if i==0 else .112]);c=blue if i==0 else teal
        bins=np.arange(-.5,30.5,1) if j==0 else np.linspace(.3,.9,31)
        a.axvspan(r.null_lo,r.null_hi,color='#e1e4e8',zorder=0)
        a.hist(v,bins=bins,color=c,alpha=.8,edgecolor='white',linewidth=.3)
        a.axvline(r.observed,color=red,lw=2.4)
        a.set_xlim((0,30) if j==0 else (.3,.9));a.set_ylim(0,a.get_ylim()[1]*1.05)
        a.set_xticks([0,10,20,30] if j==0 else [.3,.5,.7,.9]);a.tick_params(labelsize=8.2)
        if j==0:a.set_ylabel('Permutations',fontsize=8.4)
        a.set_title(f"Observed = {r.observed:.0f}" if j==0 else f"Observed = {r.observed:.3f}",loc='right',fontsize=9.2,color=red,weight='bold',pad=19)
        a.text(1,1.07,f'p = {r.p:.4f}',transform=a.transAxes,ha='right',fontsize=8.2,color=red)
        a.text(.03,.94,f"Null median\n{r.null_median:.0f}" if j==0 else f"Null median\n{r.null_median:.3f}",transform=a.transAxes,va='top',fontsize=8.2,bbox={'fc':'white','ec':'none','alpha':.9,'pad':2})
        if i==1:a.set_xlabel('Top-40 established hits' if j==0 else 'Conditional AUROC',fontsize=8.6,labelpad=5)
        if j==0:
            txt(.566,.442-i*.216,f"{'LiverTox' if i==0 else 'FAERS SOC'} · {int(r.fine_mapped_classes)} fine classes · {int(r.B):,} draws",fontsize=9.3,weight='bold',color=c)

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

fig.savefig(OUT/'Figure_S3.pdf')
fig.savefig(OUT/'Figure_S3.png',dpi=600)
im=Image.open(OUT/'Figure_S3.png').convert('RGB');im.save(OUT/'Figure_S3.png',dpi=(600,600))
pdf=(OUT/'Figure_S3.pdf').read_bytes();version=re.search(rb'%PDF-(\d\.\d)',pdf).group(1).decode()
image_count=len(re.findall(rb'/Subtype\s*/Image\b',pdf));fonts=len(re.findall(rb'/FontFile2\b',pdf))
assert float(version)<=1.5 and image_count==0 and fonts>0 and b'/Subtype /Type3' not in pdf
with Image.open(OUT/'Figure_S3.png') as check:
    assert check.mode=='RGB' and check.size==(8040,6840) and all(abs(d-600)<.02 for d in check.info['dpi'])
