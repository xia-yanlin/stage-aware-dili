"""Render Figure 4 from the archived source data."""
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
import io, csv, json, hashlib, re, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib.text import Text
from scipy.stats import gaussian_kde
from PIL import Image
names = ['Figure4A_Feature_Distributions.csv','Figure4_panelB_block_ablation.csv',
         'Figure4_panelC_signed_permutation_importance.csv','Figure4_panelD_shap_dependence_points.csv',
         'Figure4_panelD_shap_dependence_smooths.csv']
tables, raw_hashes = [], {}
for name in names:
    raw = (DATA/name).read_bytes()
    raw_hashes[name] = hashlib.sha256(raw).hexdigest()
    df = pd.read_csv(io.BytesIO(raw), float_precision='round_trip')
    # Independent CSV parser confirms every numeric input at float64 precision.
    records = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    for col in df.select_dtypes(include='number'):
        np.testing.assert_array_equal(df[col].to_numpy(), np.array([float(r[col]) for r in records]))
    tables.append(df)
A,B,C,P,S = tables
assert [len(x) for x in tables] == [16,8,15,4304,1280]
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9, 'pdf.fonttype':42,
 'ps.fonttype':42,'axes.linewidth':.7,'axes.edgecolor':'#7b8490',
 'text.color':'#253244','axes.labelcolor':'#253244','xtick.color':'#465365',
 'ytick.color':'#465365','savefig.facecolor':'white','figure.facecolor':'white'})
colors = {'phenotype':'#c9364b','context':'#7b52ab','pv':'#0f8a7a','dynamic':'#c8860a'}
labels = {'phenotype':'Phenotype','context':'Context','pv':'Disproportionality','dynamic':'Dynamics'}
fig = plt.figure(figsize=(12.8,12.6), facecolor='#FFFFFF')
def panel(letter,x,y): fig.text(x,y,letter,fontsize=17,fontweight='bold',va='top',color='#17273c')
panel('A',.025,.978); panel('B',.525,.978); panel('C',.025,.493); panel('D',.525,.493)
def clean(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(length=3,width=.6,labelsize=8)
def legend_blocks(keys): return [Patch(facecolor=colors[k],edgecolor='none',label=labels[k]) for k in keys]

# A: pcolormesh explicitly stays vector; no imshow or rasterized colorbar.
axA = fig.add_axes([.263,.612,.224,.300])
cols = [f'{cohort}_state_{i}_z_median' for cohort in ['source','target'] for i in range(3)]
matrix = A[cols].to_numpy()
cmap = LinearSegmentedColormap.from_list('blue_cream_brick',['#185a82','#5fa2b8','#f5f0dc','#eba14e','#c83b4b'],256)
mesh = axA.pcolormesh(np.arange(7), np.arange(17), matrix, cmap=cmap,vmin=-1.5,vmax=1.5,
                     edgecolors='white',linewidth=.8,rasterized=False)
np.testing.assert_array_equal(np.asarray(mesh.get_array()).reshape(16,6),matrix)
axA.set_ylim(16,0); axA.set_xlim(0,6)
axA.set_xticks(np.arange(6)+.5,['S0','S1','S2']*2)
axA.xaxis.tick_top(); axA.tick_params(axis='x',length=0,pad=7,labelsize=9)
axA.set_yticks(np.arange(16)+.5,A.feature_label,fontsize=8.3)
axA.tick_params(axis='y',length=0,pad=13)
for sp in axA.spines.values(): sp.set_visible(False)
axA.axvline(3,color='#253244',lw=1.7)
for i,row in A.iterrows():
    axA.add_patch(Rectangle((-.31,i+.06),.17,.88,facecolor=colors[row.block],edgecolor='none',clip_on=False))
axA.text(.25,1.105,'DEVELOPMENT',transform=axA.transAxes,ha='center',fontsize=9.2,fontweight='bold',color='#2b5990')
axA.text(.75,1.105,'TARGET',transform=axA.transAxes,ha='center',fontsize=9.2,fontweight='bold',color='#078c8c')
cax=fig.add_axes([.263,.574,.224,.012])
cax.pcolormesh(np.linspace(-1.5,1.5,257),[0,1],np.linspace(-1.5,1.5,256)[None,:],cmap=cmap,vmin=-1.5,vmax=1.5,rasterized=False,edgecolors='face',linewidth=0.2,antialiased=False)
cax.set_yticks([]);cax.set_xticks([-1.5,0,1.5],['−1.5','0','+1.5']);cax.tick_params(length=0,labelsize=8,pad=3)
for sp in cax.spines.values(): sp.set_visible(False)
cax.set_xlabel('Development-standardized median',fontsize=8.5,fontweight='bold',labelpad=5)
fig.legend(handles=legend_blocks(['phenotype','context','pv']),loc='center',bbox_to_anchor=(.275,.526),
           frameon=False,ncol=3,fontsize=8.2,handlelength=1.0,handleheight=0.9,handletextpad=.4,columnspacing=1.2)

# B: explicit cohort subtitle, all confidence bounds copied without rounding.
fig.text(.554,.938,'Development repeated OOF (n=812)',fontsize=9.8,fontweight='bold',color='#253244')
axB=fig.add_axes([.754,.598,.218,.308]);clean(axB)
ys=np.array([0,1,2,3.65,4.65,5.65,6.65,7.65])
axB.set_ylim(8.3,-.9);axB.set_xlim(-.005,.024)
axB.spines[['left']].set_visible(False);axB.set_yticks([])
axB.set_xticks([-.004,0,.008,.016,.024],['−0.004','0','0.008','0.016','0.024'])
axB.grid(axis='x',color='#e1e7ee',lw=.7);axB.set_axisbelow(True)
axB.axvspan(-.004,0,color='#e7f4f4',alpha=.75,lw=0,zorder=0)
axB.axvline(0,ls=(0,(3,3)),color='#667587',lw=1.3)
for i,row in B.iterrows():
    color=colors[['dynamic','context','phenotype'][i]] if i<3 else '#4b5a6a'
    if i<3:
        axB.add_patch(Rectangle((-.89,ys[i]-.43),1.89,.86,transform=axB.get_yaxis_transform(),
                               color=color,alpha=.12,lw=0,clip_on=False,zorder=0))
    line, = axB.plot([row.ci_low,row.ci_high],[ys[i]]*2,color=color,lw=2.3)
    np.testing.assert_array_equal(line.get_xdata(),[row.ci_low,row.ci_high])
    axB.plot([row.ci_low,row.ci_high],[ys[i]]*2,'|',color=color,ms=7.5,mew=1.7)
    pt, = axB.plot(row.delta_rps,ys[i],marker='D' if i<3 else 'o',color=color,ms=7.2 if i<3 else 6.8,mec='white',mew=.6)
    assert pt.get_xdata()[0] == row.delta_rps
    axB.text(-.035,ys[i],row.display_label,transform=axB.get_yaxis_transform(),ha='right',va='center',fontsize=8.3,fontweight='bold' if i<3 else 'normal',color=color if i<3 else '#253244')
axB.text(-.035,-.68,'BLOCK REMOVAL',transform=axB.get_yaxis_transform(),ha='right',fontsize=8.2,fontweight='bold')
axB.text(-.035,3.01,'RESTRICTED SETS',transform=axB.get_yaxis_transform(),ha='right',fontsize=8.2,fontweight='bold')
axB.set_xlabel('ΔRPS = alternative model − full model',fontsize=8.8,fontweight='bold',labelpad=9)

# C: preserve the CSV order on the ascending y axis (largest value at top).
axC=fig.add_axes([.263,.076,.224,.355]);clean(axC)
axC.set_ylim(-.7,14.7);axC.set_xlim(-.0007,.00415)
axC.set_yticks(range(15),C.feature_label,fontsize=8.3);axC.tick_params(axis='y',length=0,pad=7)
axC.set_xticks([-.0005,0,.001,.002,.003,.004],['−.0005','0','.001','.002','.003','.004'])
axC.grid(axis='x',color='#dce5ef',lw=.7);axC.set_axisbelow(True)
axC.axvline(0,color='#728092',lw=1.2,ls=(0,(3,3)))
for i,row in C.iterrows():
    ln,=axC.plot([0,row.oof_permutation_delta_rps],[i,i],color=colors[row.block],lw=2.5)
    assert ln.get_xdata()[1] == row.oof_permutation_delta_rps
    axC.plot(row.oof_permutation_delta_rps,i,'o',color=colors[row.block],ms=7.0,mec='white',mew=.55)
axC.set_xlabel('OOF ΔRPS after permutation',fontsize=9,fontweight='bold',labelpad=9)
fig.legend(handles=[Line2D([],[],marker='o',linestyle='',color=colors[k],markersize=6.5,label=labels[k]) for k in ['phenotype','context','pv','dynamic']],loc='center',bbox_to_anchor=(.365,.463),
           frameon=False,ncol=2,fontsize=8.3,handletextpad=.5,columnspacing=1.5)

# D: all 4304 points and all 1280 supplied smooth vertices, unmodified.
cohorts=[('Source OOF','Development OOF (n=812)','#245bba','-'),('Target frozen','Target frozen (n=264)','#079f9a','--')]
fig.legend(handles=[Line2D([],[],color=c,ls=ls,lw=2.0,marker='o',ms=5.5,mfc=c if ls=='-' else 'none',label=lab) for _,lab,c,ls in cohorts],
           loc='center',bbox_to_anchor=(.765,.465),frameon=False,ncol=2,fontsize=8.3,handlelength=2.2,columnspacing=1.2)
features=['explicit_dili_cases','explicit_dili_fraction','sex_known_fraction_all','hepatic_term_hhi']
titles=['Explicit DILI cases','Explicit DILI fraction','Sex recorded (all)','Hepatic-term HHI']
checks=[]
for j,(feat,title) in enumerate(zip(features,titles)):
    left=[.579,.803][j%2]; bottom=[.270,.050][j//2]
    ax=fig.add_axes([left,bottom,.176,.140]);clean(ax)
    ax.set_title(title,fontsize=9.3,fontweight='bold',pad=29)
    data=P[P.feature==feat]
    xmax=max(data.display_x.max(),S[S.feature==feat].display_x.max())
    ax.set_xlim(-.025*xmax,1.025*xmax)
    lo,hi=data.shap_state_2_logit.min(),data.shap_state_2_logit.max()
    pad=(hi-lo)*.06;ax.set_ylim(lo-pad,hi+pad)
    ax.grid(color='#dce5ef',lw=.65);ax.set_axisbelow(True)
    ax.axhline(0,color='#8393a5',lw=.9)
    den=fig.add_axes([left,bottom+.145,.176,.020],sharex=ax);den.set_axis_off()
    for old,label,color,ls in cohorts:
        pts=data[data.dataset_label==old]
        sm=S[(S.feature==feat)&(S.dataset_label==old)]
        assert len(pts)==(812 if old=='Source OOF' else 264) and len(sm)==160
        x,y=pts.display_x.to_numpy(),pts.shap_state_2_logit.to_numpy()
        sc=ax.scatter(x,y,s=20 if old=='Source OOF' else 22,facecolors=color if old=='Source OOF' else 'none',edgecolors=color,
                      alpha=.22 if old=='Source OOF' else .52,linewidths=.35 if old=='Source OOF' else .85,rasterized=False)
        np.testing.assert_array_equal(sc.get_offsets(),np.column_stack([x,y]))
        line,=ax.plot(sm.display_x,sm.shap_state_2_logit,color=color,ls=ls,lw=2.3)
        np.testing.assert_array_equal(line.get_xdata(),sm.display_x)
        np.testing.assert_array_equal(line.get_ydata(),sm.shap_state_2_logit)
        grid=np.linspace(0,xmax,240); density=gaussian_kde(x)(grid)
        den.fill_between(grid,0,density,color=color,alpha=.14 if old=='Source OOF' else .08,lw=0)
        den.plot(grid,density,color=color,ls=ls,lw=1.2)
        checks.append({'feature':feat,'cohort':label,'points':len(pts),'smooth_vertices':len(sm),'exact_artist_match':True})
    ax.set_xlabel('log(1 + cases)' if j==0 else 'Feature value',fontsize=8,labelpad=3)
    if j%2==0: ax.set_ylabel('State-2 SHAP (logit)',fontsize=8,labelpad=4)
    if j==0: ax.set_xticks([0,2,4,6])
    else: ax.set_xticks([0,.2,.4,.6,.8,1])
    ax.tick_params(labelsize=7.5)

fig.canvas.draw()
visible=[t.get_text() for t in fig.findobj(Text) if t.get_visible()]
assert not any(re.search('source',t,re.I) for t in visible)
assert all(not im.get_rasterized() for ax in fig.axes for im in ax.collections)
fig.savefig(OUT/'Figure4.pdf',facecolor='white',metadata={'Title':'Figure 4','Subject':'Development and target feature interpretation'})
fig.savefig(OUT/'Figure4.png',dpi=600,facecolor='white')
