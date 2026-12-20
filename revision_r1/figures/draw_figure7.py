"""Render Figure 7 from the archived source data."""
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
import sys, os, re, json, zipfile, hashlib, tempfile, itertools
from contextlib import ExitStack
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Ellipse
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr, gaussian_kde
from scipy.spatial.distance import cdist, pdist
from scipy.spatial import cKDTree
from PIL import Image
files = sorted(DATA.glob("Figure7_*.csv"))
A,B,C,D,S,E = [pd.read_csv(p, float_precision="round_trip") for p in files]
summary = json.loads((DATA/"Figure7_source_summary.json").read_text())
mpl.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'pdf.compression':6})
fig = plt.figure(figsize=(12.6,15.8), facecolor='white', dpi=100)
ax = fig.add_axes((0,0,1,1),xlim=(0,724),ylim=(961,0))
ax.axis('off')
ink, grid = '#142033','#cfdae6'
palette = dict(phenotype='#c9364b',context='#7b52ab',dynamic='#c8860a',pv='#0f8a7a',core='#2487b5')
red,blue = '#cf344d','#2d80b8'
unit = 12.6*72/724
def label(x,y,s,size=9,ha='center',bold=False,color=ink,angle=0):
    return ax.text(x,y,str(s),fontsize=size*unit,ha=ha,va='center',weight='bold' if bold else 'normal',
                   color=color,rotation=angle,zorder=8)
def line(x1,y1,x2,y2,col=ink,lw=.8,ls='-',z=2):
    ax.plot([x1,x2],[y1,y2],color=col,lw=lw*unit,ls=ls,zorder=z,solid_capstyle='butt')
def rect(x,y,w,h,col,z=2):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=col,edgecolor='none',zorder=z))
def circle(x,y,r,col,edge='none',lw=.6,z=4):
    ax.add_patch(Ellipse((x,y),2*r,2*r*unit/(15.8*72/961),facecolor=col,edgecolor=edge,linewidth=lw*unit,zorder=z))
for x,y,key in [(10,18,'A'),(10,294,'B'),(444,294,'C'),(444,437,'D'),(10,705,'E')]:
    label(x,y,key,14,'left',True)
names = dict(zip(B.feature,B.feature_label))
names.update(acute_focused_dili_fraction='Acute DILI fraction',acute_focused_dili_cases='Acute DILI cases',
             hepatic_term_effective_diversity='Hepatic effective diversity',death_fraction_all='Death fraction (all)',
             hcp_fraction_all='HCP fraction (all)', quarters_since_first_dili='Quarters since first DILI',
             hepatic_term_case_mentions='Hepatic case mentions',__other_186_features__='Other 186 features')
top = B.sort_values('target_rank').head(15)
assert top.feature.tolist()==summary['panelA_features']
assert len(A)==3960 and A.analysis_active_moiety_id.nunique()==264
assert not A.duplicated(['feature','analysis_active_moiety_id']).any()
assert A.feature_value_percentile.between(0,1).all()
xA=lambda v:405+1090*v
cmap=LinearSegmentedColormap.from_list('percentile',['#27599b','#f3f2f0','#c7354d'],N=256)
for v in [-.2,-.1,0,.1,.2]:
    x=xA(v)
    line(x,40,x,245,grid if v else '#9ba9b6',.7 if v else 1)
    label(x,254,f'{v:.1f}',8)
line(140,40,140,245)
line(140,245,655,245)
label(398,266,'State-2 TreeSHAP contribution on raw-logit scale',10,bold=True)

def pack(xs,diameter):
    # Closest legal vertical offset at the original SHAP coordinate.
    ys=np.zeros(len(xs))
    for i,x in enumerate(xs):
        j=np.searchsorted(xs[:i],x-diameter)
        dx=x-xs[j:i]
        dy=np.sqrt(np.maximum(0,diameter**2-dx**2))
        low,high=ys[j:i]-dy,ys[j:i]+dy
        candidates=np.r_[0.,low,high]
        good=~((candidates[:,None]>low+1e-8)&(candidates[:,None]<high-1e-8)).any(axis=1)
        opts=candidates[good]
        ys[i]=opts[np.argmin(abs(opts))]
    return ys

for r in top.itertuples():
    g=A[A.feature==r.feature].sort_values('shap_state_2_logit')
    assert len(g)==264 and (g.state_2_importance_rank==r.target_rank).all()
    assert np.isclose(g.shap_state_2_logit.abs().mean(),r.target_mean_abs_shap_state_2)
    x=xA(g.shap_state_2_logit.to_numpy())
    y=50+(r.target_rank-1)*13.2
    label(135,y,names[r.feature],9,'right')
    line(137.5,y,140,y)
    # Restore V1's uniform, legible beeswarm circles using deterministic density-shaped
    # vertical offsets bounded strictly within the row band while keeping exact x coordinates.
    kde_x = gaussian_kde(x, bw_method=0.18)(x)
    kde_norm = kde_x / max(kde_x.max(), 1e-12)
    # Deterministic alternating vertical placement within local density envelope
    bins_id = np.floor((x - x.min()) / 4.2).astype(int)
    offsets = np.zeros(len(x))
    for b_id in np.unique(bins_id):
        idx = np.flatnonzero(bins_id == b_id)
        m = len(idx)
        if m == 1:
            offsets[idx[0]] = 0.0
        else:
            # Spread evenly across [-half, +half] proportional to local density, alternating sign
            half = 4.6 * min(1.0, 0.25 + 0.75 * float(np.mean(kde_norm[idx])))
            rank_pos = np.linspace(-half, half, m)
            order_local = np.argsort(g.feature_value_percentile.to_numpy()[idx], kind='stable')
            offsets[idx[order_local]] = rank_pos
    collection=ax.scatter(x,y+offsets,s=21,alpha=0.84,
                          c=g.feature_value_percentile,cmap=cmap,vmin=0,vmax=1,lw=0,zorder=4)
    np.testing.assert_allclose(collection.get_offsets()[:,0],x)
    np.testing.assert_array_equal(collection.get_array(),g.feature_value_percentile)
for i in range(128):
    rect(674,69+i*147/128,8,147/128+.05,cmap(1-i/127))
label(685,69,'High',8,'left')
label(685,216,'Low',8,'left')
label(708,142,'Within-feature percentile',8,bold=True,angle=90)

assert sorted(B.source_rank)==sorted(B.target_rank)==list(range(1,197))
rho=spearmanr(B.source_rank,B.target_rank).statistic
shared=(B.source_rank<=10)&(B.target_rank<=10)
assert np.isclose(rho,summary['panelB_rank_spearman']) and shared.sum()==summary['panelB_top10_overlap']==9
assert (shared==B.shared_top10).all() and (B.label_top15_target==(B.target_rank<=15)).all()
bx=lambda k:55+211*np.log(k)/np.log(196)
by=lambda k:373+211*np.log(k)/np.log(196)
for k in [1,5,10,25,50,100,196]:
    x,y=bx(k),by(k)
    line(x,364,x,589,grid,.75)
    line(46,y,271,y,grid,.75)
    label(x,600,k,9)
    label(40,y,k,9,'right')
line(46,364,46,589)
line(46,589,271,589)
line(bx(1),by(1),bx(196),by(196),'#778392',1,'--')
label(157,614,'Development importance rank',11,bold=True)
label(11,478,'Target importance rank',11,bold=True,angle=90)
label(262,379,f'ρ = {rho:.3f}',10,'right',True)
label(262,392,f'Top-10 overlap = {shared.sum()}/10',10,'right',True)
label(306,326,'Target Top 15',10.5,'left',True)
tail=B[B.target_rank>15]
background=np.column_stack([bx(tail.source_rank),by(tail.target_rank)])
ax.scatter(*background.T,s=5.8**2*unit**2,c=tail.block.map(palette),alpha=.83,edgecolors='white',linewidths=.23,zorder=3)
anchors=np.column_stack([bx(top.source_rank),by(top.target_rank)])
positions=[]
for i,(p,r) in enumerate(zip(anchors,top.itertuples())):
    # Keep nearby lower-ranked points and all other numbered centres unobstructed.
    candidates=p+np.array([(dx,dy) for dx in range(-29,30) for dy in range(-29,30)])
    ok=(candidates[:,0]>50)&(candidates[:,0]<266)&(candidates[:,1]>370)&(candidates[:,1]<582)
    ok &= np.min(cdist(candidates,background),axis=1)>10.5
    ok &= np.min(cdist(candidates,np.delete(anchors,i,axis=0)),axis=1)>8.2
    if positions:ok &= np.min(cdist(candidates,positions),axis=1)>15.2
    avail=candidates[ok]
    q=avail[np.argmin(np.linalg.norm(avail-p,axis=1))]
    positions.append(q)
    if np.linalg.norm(q-p)>0:
        line(*p,*q,'#637487',.8,z=4)
        circle(*p,1.8,palette[r.block],z=5)
    color=palette[r.block]
    if r.shared_top10:circle(*q,7,color,ink,.9,5)
    circle(*q,5.9,color,'white',.55,6)
    label(*q,r.target_rank,8.1,bold=True,color='white')
    y=349+i*19.5
    label(299,y,r.target_rank,9.2,'right',True,color)
    label(305,y,names[r.feature],9.1,'left')
assert pdist(positions).min()>15.2

ds=['source_repeated_oof','target_frozen_ensemble']
dataset_names=['Development','Target']
share_rows=[]
for dataset,y,title in zip(ds,[321,346],dataset_names):
    g=C[C.dataset==dataset].set_index('block').loc[list(palette)]
    shares=g.state_2_mean_abs_shap_share
    np.testing.assert_allclose(shares,g.state_2_mean_abs_shap_sum/g.state_2_mean_abs_shap_sum.sum())
    assert np.isclose(shares.sum(),1)
    label(486,y,title,8.7,'right')
    x=490
    share_rows.append(' / '.join(f'{100*v:.1f}%' for v in shares))
    for block,v in shares.items():
        w=214*v
        rect(x,y-7,w,14,palette[block])
        line(x,y-7,x,y+7,'white',.45, z=3)
        if block!='core':label(x+w/2,y,f'{v:.1%}',7.4,bold=True,color='white')
        x+=w
line(490,307,490,360)
line(490,360,704,360)
for k in (0,50,100):
    x=490+2.14*k
    line(x,360,x,363)
    label(x,369,k,7.7)
label(597,381,'Mean |State-2 SHAP| share (%)',8.4,bold=True)
for (block,col),(x,y),title in zip(palette.items(),[(498,395),(498,407),(561,395),(561,407),(654,395)],
                                  ['Phenotype','Context','Dynamics','Disproportionality','Core']):
    rect(x,y-3,6,6,col)
    label(x+10,y,title,7.8,'left')

medians=[]
for left,metric,title,lo,hi,ticks,fmt in [
    (463,'pairwise_spearman','Spearman ρ',.66,.96,[.7,.8,.9],'.3f'),
    (599,'top10_overlap','Top-10 overlap',5.5,9.5,[6,7,8,9],'.1f')]:
    width=100
    Y=lambda v:641-(v-lo)*168/(hi-lo)
    label(left+width/2,453,title,11,bold=True)
    line(left,473,left,641)
    line(left,641,left+width,641)
    for k in ticks:
        line(left,Y(k),left+width,Y(k),grid,.7)
        label(left-5,Y(k),k,8.5,'right')
    for j,(dataset,col) in enumerate(zip(ds,['#285ccb','#00897c'])):
        x=left+(25 if j==0 else 78)
        rows=D[D.dataset==dataset]
        assert set(zip(rows.replicate_left,rows.replicate_right))==set(itertools.combinations(range(5),2)) and len(rows)==10
        vals=rows[metric].to_numpy()
        v=np.linspace(min(vals),max(vals),120)
        density=gaussian_kde(vals)(v)
        w=18*density/density.max()
        ax.fill_betweenx(Y(v),x-w,x+w,color=col,alpha=.23,lw=0,zorder=3)
        pointys=Y(vals)
        order=np.argsort(pointys,kind='stable')
        offsets=pack(pointys[order],4.8)
        for yy,off in zip(pointys[order],offsets):
            circle(x+off,yy,2.65,col,'white',.45)
        med=np.median(vals)
        assert np.isclose(med,summary['panelD_medians'][dataset][metric])
        medians.append(format(med,fmt))
        line(x-11,Y(med),x+11,Y(med),ink,1.55,z=6)
        label(x,467,format(med,fmt),9,bold=True,color=col)
        label(x,652,dataset_names[j],8.4)

legend_x=[101,183,279]
for x,col,s in zip(legend_x,[red,blue,'#778392'],['Toward State 2','Away from State 2','Mean baseline']):
    if s=='Mean baseline':line(x,680,x+14,680,col,1,'--')
    else:rect(x,677,18,6,col)
    label(x+(17 if s=='Mean baseline' else 20),680,s,8.5,'left')

features=['explicit_dili_cases','explicit_dili_fraction','sex_known_fraction_all','reporter_known_fraction_all',
          'acute_focused_dili_fraction','acute_focused_dili_cases','hepatic_term_entropy','hepatic_term_hhi',
          'hepatic_term_effective_diversity','ic025','hepatic_distinct_pt','death_fraction_all',
          'hepatic_term_case_mentions','__other_186_features__']
assert set(features)==set(E.feature)
yy={f:746+11.55*i for i,f in enumerate(features)}
for f,y in yy.items():
    label(121,y,names[f],9,'right')
error=[]
e_labels=[]
records=[]
for left,r in zip([126,320,514],S.sort_values('drug_order').itertuples()):
    width=184
    X=lambda v:left+(v-.58)*width/(2.35-.58)
    centre=left+width/2
    label(centre,704,r.drug_label,10.2,bold=True)
    label(centre,717,f'p2 = {r.raw_probability_state_2:.3f} | observed State {r.observed_state}',9.4,bold=True)
    label(centre,729,f'Final logit = {r.final_logit_state_2:.2f}',9.2,bold=True,color=red)
    line(left,737,left,905)
    line(left,905,left+width,905)
    for k in [.75,1.25,1.75,2.25]:
        x=X(k)
        line(x,737,x,905,grid,.7)
        label(x,915,f'{k:.2f}',8.5)
    base,final=r.expected_logit_state_2,r.final_logit_state_2
    line(X(base),737,X(base),905,'#798799',1,'--')
    line(X(final),737,X(final),905,red,1.15)
    g=E[E.drug_label==r.drug_label].set_index('feature')
    assert len(g)==11 and g.is_other.sum()==1 and g.index.is_unique
    assert (g.raw_probability_state_2==r.raw_probability_state_2).all()
    assert (g.analysis_active_moiety_id==r.analysis_active_moiety_id).all()
    assert np.isclose(g.shap_state_2_logit.sum(),r.shap_sum_state_2,rtol=0,atol=1e-12)
    expected=next(t for t in summary['panelE_drugs'] if t['drug_label']==r.drug_label)
    assert expected['observed_state']==r.observed_state and expected['raw_probability_state_2']==r.raw_probability_state_2
    records.append(f'{r.drug_label} | {r.raw_probability_state_2:.3f} | {final:.2f} | {g[g.is_other].shap_state_2_logit.iloc[0]:+.2f}')
    current=base
    prev_y=None
    for f in reversed(features):
        if f not in g.index:continue
        v=g.loc[f,'shap_state_2_logit']
        x1,x2=X(current),X(current+v)
        sign=np.sign(v)
        tip=min(2.6,abs(x2-x1)*.4)*sign
        y=yy[f]
        if prev_y is not None:line(x1,prev_y-3,x1,y+3,'#9caabb',.65,':')
        h=3.15
        points=[(x1,y-h),(x2-tip,y-h),(x2,y),(x2-tip,y+h),(x1,y+h)]
        ax.add_patch(Polygon(points,facecolor='#e99aa7' if g.loc[f,'is_other'] else red if v>0 else blue,
                             edgecolor='white',linewidth=.28,zorder=4))
        s=f'{v:+.2f}'
        # Choose the nearest clear interval, including the vertical reference lines.
        low,high=sorted([x1,x2])
        intervals=sorted([left,low,high,X(base),X(final),left+width])
        options=[]
        for a,b in zip(intervals,intervals[1:]):
            if b-a<25 or a<high-1e-6 and b>low+1e-6:continue
            x=b-2.8 if b<=low+1e-6 else a+2.8
            align='right' if b<=low+1e-6 else 'left'
            dist=min(abs(x-low),abs(x-high))
            if (align=='right')!=(v>0 and not g.loc[f,'is_other']):dist+=1
            options.append((dist,x,align))
        _,x,align=min(options)
        t=label(x,y,s,8.6,align,True)
        t.set_bbox(dict(facecolor='white',edgecolor='none',pad=.3))
        e_labels.append((t,left,left+width,low,high,X(base),X(final)))
        current+=v
        prev_y=y
    error.append(abs(current-final))
assert max(error)<1e-12
label(411,929,'Seed-mean State-2 raw-logit scale',9.8,bold=True)

fig.canvas.draw()
renderer=fig.canvas.get_renderer()
for t,left,right,lo,hi,base,final in e_labels:
    bb=t.get_window_extent(renderer).transformed(ax.transData.inverted())
    assert left<bb.xmin<bb.xmax<right
    assert (bb.xmax<lo or bb.xmin>hi) and all(not bb.xmin<=x<=bb.xmax for x in (base,final))
pdf=OUT/'Figure7.pdf'
fig.savefig(pdf,format='pdf',facecolor='white',metadata={'Title':'Figure 7'})
fig.savefig(OUT/'Figure7.png', dpi=600)
