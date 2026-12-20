"""Render Figure 5 from the archived source data."""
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
import os, json, hashlib, zipfile, re, ast
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde
from PIL import Image
WP = ANALYSES / '05_external_calibration'
data = {p.stem.removeprefix('Figure5_'):pd.read_csv(p) for p in DATA.glob('Figure5_*.csv')}
A=data['panelA_class_composition'];B=data['panelB_target_probability_simplex'];C=data['panelC_metric_profile_with_ci'];R=data['panelD_raw_reliability']
E=pd.read_csv(WP/'results/em_predictions.csv'); V=json.loads((WP/'results/em_verification.json').read_text())
reference=pd.read_csv(WP/'results/em_adjusted_review.csv')
ID='analysis_active_moiety_id'
assert B[ID].is_unique and E[ID].is_unique and set(B[ID])==set(E[ID])
E=E.set_index(ID).loc[B[ID]].reset_index(); y=B.observed_state.to_numpy(int)
assert np.array_equal(y,E.state) and len(B)==264 and sum(y>=1)==166
p=B[['p0','p1','p2']].to_numpy(); ep=E[['em_p0','em_p1','em_p2']].to_numpy()
assert np.allclose(p.sum(1),1,atol=1e-12) and np.allclose(ep.sum(1),1,atol=1e-12)
assert np.allclose(p.mean(0),V['mean_raw'],atol=1e-12)
mismatch=p.argmax(1)!=y
assert mismatch.sum()==134 and np.array_equal(mismatch,B.misclassified)
assert np.array_equal(p.argmax(1),B.predicted_state)
assert np.max(abs(B.ternary_x-(p[:,1]+p[:,2]/2)))<1e-12
assert np.max(abs(B.ternary_y-p[:,2]*np.sqrt(3)/2))<1e-12
assert np.array_equal(np.bincount(y),V['observed_prior'])
np.testing.assert_allclose(data['panelC_metric_profile'].value,C.value,atol=0,rtol=0)
assert len(C)==15 and ((C.ci_low<=C.value)&(C.value<=C.ci_high)).all()
# Execute ONLY the pure ECE definition extracted by AST; never import/run WP5.
tree=ast.parse((WP/'scripts/run_wp5.py').read_text())
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='ece')
ns={'np':np};exec(compile(ast.Module(body=[node],type_ignores=[]),'calibration_ece','exec'),ns)
ece=ns['ece']
def bins(task, labels, prob):
    ix=np.minimum((prob*10).astype(int),9); rows=[]
    for b in range(10):
        mask=ix==b; n=int(mask.sum())
        if not n:continue
        obs=float(labels[mask].mean()); z=1.959963984540054; den=1+z*z/n
        center=(obs+z*z/(2*n))/den; half=z*np.sqrt(obs*(1-obs)/n+z*z/(4*n*n))/den
        rows.append(dict(task=task,bin=b+1,bin_left=b/10,bin_right=(b+1)/10,n=n,mean_predicted_probability=float(prob[mask].mean()),observed_fraction=obs,wilson_low=max(0,center-half),wilson_high=min(1,center+half)))
    return pd.DataFrame(rows)
tasks=['Any concern','Established | any']; metrics={}; emrows=[]; rawrecomputed=[]
for method,arr in [('raw',p),('em',ep)]:
    a=arr[:,1:].sum(1);mask=y>=1
    for task,labels,prob,key in [(tasks[0],mask.astype(int),a,'any_ece'),(tasks[1],(y[mask]==2).astype(int),arr[mask,2]/a[mask],'conditional_ece')]:
        value=ece(labels,prob);ref=float(reference.loc[(reference.method==method)&(reference.metric==key),'estimate'].iloc[0])
        assert abs(value-ref)<1e-12,(method,key,value,ref)
        metrics[method+'_'+key]=float(value)
        rows=bins(task,labels,prob)
        assert abs(np.sum(rows.n*abs(rows.observed_fraction-rows.mean_predicted_probability))/len(labels)-value)<1e-12
        (emrows if method=='em' else rawrecomputed).append(rows)
    rps=float(np.mean((np.cumsum(arr,axis=1)[:,:2]-(y[:,None]<=np.arange(2)))**2))
    assert abs(rps-float(reference.loc[(reference.method==method)&(reference.metric=='rps'),'estimate'].iloc[0]))<1e-12
    metrics[method+'_rps']=rps
rawcheck=pd.concat(rawrecomputed,ignore_index=True)
for col in R.columns[1:]:
    # Original Wilson exports use z=1.96, differing slightly from exact normal quantile.
    np.testing.assert_allclose(rawcheck[col],R[col],atol=1e-5 if col.startswith('wilson') else 1e-12,rtol=0)
for task,key in zip(tasks,['any_ece','conditional_ece']):
    assert abs(metrics['raw_'+key]-float(data['panelD_raw_ece'].set_index('task').loc[task,'ece']))<1e-12
EM=pd.concat(emrows,ignore_index=True); EM.to_csv(OUT/'panelD_em_reliability.csv',index=False,float_format='%.17g')
means=ep.mean(0);print('Panel A EM means:',repr(means),flush=True);print(json.dumps(metrics,indent=2),flush=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':'#233342','axes.labelcolor':'#233342','axes.edgecolor':'#b0bfca','xtick.color':'#536575','ytick.color':'#536575','axes.titlesize':10,'axes.titleweight':'bold','pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
colors=['#5f6b73','#d48806','#c9364b']; modelcolors=['#3b6998','#b97d3b','#3d8b7d']; blue='#2456c9'
fig=plt.figure(figsize=(12,14),facecolor='white')
def panel(letter,x,y):fig.text(x,y,letter,fontsize=20,fontweight='bold',va='top')
def style(ax):
    ax.set_facecolor('#fafbfd');ax.grid(color='#dde5eb',lw=.8);ax.set_axisbelow(True)
    for s in ax.spines.values():s.set_linewidth(.9)
panel('A',.025,.975);panel('B',.535,.975);panel('C',.025,.575);panel('D',.025,.335)
ax=fig.add_axes([.185,.675,.29,.265]);style(ax)
composition=np.vstack([A[A.dataset.eq('Development')].sort_values('state').proportion,A[A.dataset.eq('Locked target')].sort_values('state').proportion,p.mean(0),means])
for i,values in enumerate(composition):
    left=0
    for val,color in zip(values,colors):
        ax.barh(i,val*100,left=left,height=.56,color=color,edgecolor='white',lw=1)
        ax.text(left+val*50,i,f'{val*100:.1f}%',ha='center',va='center',color='white',fontweight='bold',fontsize=9)
        left+=val*100
ax.set_yticks(range(4),['Development\n(n=812)','Target observed\n(n=264)','Target predicted\n(raw)','Target predicted\n(EM prior-shift)'],fontsize=9,fontweight='bold')
ax.tick_params(axis='y',length=0);ax.set_ylim(3.55,-.55);ax.set_xlim(0,100);ax.set_xticks([0,25,50,75,100],['0','25','50','75','100%'])
fig.legend([Patch(color=c) for c in colors],['State 0','State 1','State 2'],loc='center',bbox_to_anchor=(.31,.600),ncol=3,frameon=False,handlelength=1.2,columnspacing=1.1)
ax=fig.add_axes([.555,.655,.415,.31]);ax.set_aspect('equal');ax.axis('off');h=np.sqrt(3)/2
ax.plot([0,1,.5,0],[0,0,h,0],color='#1d2a3b',lw=1.6)
for t in [.25,.5,.75]:
    for xs,ys in [([t/2,1-t/2],[t*h,t*h]),([t,.5+t/2],[0,(1-t)*h]),([1-t,(1-t)/2],[0,(1-t)*h])]:ax.plot(xs,ys,color='#bdcad5',lw=.8)
x=B.ternary_x.to_numpy(); yy=B.ternary_y.to_numpy();xx,gg=np.meshgrid(np.linspace(0,1,180),np.linspace(0,h,180))
zz=gaussian_kde(np.vstack([x,yy]))(np.vstack([xx.ravel(),gg.ravel()])).reshape(xx.shape)
zz=np.ma.masked_where((xx<gg/(2*h))|(xx>1-gg/(2*h)),zz)
ax.contour(xx,gg,zz,levels=np.array([.18,.35,.55,.75])*zz.max(),colors='#738496',linewidths=.95)
for k,marker in enumerate(['o','s','^']):
    for mis in [False,True]:
        ix=(y==k)&(mismatch==mis)
        ax.scatter(x[ix],yy[ix],s=52 if k<2 else 58,marker=marker,c=colors[k],edgecolors='#16202c' if mis else 'white',linewidths=1.15 if mis else .45,alpha=.88,zorder=3)
ax.text(.5,h+.036,'State 2 · Established concern',ha='center',color=colors[2],fontweight='bold',fontsize=9.5)
ax.text(0,-.038,'State 0\nNo concern',ha='left',va='top',color=colors[0],fontweight='bold',fontsize=9.2)
ax.text(1,-.038,'State 1\nAmbiguous concern',ha='right',va='top',color=colors[1],fontweight='bold',fontsize=9.2)
handles=[Line2D([],[],ls='',marker=m,color=c,label=f'Observed State {k}',markersize=7.2) for k,(m,c) in enumerate(zip(['o','s','^'],colors))]+[Line2D([],[],ls='',marker='o',mfc='white',mec='#16202c',mew=1.2,label='Argmax mismatch (134)',markersize=7.2)]
fig.legend(handles=handles,loc='center',bbox_to_anchor=(.77,.595),ncol=2,frameon=False,fontsize=8.5,columnspacing=1.5)
fig.legend([Patch(color=c) for c in modelcolors],['Locked model','DILI count','IC025'],loc='center',bbox_to_anchor=(.73,.57),ncol=3,frameon=False,handlelength=1.2)
titles=['RPS ↓','Any AUROC ↑','Any AUPRC ↑','Established AUROC ↑','Established AUPRC ↑'];cartists=[]
for i,(key,title) in enumerate(zip(C.metric_key.unique(),titles)):
    ax=fig.add_axes([.065+i*.186,.385,.171,.155]);style(ax);ax.set_ylim(0,1.08);ax.set_xlim(-.65,2.65);ax.set_xticks([]);ax.set_yticks([0,.5,1])
    if i:ax.set_yticklabels([])
    else:ax.set_ylabel('Metric value')
    ax.set_title(title,pad=10,fontsize=9)
    for j,model in enumerate(['Locked model','DILI count','IC025']):
        row=C[(C.metric_key==key)&(C.model==model)].iloc[0]
        bar=ax.bar(j,row.value,width=.62,color=modelcolors[j]);err=ax.errorbar(j,row.value,yerr=[[row.value-row.ci_low],[row.ci_high-row.value]],fmt='none',ecolor='#253244',capsize=3.5,lw=1.35)
        label=ax.annotate(f'{row.value:.2f}',(j,row.ci_high),xytext=(0,6),textcoords='offset points',ha='center',va='bottom',fontsize=8.5)
        assert bar[0].get_height()==row.value
        np.testing.assert_allclose(err[2][0].get_segments()[0][:,1],[row.ci_low,row.ci_high],atol=1e-15)
        cartists.append((ax,label,row.ci_high))
fig.legend(handles=[Line2D([],[],color='#536575',marker='o',label='Raw locked model (with Wilson 95% CI)',lw=1.5),Line2D([],[],color=blue,marker='^',mfc='white',ls='--',label='Label-free EM prior-shift',lw=1.5),Line2D([],[],color='#8194a5',ls='--',label='Ideal')],loc='center',bbox_to_anchor=(.55,.327),ncol=3,frameon=False,fontsize=8.5,handlelength=2.8,columnspacing=2)
for i,(task,key,color) in enumerate(zip(tasks,['any_ece','conditional_ece'],['#0f8a7a','#c9364b'])):
    ax=fig.add_axes([.09+i*.49,.075,.405,.215]);style(ax)
    ax.plot([0,1],[0,1],ls=(0,(4,3)),color='#8194a5',lw=1.2,zorder=1)
    g=R[R.task==task];f=EM[EM.task==task]
    ax.errorbar(g.mean_predicted_probability,g.observed_fraction,yerr=[g.observed_fraction-g.wilson_low,g.wilson_high-g.observed_fraction],fmt='-',color=color,capsize=3.2,lw=1.9,elinewidth=1.25,zorder=2)
    ax.scatter(g.mean_predicted_probability,g.observed_fraction,s=g.n*2.7,c=color,edgecolors='white',lw=.85,zorder=4,clip_on=False)
    ax.plot(f.mean_predicted_probability,f.observed_fraction,ls='--',color=blue,lw=1.6,zorder=3)
    ax.scatter(f.mean_predicted_probability,f.observed_fraction,s=f.n*2.5,marker='^',facecolors='white',edgecolors=blue,lw=1.2,zorder=5,clip_on=False)
    ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_xticks([0,.25,.5,.75,1]);ax.set_yticks([0,.25,.5,.75,1]);ax.set_title(task+(' (n=264)' if i==0 else ' (n=166)'),pad=10)
    ax.set_xlabel('Mean predicted probability',labelpad=7)
    if i==0:ax.set_ylabel('Observed fraction',labelpad=7)
    ax.text(.045,.955,f"Raw ECE = {metrics['raw_'+key]:.3f}\nEM ECE = {metrics['em_'+key]:.3f}",transform=ax.transAxes,va='top',fontsize=10,fontweight='bold',linespacing=1.6,bbox=dict(facecolor='white',edgecolor='#e0e7ed',boxstyle='round,pad=.5'),zorder=10)
fig.canvas.draw()
for ax,label,top in cartists:
    assert label.get_window_extent(fig.canvas.get_renderer()).y0-ax.transData.transform((0,top))[1]>=7
fig.savefig(OUT/'Figure5.pdf')
fig.savefig(OUT/'Figure5.png',dpi=600)
