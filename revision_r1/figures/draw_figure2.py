"""Render Figure 2 from the archived source data."""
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
import os, sys, json, hashlib, csv, re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, FancyArrowPatch, Arc
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
import numpy as np
from PIL import Image

GRAY, AMBER, RED, GREEN, BLUE, INK = '#5f6b73','#d48806','#c9364b','#0f8a7a','#2456c9','#172334'
STATES, MODELS = [GRAY, AMBER, RED], [GRAY, GREEN, BLUE]
SOURCE = DATA
def read(name):
    with (SOURCE/f'panel_{name}.csv').open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
B, BS, C, D, E = [read(n) for n in ('2B','2B_summary','2C','2D','2E')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
    'ps.fonttype':42,'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':INK,
    'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.8,'axes.axisbelow':True,'savefig.facecolor':'white','figure.facecolor':'white'})
fig = plt.figure(figsize=(13.2,10.6))
audit = []
def check(label, actual, expected):
    assert np.array_equal(np.asarray(actual), np.asarray(expected)), label
    audit.append((label, str(expected), 'PASS'))
def heading(x,y,letter,title):
    fig.text(x,y,letter,fontsize=17,weight='bold',va='top')
    fig.text(x+.030,y-.003,title,fontsize=10.5,weight='bold',va='top')
def tint(c,t=.85):
    return tuple((1-t)*v+t for v in to_rgb(c))
def box(ax,x,y,w,h,fc,ec='none',r=.09,lw=.8):
    p=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',fc=fc,ec=ec,lw=lw)
    ax.add_patch(p);return p
def arrow(ax,x,y,xx,yy,c=GRAY,scale=10):
    ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>',mutation_scale=scale,lw=1.1,color=c))
def text(ax,x,y,s,size=8.5,**kw):
    return ax.text(x,y,s,fontsize=size,ha='center',va='center',**kw)
heading(.025,.982,'A','From report features to three-state outputs')
a=fig.add_axes([.045,.603,.93,.351]);a.set(xlim=(0,12.3),ylim=(0,3.71));a.axis('off')
for x,s in [(2.85,'INPUT FEATURES'),(5.75,'LEARNER'),(8.85,'STATE COMPOSITION'),(11.42,'OUTPUTS')]:
    text(a,x,3.60,s,7.4,color=GRAY,weight='bold')
box(a,10.55,.88,1.73,2.56,'#f4f8f5','#d5e1d9',r=.12)
def tree(x,y,c,scale=1):
    nodes=[(0,.36),(-.19,.19),(.19,.19),(-.28,0),(-.10,0),(.10,0),(.28,0)]
    for u,v in [(0,1),(0,2),(1,3),(1,4),(2,5),(2,6)]:
        a.plot([x+nodes[u][0]*scale,x+nodes[v][0]*scale],[y+nodes[u][1]*scale,y+nodes[v][1]*scale],color=c,lw=1.15)
    for k,(dx,dy) in enumerate(nodes):
        a.add_patch(Circle((x+dx*scale,y+dy*scale),.034*scale,fc=c if k<3 else tint(c,.5),ec=c,lw=.7))
def bars(x,y,w=.48,h=.33):
    for k,(c,v) in enumerate(zip(STATES,[.44,.83,.62])):
        box(a,x+k*w/3,y,w/4,h*v,tint(c,.23),r=.012)
    a.plot([x-.025,x+w],[y,y],color='#b3bec6',lw=.65)
for i,(y,c,fill) in enumerate(zip([2.64,1.76,.88],MODELS,['#f6f8fa','#f0f9f7','#f1f5fd'])):
    box(a,0,y,10.34,.80,fill,tint(c,.68),r=.10)
    box(a,.12,y+.20,1.40,.40,tint(c,.87),tint(c,.65),r=.19)
    text(a,.35,y+.40,f'M{i+1}',10,weight='bold',color=c)
    text(a,.97,y+.40,['Minimal\nlogistic','Two-stage\nCatBoost','Direct\nCatBoost'][i],8,color=c,weight='bold')
    if i==0:
        for k,vals in enumerate([[.2,.38,.28],[.15,.31,.47]]):
            x=2.15+k*.65
            a.plot([x-.04,x+.44],[y+.31,y+.31],color=tint(c,.4),lw=.6)
            for j,v in enumerate(vals):
                box(a,x+j*.14,y+.31,.10,v*.65,tint(c,.3+j*.15),r=.015)
        text(a,2.87,y+.15,'Corrected hepatic fraction + hepatic cases',7.8)
    else:
        for r in range(4):
            for k in range(5):
                a.add_patch(Rectangle((2.54+k*.115,y+.31+r*.095),.095,.075,fc=tint(c,.20+((r*3+k*2)%7)*.10),ec='none'))
        text(a,2.85,y+.15,'196 report features',8.5)
    arrow(a,4.04,y+.42,4.43,y+.42)
    if i==0:
        x0,y0=5.18,y+.31
        a.plot([x0,x0,x0+1.1],[y0+.40,y0,y0],color=GRAY,lw=.7)
        xx=np.linspace(0,1.05,90); yy=.36/(1+np.exp(-10*(xx-.53)))
        a.plot(x0+xx,y0+yy,color=c,lw=1.8)
        for xx,yy in [(.10,.025),(.25,.06),(.38,.035),(.68,.33),(.83,.31),(.99,.38)]:
            a.add_patch(Circle((x0+xx,y0+yy),.022,fc=tint(c,.5),ec=c,lw=.5))
        text(a,5.75,y+.13,r'Logistic $a$ · Logistic $e\mid A=1$',8.3)
    elif i==1:
        tree(5.15,y+.32,c,.85);tree(6.12,y+.32,c,.85)
        arrow(a,5.47,y+.48,5.78,y+.48,c,8)
        text(a,5.15,y+.71,r'$a$',7.5,color=c)
        text(a,6.12,y+.71,r'$e\mid A=1$',7.5,color=c)
        text(a,5.75,y+.13,r'CatBoost $a$ · CatBoost $e\mid A=1$',8.3)
    else:
        tree(5.12,y+.34,c,.76);tree(5.67,y+.34,c,.76)
        arrow(a,5.98,y+.48,6.18,y+.48,c,8);bars(6.25,y+.33,.46,.36)
        text(a,5.75,y+.13,'Multiclass CatBoost',8.5)
    arrow(a,7.08,y+.42,7.46,y+.42)
    bars(8.55,y+.32,.60,.39)
    text(a,8.87,y+.14,r'$p_0=1-a,\;p_1=a(1-e),\;p_2=ae$' if i<2 else r'Direct $p_0,\;p_1,\;p_2$',9)
    arrow(a,10.05,y+.43,10.70,y+.43)
    for k,col in enumerate(STATES):
        x=10.94+k*.48
        a.add_patch(Circle((x,y+.43),.183,fc=tint(col,.85),ec=tint(col,.25),lw=1.2))
        text(a,x,y+.43,rf'$p_{k}$',12,color=col,weight='bold')
    if i<2:a.plot([10.75,12.1],[y-.04,y-.04],color='#dce5df',lw=.7)

# Independent validation band. All pictograms are vector paths/patches.
box(a,0,.02,12.28,.67,'#fcf7ec','#c8a560',r=.10)
for i,label in enumerate(['812 development drugs','Repeated 5×5 OOF','Freeze selected model','264 held-out drugs']):
    x=.12+i*3.08
    box(a,x,.11,2.67,.49,'#fffdf8','#eadfc7',r=.07,lw=.6)
    cx,cy=x+.34,.355
    if i==0:
        for dx,dy in [(-.13,.07),(.05,.12),(.19,-.04),(-.06,-.10)]:
            a.add_patch(Circle((cx+dx,cy+dy),.065,fc=tint(GRAY,.7),ec=GRAY,lw=.7))
    elif i==1:
        for angle in [20,200]:
            a.add_patch(Arc((cx,cy),.34,.34,theta1=angle,theta2=angle+140,color=GREEN,lw=1.5))
            t=np.deg2rad(angle+140);p=(cx+.17*np.cos(t),cy+.17*np.sin(t))
            arrow(a,p[0]+.035*np.sin(t),p[1]-.035*np.cos(t),*p,GREEN,7)
    elif i==2:
        for ang in np.arange(0,360,60):
            t=np.deg2rad(ang);v=np.array([np.cos(t),np.sin(t)]);n=np.array([-v[1],v[0]])
            a.plot([cx,cx+.19*v[0]],[cy,cy+.19*v[1]],color=BLUE,lw=1)
            for sign in [-1,1]:
                u=np.array([cx,cy])+.095*v;w=u+.055*v+sign*.042*n
                a.plot([u[0],w[0]],[u[1],w[1]],color=BLUE,lw=.8)
    else:
        for k,col in enumerate(STATES):
            xx=cx-.20+k*.15
            box(a,xx,cy-.13,.11,.26,tint(col,.75),col,r=.055,lw=.8)
            a.plot([xx,xx+.11],[cy,cy],color=col,lw=.6)
    text(a,x+1.62,.355,label,8.1,weight='bold')
    if i<3:arrow(a,x+2.72,.355,x+3.02,.355,'#b08c43',10)

def style(ax,axis):
    ax.grid(axis=axis,color='#e0e6eb',lw=.7)
    ax.tick_params(labelsize=8.5,length=3,pad=5)
heading(.025,.576,'B','Core inputs show complementary state gradients')
heading(.515,.576,'C','Discrimination improves across the model ladder')
for j,(col,label) in enumerate([('log1p_hepatic_cases','log(1 + hepatic cases)'),('corrected_log_fraction','Corrected log fraction')]):
    ax=fig.add_axes([.070+j*.232,.342,.180,.182])
    groups=[np.array([float(r[col]) for r in B if int(r['state'])==s]) for s in range(3)]
    bodies=ax.violinplot(groups,positions=range(3),showextrema=False,widths=.78)['bodies']
    for s,(body,g) in enumerate(zip(bodies,groups)):
        body.set_facecolor(STATES[s]);body.set_edgecolor(STATES[s]);body.set_linewidth(.6);body.set_alpha(.30)
        r=next(r for r in BS if r['variable']==col and int(r['state'])==s)
        q,m,h=[float(r[k]) for k in ['q1','median','q3']]
        assert np.allclose(np.percentile(g,[25,50,75]),[q,m,h],rtol=0,atol=1e-14)
        check(f'B {col} State {s} n',len(g),int(r['n']))
        line,=ax.plot([s,s],[q,h],lw=5,color=STATES[s],solid_capstyle='round')
        dot=ax.scatter(s,m,c='white',edgecolors=STATES[s],linewidths=1.6,s=37,zorder=3)
        check(f'B {col} State {s} IQR artist',line.get_ydata(),[q,h])
        check(f'B {col} State {s} median artist',dot.get_offsets()[0,1],m)
    ax.set_xticks(range(3),[f'State {s}\n(n={len(g)})' for s,g in enumerate(groups)])
    ax.set_ylabel(label,labelpad=7);ax.set_xlim(-.6,2.6);style(ax,'y')
check('B total rows',len(B),812)
ax=fig.add_axes([.565,.342,.405,.182]);metrics=list(dict.fromkeys(r['metric'] for r in C))
for j,metric in enumerate(metrics):
    rows=[r for r in C if r['metric']==metric];v=[float(r['value']) for r in rows]
    for k in [1,2]:
        x=j+[-.14,0,.14][k]
        ax.plot([x,x],[v[0],v[k]],color='#c7d1d9',lw=1.3,ls=(0,(2,2)),zorder=1)
    for k,(r,c,m) in enumerate(zip(rows,MODELS,'osD')):
        dot,=ax.plot(j+[-.14,0,.14][k],v[k],m,mfc='white',mec=c,mew=1.8,ms=7,zorder=3)
        check(f'C {metric} {r["model"]}',dot.get_ydata()[0],float(r['value']))
ax.set(ylim=(.68,.95),xlim=(-.40,3.40),ylabel='Repeated OOF performance',yticks=[.7,.8,.9])
ax.set_xticks(range(4),[s.replace(' ','\n') for s in metrics]);style(ax,'y')
handles=[Line2D([],[],ls='',marker=m,ms=6,mec=c,mfc='white',mew=1.6,label=l) for c,m,l in zip(MODELS,'osD',['M1 Minimal','M2 Two-stage','M3 Direct'])]
ax.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,1.05),ncol=3,frameon=False,fontsize=8.5,handlelength=1,columnspacing=1.7)
heading(.025,.270,'D','RPS decreases as restrictions are relaxed')
heading(.515,.270,'E','Paired RPS reductions at both steps')
ax=fig.add_axes([.077,.066,.393,.155]);v=[float(r['rps']) for r in D]
step,=ax.step(range(3),v,where='mid',color='#8999a7',lw=1.8)
check('D step coordinates',step.get_ydata(),v)
for k,h in enumerate(v):
    dot,=ax.plot(k,h,'o',color=MODELS[k],mec='white',mew=1.2,ms=9,zorder=3)
    ax.text(k,h+.0018,f'{h:.3f}',color=MODELS[k],weight='bold',ha='center',fontsize=10)
    check(f'D {D[k]["model"]}',dot.get_ydata()[0],h)
ax.set(ylim=(.150,.188),xlim=(-.20,2.20),ylabel='Ranked probability score',yticks=[.15,.16,.17,.18])
ax.set_xticks(range(3),['M1\nMinimal two-stage','M2\nTwo-stage CatBoost','M3\nDirect three-state'])
ax.text(.98,.96,'lower is better',transform=ax.transAxes,ha='right',va='top',fontsize=8.5,color=GRAY);style(ax,'y')
ax=fig.add_axes([.604,.120,.366,.101]);ax.axvline(0,color='#8999a7',ls=(0,(3,3)),lw=1)
for i,r in enumerate(E):
    lo,mid,hi=[float(r[k]) for k in ['ci_low','delta_rps','ci_high']];c=[GREEN,BLUE,INK][i]
    ci,=ax.plot([lo,hi],[2-i,2-i],color=c,lw=2.7,solid_capstyle='round')
    dot,=ax.plot(mid,2-i,'o',color=c,mec='white',mew=1.2,ms=8,zorder=3)
    check(f'E {r["comparison"]} CI',ci.get_xdata(),[lo,hi]);check(f'E {r["comparison"]} estimate',dot.get_xdata()[0],mid)
ax.set(ylim=(-.5,2.5),xlim=(-.001,.036),xticks=[0,.01,.02,.03])
ax.set_xticklabels(['0.000','0.010','0.020','0.030'])
ax.set_yticks([2,1,0],['Step 1  M1 − M2','Step 2  M2 − M3','Total  M1 − M3'])
style(ax,'x');ax.tick_params(axis='y',length=0,labelsize=8)
ax.spines['left'].set_visible(False)
ax.set_xlabel('ΔRPS (positive = lower RPS)',fontsize=8.5,labelpad=5)
fig.text(.604,.055,'Share of total ΔRPS',fontsize=8.5,color=GRAY,va='bottom')
share=fig.add_axes([.604,.026,.366,.023]);share.axis('off');share.set(xlim=(0,100),ylim=(-.5,.5))
left=0
for i,c in enumerate([GREEN,BLUE]):
    value=float(E[i]['share_pct']);bar=share.barh(0,value,left=left,height=.93,color=c)
    bar[0].set_width(value)  # Avoid barh's left+width-left floating-point cancellation.
    check(f'E step {i+1} share width',bar[0].get_width(),value)
    share.text(left+value/2,0,('Step 1: ' if i==0 else '')+f'{value:.1f}%',color='white',weight='bold',ha='center',va='center',fontsize=8.5)
    left+=value

fig.savefig(OUT/'Figure2.pdf',facecolor='white',metadata={'Title':'Figure 2 | Model architecture and performance','Creator':'Matplotlib; isolated Figure 2 refinement'})
fig.savefig(OUT/'Figure2.png',dpi=600,facecolor='white')
