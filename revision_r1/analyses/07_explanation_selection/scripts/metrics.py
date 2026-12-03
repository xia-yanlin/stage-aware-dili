from common import *
from scipy.stats import rankdata,norm
def auc(y,p):
 n=y.sum();return float((rankdata(p)[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n)))
def ece(y,p):
 b=np.minimum((p*10).astype(int),9);n=np.bincount(b,minlength=10);sy=np.bincount(b,weights=y,minlength=10);sp=np.bincount(b,weights=p,minlength=10)
 return float(np.abs(sy-sp).sum()/len(y))
def perf(y,p):
 a=p[:,1:].sum(axis=1);mask=y>=1;c=p[mask,2]/np.clip(a[mask],1e-15,None)
 return {'RPS':float(losses(y,p).mean()),'any_AUROC':auc((y>=1).astype(int),a),'conditional_AUROC':auc((y[mask]==2).astype(int),c),'any_ECE':ece(y>=1,a),'conditional_ECE':ece(y[mask]==2,c)}
def rev(y,p,ids):
 d=review(y,p[:,2],ids)
 for k in [10,20,40]: d[f'precision_{k}']=d[f'hits_{k}']/k;d[f'recall_{k}']=d[f'hits_{k}']/sum(y==2)
 return d
def delong(y,a,b):
 vs=[]
 for p in [a,b]:
  pos=p[y==1];neg=p[y==0];v=(pos[:,None]>neg).astype(float)+.5*(pos[:,None]==neg)
  vs.append((v.mean(axis=1),v.mean(axis=0),v.mean()))
 cov=np.cov(np.array([v[0] for v in vs]),ddof=1)/sum(y==1)+np.cov(np.array([v[1] for v in vs]),ddof=1)/sum(y==0)
 variance=cov[0,0]+cov[1,1]-2*cov[0,1];delta=vs[0][2]-vs[1][2]
 return float(2*norm.sf(abs(delta)/np.sqrt(variance))) if variance>0 else (1. if delta==0 else 0.)
def main():
 require_gate();rows=[];tests=[]
 for cohort in ['source','target']:
  ref=read(f'{cohort}_feature_matrix.parquet').sort_values(ID).reset_index(drop=True);y=ref.state.to_numpy(int);ids=ref[ID].to_numpy(str)
  if cohort=='source':
   f=read('source_repeated_oof_predictions.parquet');f=f[f.model=='catboost_full_d5'];r=read('source_catboost_block_ablation_oof.parquet');r=r[r.feature_set=='full_no_dynamic'];l=pd.read_parquet(O/'l1_source_oof_predictions.parquet')
   pp={'locked':probs(f.set_index(ID).loc[ids]),'reduced':probs(r.set_index(ID).loc[ids]),'l1':probs(l.set_index(ID).loc[ids])}
  else:
   f=read('target_evaluated_predictions.parquet');r=pd.read_parquet(O/'reduced_target_predictions.parquet');l=pd.read_parquet(O/'l1_target_predictions.parquet')
   pp={'locked':probs(f.set_index(ID).loc[ids],'raw_'),'reduced':probs(r.set_index(ID).loc[ids]),'l1':probs(l.set_index(ID).loc[ids])}
  for name in ['reduced','l1']:
   for task in ['any','conditional']:
    mask=np.ones(len(y),bool) if task=='any' else y>=1;yy=(y[mask]>=1).astype(int) if task=='any' else (y[mask]==2).astype(int)
    def score(p):return p[mask,1:].sum(axis=1) if task=='any' else p[mask,2]/p[mask,1:].sum(axis=1)
    tests.append({'cohort':cohort,'comparison':name+' minus locked','task':task,'p_delong':delong(yy,score(pp[name]),score(pp['locked']))})
  for family,B,fn in [('performance',2000,lambda yy,p,ii:perf(yy,p)),('review',5000,rev)]:
   point={name:fn(y,p,ids) for name,p in pp.items()};keys=list(point['locked']);samples={name:np.zeros((B,len(keys))) for name in pp}
   strata=[np.flatnonzero(y==k) for k in range(3)];rng=np.random.default_rng(S['seed'])
   for b in range(B):
    ix=np.concatenate([rng.choice(a,len(a),replace=True) for a in strata])
    for name,p in pp.items(): samples[name][b]=list(fn(y[ix],p[ix],ids[ix]).values())
   for name in pp:
    for j,key in enumerate(keys):
     q=np.quantile(samples[name][:,j],[.025,.975]);dq=np.quantile(samples[name][:,j]-samples['locked'][:,j],[.025,.975])
     pv=next((r['p_delong'] for r in tests if r['cohort']==cohort and r['comparison']==name+' minus locked' and r['task']+'_AUROC'==key),None)
     rows.append({'cohort':cohort,'model':name,'metric':key,'estimate':point[name][key],'ci_low':q[0],'ci_high':q[1],'delta_minus_locked':point[name][key]-point['locked'][key],'delta_ci_low':dq[0],'delta_ci_high':dq[1],'p_delong':pv,'bootstrap_replicates':B})
   print(cohort,family,'complete',flush=True)
   pd.DataFrame(rows).to_csv(O/'reduced_models_metrics.csv',index=False)
 pd.DataFrame(tests).to_csv(O/'delong_tests.csv',index=False)
if __name__=='__main__':main()
