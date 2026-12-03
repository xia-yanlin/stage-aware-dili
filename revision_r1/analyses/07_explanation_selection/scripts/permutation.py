from common import *
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
require_gate()
s=read('source_feature_matrix.parquet').reset_index(drop=True)
X=s[COLS].to_numpy(float); y=s.state.to_numpy(int)
corr=s[COLS].corr(method='spearman').abs().fillna(0).to_numpy(copy=True);np.fill_diagonal(corr,1)
dist=np.clip(1-corr,0,1);dist=(dist+dist.T)/2
cl=fcluster(linkage(squareform(dist,checks=False),method='average'),t=.2,criterion='distance')
groups=[np.flatnonzero(cl==k) for k in sorted(set(cl))]
savej({'method':S['permutation']['cluster'],'clusters':{str(i):[COLS[j] for j in g] for i,g in enumerate(groups)}},'feature_clusters.json')
single=np.zeros((len(COLS),30));grouped=np.zeros((len(groups),30)); base=0.; fitted=[]
for fold,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=20260826).split(X,y)):
 m=CatBoostClassifier(**{k:v for k,v in S['catboost'].items() if k!='final_seeds'},random_seed=20460826+fold,verbose=False)
 m.fit(X[a],y[a]); m.save_model(str(O/f'permutation_fold_{fold}.cbm'))
 p=m.predict_proba(X[b],thread_count=4);base+=losses(y[b],p).sum()/len(y)
 fitted.append((m,b))
 for j in range(len(COLS)):
  z=X[b].copy();perm=np.random.default_rng(20260826+fold*10000+j).permutation(len(b));z[:,j]=z[perm,j]
  single[j,0]+=losses(y[b],m.predict_proba(z,thread_count=4)).sum()/len(y)
frozen=pd.read_csv(D/'source_catboost_oof_permutation_importance.csv').set_index('feature')
initial=pd.DataFrame({'feature':COLS,'single_frozen':frozen.loc[COLS,'oof_permutation_delta_rps'].to_numpy(),'single_reproduced':single[:,0]-base})
initial['single_difference']=initial.single_reproduced-initial.single_frozen
initial.set_index('feature').loc[frozen.index[:15]].to_csv(O/'figure4c_reproduction.csv')
assert initial.single_difference.abs().max()<1e-6,'Single-permutation reproduction failed; stop repeated permutation'
print('Single-permutation reproduction passed before repeated and grouped runs',flush=True)
for fold,(m,b) in enumerate(fitted):
 for kind,items,out in [('single',[np.array([j]) for j in range(len(COLS))],single),('group',groups,grouped)]:
  for j,g in enumerate(items):
   batches=[]
   start=1 if kind=='single' else 0
   for rep in range(start,30):
    z=X[b].copy(); seed=(20260826 if kind=='single' else 20261126)+fold*10000+j+rep*1000000
    perm=np.random.default_rng(seed).permutation(len(b));z[:,g]=z[perm][:,g];batches.append(z)
   ps=m.predict_proba(np.concatenate(batches),thread_count=4).reshape(30-start,len(b),3)
   out[j,start:]+=np.array([losses(y[b],q).sum()/len(y) for q in ps])
  print(f'fold {fold+1}/5 {kind} complete',flush=True)
single-=base;grouped-=base
def frame(vals):
 return pd.DataFrame({'delta_rps_mean':vals.mean(axis=1),'q025':np.quantile(vals,.025,axis=1),'q975':np.quantile(vals,.975,axis=1),'base_rps':base})
df=frame(single);df.insert(0,'feature',COLS);df['single_reproduced']=single[:,0];df['single_frozen']=frozen.loc[COLS,'oof_permutation_delta_rps'].to_numpy();df['single_difference']=df.single_reproduced-df.single_frozen
df.sort_values('delta_rps_mean',ascending=False).to_csv(O/'permutation_repeated.csv',index=False)
fig=df.set_index('feature').loc[frozen.index[:15]].reset_index();fig.to_csv(O/'figure4c_reproduction.csv',index=False)
df=frame(grouped);df.insert(0,'cluster',np.arange(len(groups)));df['members']=[';'.join(COLS[j] for j in g) for g in groups];df['feature_count']=[len(g) for g in groups];df.sort_values('delta_rps_mean',ascending=False).to_csv(O/'permutation_grouped.csv',index=False)
pd.DataFrame(single,index=COLS).rename_axis('feature').to_csv(O/'permutation_replicates.csv')
pd.DataFrame(grouped).rename_axis('cluster').to_csv(O/'grouped_replicates.csv')
savej({'base_rps':base,'features':len(COLS),'clusters':len(groups),'figure4c_max_absolute_difference':float(fig.single_difference.abs().max()),'all_features_max_absolute_difference':float(np.max(np.abs(single[:,0]-frozen.loc[COLS,'oof_permutation_delta_rps'].to_numpy())))},'permutation_summary.json')
