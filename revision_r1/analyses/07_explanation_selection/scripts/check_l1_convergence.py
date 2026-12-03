from common import *
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import warnings
s=read('source_feature_matrix.parquet').sort_values(ID);X=s[COLS].to_numpy(float);y=s.state.to_numpy(int)
a,b=list(StratifiedKFold(5,shuffle=True,random_state=20260828).split(X,y))[1]
rows=[]
with threadpool_limits(limits=1):
 for fold,(tr,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=20260826).split(X[a],y[a])):
  model=make_pipeline(StandardScaler(),LogisticRegression(C=.3,solver='saga',l1_ratio=1,max_iter=20000,tol=1e-5,random_state=20261126))
  with warnings.catch_warnings(record=True) as ws:
   warnings.simplefilter('always');model.fit(X[a[tr]],y[a[tr]])
  rows.append({'outer_repeat':2,'outer_fold':1,'inner_fold':fold,'C':.3,'n_iter':int(model[-1].n_iter_.max()),'convergence_warning':any(issubclass(w.category,ConvergenceWarning) for w in ws)})
  savej({'folds':rows},'l1_convergence_diagnostic.json');print(rows[-1],flush=True)
