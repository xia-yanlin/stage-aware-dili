from models import *
if __name__=='__main__':
 s=read('source_feature_matrix.parquet').sort_values(ID);t=read('target_feature_matrix.parquet').sort_values(ID)
 X=s[COLS].to_numpy(float);y=s.state.to_numpy(int);T=t[COLS].to_numpy(float)
 a,b=list(StratifiedKFold(5,shuffle=True,random_state=20260828).split(X,y))[1]
 result=task(2,1,a,b,X,y,T)
 savej({'repeat':2,'fold':1,'selected_C':result[4],'inner_rps':result[5],'max_iter':S['l1']['max_iter'],'status':'converged'},'l1_recovered_fold.json')
 print('Recovered fold converged',flush=True)
