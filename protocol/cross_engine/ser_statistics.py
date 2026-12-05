import numpy as np,pandas as pd
from scipy.stats import binomtest
from pathlib import Path
o=Path(__file__).parent;pr=pd.read_csv(o/"oof_predictions.csv");rng=np.random.default_rng(42);labs=["Angry","Happy","Neutral","Sad"];comps=[("Fixed_V4","Fixed_EL"),("Gender_V4","Gender_EL")]
def holm(p):
 p=np.asarray(p);i=np.argsort(p);a=np.empty(len(p));a[i]=np.minimum(1,np.maximum.accumulate(p[i]*(len(p)-np.arange(len(p)))));return a
def get(tr,te):return pr[(pr.train_condition==tr)&(pr.test_condition==te)].sort_values('audio_id')
def comp(name,x,y):
 assert x.audio_id.tolist()==y.audio_id.tolist() and x.target_emotion.tolist()==y.target_emotion.tolist();n=len(x);yy=pd.Categorical(x.target_emotion,categories=labs).codes;aa=pd.Categorical(x.predicted_emotion,categories=labs).codes;bb=pd.Categorical(y.predicted_emotion,categories=labs).codes;idx=rng.integers(0,n,(10000,n))
 def f(p,idx):
  a=yy[idx];b=p[idx];t=np.stack([np.sum((a==i)&(b==i),axis=1) for i in range(4)],axis=1);den=np.stack([np.sum(a==i,axis=1)+np.sum(b==i,axis=1) for i in range(4)],axis=1);return np.divide(2*t,den,out=np.zeros_like(t,dtype=float),where=den>0).mean(axis=1)
 lo,hi=np.quantile(f(bb,idx)-f(aa,idx),[.025,.975]);a=x.correct.to_numpy();b=y.correct.to_numpy();w=int(((a==0)&(b==1)).sum());l=int(((a==1)&(b==0)).sum());ii=np.arange(n)[None,:];return dict(comparison=name,n=n,macro_f1_gain=(f(bb,ii)-f(aa,ii))[0],ci_low=lo,ci_high=hi,accuracy_gain=b.mean()-a.mean(),wins=w,losses=l,mcnemar_p=binomtest(w,w+l,.5).pvalue if w+l else 1)
s=[]
for typ in ['adherence','transfer','augmentation']:
 b=[]
 for x,y in comps:
  a1,b1=(get('Natural',x),get('Natural',y)) if typ=='adherence' else (get(x,'Natural'),get(y,'Natural')) if typ=='transfer' else (get('Natural','Natural'),get('Natural+'+y,'Natural'));b.append(comp(typ+': '+('Natural' if typ=='augmentation' else x)+' -> '+y,a1,b1))
 s.extend({**v,'holm_p':p} for v,p in zip(b,holm([v['mcnemar_p'] for v in b])))
b=[comp('augmentation: Fish vs Eleven '+x,get('Natural+'+x,'Natural'),get('Natural+'+y,'Natural')) for x,y in comps]; s.extend({**v,'holm_p':p} for v,p in zip(b,holm([v['mcnemar_p'] for v in b])))
s=pd.DataFrame(s);s.to_csv(o/'ser_paired_tests.csv',index=False);print(s.to_string(index=False));
