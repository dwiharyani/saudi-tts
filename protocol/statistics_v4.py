import sys
import numpy as np,pandas as pd,zipfile,json
from scipy.stats import wilcoxon,binomtest
from pathlib import Path
r=Path(sys.argv[1]).resolve();o=r/'full_v4_analysis';z=zipfile.ZipFile(r/'run_49518.zip');pairs=pd.read_csv(z.open('paired_acoustic_distances.csv'));d=pd.read_csv(z.open('egemaps_all_conditions.csv'));pr=pd.read_csv(o/'oof_predictions.csv');fold=pd.read_csv(o/'fold_assignments.csv');rng=np.random.default_rng(42);labs=['Angry','Happy','Neutral','Sad']
def holm(p):
 p=np.asarray(p);i=np.argsort(p);a=np.empty(len(p));a[i]=np.minimum(1,np.maximum.accumulate(p[i]*(len(p)-np.arange(len(p)))));return a
comps=[('Fixed_V3','Fixed_V4'),('Gender_V3','Gender_V4'),('Fixed_V1','Fixed_V4'),('Fixed_V1','Gender_V4')];p0=pairs[pairs.development_pilot==0];ff=set(d[d.audio_decoder.str.startswith('ffmpeg',na=False)].audio_id);tests=[]
for scope,g in [('Nonpilot',p0),('Clean166',p0[p0.audio_id.isin(fold.audio_id)]),('NoFFmpeg',p0[~p0.audio_id.isin(ff)]),('FemaleNonpilot',p0[p0.gender_candidate=='female'])]:
 for kind in ['distance','rms_error']:
  batch=[]
  for x,y in comps+([('Fixed_V4','Gender_V4')] if scope=='FemaleNonpilot' else []):
   a=(g[kind+'_'+x]-g[kind+'_'+y]).to_numpy();n=len(a);lo,hi=np.quantile(a[rng.integers(0,n,(10000,n))].mean(axis=1),[.025,.975]);batch.append(dict(scope=scope,metric=kind,old=x,new=y,n=n,mean_gain=a.mean(),ci_low=lo,ci_high=hi,p=wilcoxon(a).pvalue,improved=(a>0).sum(),worse=(a<0).sum()))
  tests.extend({**v,'holm_p':p} for v,p in zip(batch,holm([v['p'] for v in batch])))
t=pd.DataFrame(tests);t.to_csv(o/'acoustic_paired_tests.csv',index=False);print(t[(t.scope=='Nonpilot')|((t.scope=='FemaleNonpilot')&(t.old=='Fixed_V4'))].to_string(index=False));print(t[(t.metric=='distance')&(t.old.str.endswith('V3'))].to_string(index=False))
def get(tr,te):return pr[(pr.train_condition==tr)&(pr.test_condition==te)].sort_values('audio_id')
def comp(name,x,y):
 assert x.audio_id.tolist()==y.audio_id.tolist() and x.target_emotion.tolist()==y.target_emotion.tolist();n=len(x);yy=pd.Categorical(x.target_emotion,categories=labs).codes;aa=pd.Categorical(x.predicted_emotion,categories=labs).codes;bb=pd.Categorical(y.predicted_emotion,categories=labs).codes;idx=rng.integers(0,n,(10000,n))
 def f(p,idx):
  a=yy[idx];b=p[idx];t=np.stack([np.sum((a==i)&(b==i),axis=1) for i in range(4)],axis=1);den=np.stack([np.sum(a==i,axis=1)+np.sum(b==i,axis=1) for i in range(4)],axis=1);return np.divide(2*t,den,out=np.zeros_like(t,dtype=float),where=den>0).mean(axis=1)
 lo,hi=np.quantile(f(bb,idx)-f(aa,idx),[.025,.975]);a=x.correct.to_numpy();b=y.correct.to_numpy();w=int(((a==0)&(b==1)).sum());l=int(((a==1)&(b==0)).sum());ii=np.arange(n)[None,:];return dict(comparison=name,n=n,macro_f1_gain=(f(bb,ii)-f(aa,ii))[0],ci_low=lo,ci_high=hi,accuracy_gain=b.mean()-a.mean(),wins=w,losses=l,mcnemar_p=binomtest(w,w+l,.5).pvalue if w+l else 1)
s=[]
for typ in ['adherence','transfer','augmentation']:
 b=[]
 for x,y in comps[:2]:
  a1,b1=(get('Natural',x),get('Natural',y)) if typ=='adherence' else (get(x,'Natural'),get(y,'Natural')) if typ=='transfer' else (get('Natural','Natural'),get('Natural+'+y,'Natural'));b.append(comp(typ+': '+('Natural' if typ=='augmentation' else x)+' -> '+y,a1,b1))
 s.extend({**v,'holm_p':p} for v,p in zip(b,holm([v['mcnemar_p'] for v in b])))
s=pd.DataFrame(s);s.to_csv(o/'ser_paired_tests.csv',index=False);print(s.to_string(index=False));
for co in ['Natural','Fixed_V1','Fixed_V3','Gender_V3','Fixed_V4','Gender_V4']:
 a=get('Natural',co);print(co,pd.crosstab(a.target_emotion,a.predicted_emotion).reindex(index=labs,columns=labs,fill_value=0).values.tolist(),a.predicted_emotion.value_counts().to_dict())
print('matrix',pd.read_csv(o/'metrics.csv').query("scope=='All'").pivot(index='train_condition',columns='test_condition',values='macro_f1').round(4))
