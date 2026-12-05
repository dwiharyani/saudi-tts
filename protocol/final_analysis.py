from pathlib import Path
import os,zipfile,json,hashlib
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np,pandas as pd
from catboost import CatBoostClassifier,Pool
from sklearn.metrics import confusion_matrix,f1_score,accuracy_score,recall_score
from scipy.stats import binomtest,spearmanr
from concurrent.futures import ProcessPoolExecutor
R=Path(__file__).resolve().parent.parent;O=Path(__file__).resolve().parent
L=['Angry','Happy','Neutral','Sad'];C=['Natural','Fixed_V1','Fixed_V3','Gender_V3','Fixed_V4','Gender_V4','Fixed_V5','Gender_V5','Fish_NoReference','Fixed_EL','Gender_EL','Fixed_ELShared','Gender_ELShared'];A=['Natural+'+c for c in C[1:]]+['Natural+SharedBoth','Natural+SharedMixed1x']
S='Saudi_Full_Shared_Reference_Analysis.zip';P='shared_full_analysis/'
def read(z,f):
 with zipfile.ZipFile(R/z) as a:return pd.read_csv(a.open(f))
with zipfile.ZipFile(R/S) as z:config=json.loads(z.read(P+'config.json'))
F=config['features'];params=config['parameters'];params['thread_count']=1
sources=[('run_49518.zip','egemaps_all_conditions.csv'),('Fish_V5_Full_Evaluation.zip','egemaps_fish.csv'),('Fish_NoReference_Evaluation.zip','egemaps_fish.csv'),('ElevenLabs_Full_Matched_Evaluation.zip','egemaps_elevenlabs.csv'),('ElevenLabs_V2_Full_Shared_Evaluation.zip','egemaps_elevenlabs.csv')];fold=read(S,P+'fold_assignments.csv');ids=set(fold.audio_id)
cols=['audio_id','emotion','gender_candidate','condition','audio_sha256']+F
D=pd.concat([read(z,f)[cols] for z,f in sources],ignore_index=True).query('audio_id in @ids').sort_values(['audio_id','condition']);assert len(D)==2145 and set(D.condition)==set(C) and len(ids)==165 and np.isfinite(D[F]).all().all() and D.groupby('audio_sha256').audio_id.nunique().max()==1 and D.groupby('audio_id').emotion.nunique().max()==1
models=O/'models';models.mkdir(exist_ok=True)
families=read('Saudi_Emotion_Evidence_Cream_Maroon_Animated.zip','data/feature_families.csv').set_index('feature').loc[F,'family'];fam=sorted(families.unique());masks={s:np.where(families.values==s)[0] for s in fam}
prior=read('Saudi_Fish_NoReference_Full_Analysis.zip','no_reference_analysis/oof_predictions.csv')
def work(task):
 k,name=task;te=set(fold[fold.test_fold==k].audio_id);tr=ids-te;train=D[D.audio_id.isin(tr)];test=D[D.audio_id.isin(te)];assert not set(train.audio_sha256)&set(test.audio_sha256)
 if name=='Natural+SharedBoth':a=train[train.condition.isin(['Natural','Gender_V5','Gender_ELShared'])]
 elif name=='Natural+SharedMixed1x':
  nat=train[train.condition=='Natural'];chosen=[];rng=np.random.default_rng(4200+k)
  for _,g in nat.groupby(['emotion','gender_candidate']):chosen.extend((aid,'Gender_V5' if i%2==0 else 'Gender_ELShared') for i,aid in enumerate(rng.permutation(g.audio_id.values)))
  a=pd.concat([nat,train.merge(pd.DataFrame(chosen,columns=['audio_id','condition']),on=['audio_id','condition'])]);assert len(a)==2*len(tr)
 else:a=train[train.condition.isin(name.split('+'))]
 a=a.sort_values(['audio_id','condition']);assert set(a.audio_id)==tr and not a.audio_sha256.duplicated().any()
 m=CatBoostClassifier(**params);path=models/f'fold{k}_{name}.cbm'
 if name=='Natural':
  with zipfile.ZipFile(R/S) as z:path.write_bytes(z.read(P+f'models/fold{k}_Natural.cbm'))
  m.load_model(str(path))
 else:m.fit(a[F],a.emotion);m.save_model(str(path))
 cl=list(m.classes_);out=[];sh=[];margin=[];group=[];err=0
 for c in (C if name in C else ['Natural']):
  b=test[test.condition==c].sort_values('audio_id');p=m.predict_proba(b[F],thread_count=1);pred=np.array(cl)[p.argmax(1)];out.append(pd.DataFrame(dict(fold=k,train_condition=name,test_condition=c,audio_id=b.audio_id.values,gender_candidate=b.gender_candidate.values,target_emotion=b.emotion.values,predicted_emotion=pred,correct=(pred==b.emotion.values).astype(int),**{'prob_'+l:p[:,cl.index(l)] for l in L})))
  if name=='Natural':
   v=m.get_feature_importance(Pool(b[F]),type='ShapValues',thread_count=1);raw=m.predict(b[F],prediction_type='RawFormulaVal',thread_count=1);err=max(err,float(np.abs(v.sum(-1)-raw).max()));assert err<1e-7
   for i,r in enumerate(b.itertuples()):
    j=cl.index(r.emotion);x=v[i,j,:-1];sh.extend(dict(fold=k,condition=c,audio_id=r.audio_id,emotion=r.emotion,feature=f,shap=float(x[t])) for t,f in enumerate(F))
    for s,ix in masks.items():group.append(dict(condition=c,audio_id=r.audio_id,emotion=r.emotion,gender_candidate=r.gender_candidate,family=s,abs_shap=float(np.abs(x[ix]).sum()),signed_shap=float(x[ix].sum())))
    if r.emotion=='Neutral':
     for rival in ['Happy','Sad','Angry']:
      h=cl.index(rival);d=v[i,h]-v[i,j];margin.append(dict(condition=c,audio_id=r.audio_id,gender_candidate=r.gender_candidate,rival=rival,base=float(d[-1]),margin=float(raw[i,h]-raw[i,j]),**{s:float(d[ix].sum()) for s,ix in masks.items()}))
 return pd.concat(out),sh,margin,group,dict(fold=k,train_condition=name,train_rows=len(a),train_ids=len(tr),test_ids=len(te),id_overlap=0,checksum_overlap=0,max_shap_additivity_error=err)
if __name__=='__main__':
 tasks=[(k,n) for k in range(1,6) for n in C+A];results=[]
 with ProcessPoolExecutor(max_workers=4) as ex:
  for i,v in enumerate(ex.map(work,tasks)):
   results.append(v)
   if (i+1)%10==0:print('models',i+1,'/',len(tasks),flush=True)
 p=pd.concat([v[0] for v in results],ignore_index=True);assert len(p)==183*165
 rep=prior.merge(p,on=['fold','train_condition','test_condition','audio_id'],suffixes=('_old','_new'));assert len(rep)==2145 and (rep.predicted_emotion_old==rep.predicted_emotion_new).all();diff=max(float(abs(rep['prob_'+l+'_old']-rep['prob_'+l+'_new']).max()) for l in L);assert diff<1e-10
 p.to_csv(O/'oof_predictions.csv',index=False);fold.to_csv(O/'fold_assignments.csv',index=False);pd.DataFrame([v[4] for v in results]).to_csv(O/'fold_audit.csv',index=False)
 met=[];cm=[]
 for (tr,te),g in p.groupby(['train_condition','test_condition']):
  for scope,b in [('All',g),('Male',g[g.gender_candidate=='male']),('Female',g[g.gender_candidate=='female'])]:
   y=b.target_emotion;pred=b.predicted_emotion;mat=confusion_matrix(y,pred,labels=L);q=dict(train_condition=tr,test_condition=te,scope=scope);met.append(dict(**q,n=len(b),accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,labels=L,average='macro',zero_division=0),uar=recall_score(y,pred,labels=L,average='macro',zero_division=0)));cm.extend(dict(**q,actual=l,predicted=r,count=int(mat[i,j])) for i,l in enumerate(L) for j,r in enumerate(L))
 pd.DataFrame(met).to_csv(O/'metrics.csv',index=False);pd.DataFrame(cm).to_csv(O/'confusion_matrices.csv',index=False)
 sh=pd.DataFrame([r for v in results for r in v[1]]);sh.to_csv(O/'shap_oof_target.csv.gz',index=False,compression='gzip');sh['abs_shap']=abs(sh.shap);sh.groupby(['condition','emotion','feature']).agg(mean_abs=('abs_shap','mean'),mean_signed=('shap','mean')).reset_index().to_csv(O/'shap_features.csv',index=False)
 gr=pd.DataFrame([r for v in results for r in v[3]]);gr.to_csv(O/'shap_family_by_id.csv',index=False);gr.groupby(['condition','emotion','family'])[['abs_shap','signed_shap']].mean().reset_index().to_csv(O/'shap_families.csv',index=False)
 mar=pd.DataFrame([r for v in results for r in v[2]]);assert np.max(abs(mar.margin-mar.base-mar[fam].sum(axis=1)))<1e-7;mar.to_csv(O/'neutral_margins_by_id.csv',index=False);mar.groupby(['condition','rival'])[['base','margin']+fam].mean().reset_index().to_csv(O/'neutral_margins.csv',index=False)
 rr=[]
 for a,b,r in [('Gender_ELShared','Gender_EL','Happy'),('Gender_ELShared','Gender_EL','Sad'),('Fish_NoReference','Gender_V5','Sad'),('Gender_V5','Natural','Sad')]:
  x=mar[(mar.condition==a)&(mar.rival==r)].set_index('audio_id');y=mar[(mar.condition==b)&(mar.rival==r)].set_index('audio_id');d=x[['base','margin']+fam]-y[['base','margin']+fam];rr.extend(dict(a=a,b=b,rival=r,component=f,delta=float(d[f].mean())) for f in d)
 pd.DataFrame(rr).to_csv(O/'neutral_margin_contrasts.csv',index=False)
 ranks=[]
 for e in L:
  m=sh[sh.emotion==e].groupby(['condition','feature']).abs_shap.mean().unstack(0)
  for c in C[1:]:ranks.append(dict(condition=c,emotion=e,spearman=float(spearmanr(m.Natural,m[c]).statistic)))
 pd.DataFrame(ranks).to_csv(O/'shap_rank_stability.csv',index=False)
 base=p[(p.train_condition=='Natural')&(p.test_condition=='Natural')].sort_values('audio_id');y=base.target_emotion.values;pb=base.predicted_emotion.values;boot=np.random.default_rng(42).integers(0,len(y),(10000,len(y)))
 def macro(y,p):
  arr=[]
  for l in L:
   tp=((y==l)&(p==l)).sum(-1);den=(y==l).sum(-1)+(p==l).sum(-1);arr.append(np.divide(2*tp,den,out=np.zeros_like(tp,dtype=float),where=den!=0))
  return np.mean(arr,axis=0)
 tests=[]
 for n in A:
  a=p[(p.train_condition==n)&(p.test_condition=='Natural')].sort_values('audio_id');pa=a.predicted_emotion.values;assert np.array_equal(a.audio_id,base.audio_id);delta=macro(y[boot],pa[boot])-macro(y[boot],pb[boot]);x=int(((pa==y)&(pb!=y)).sum());z=int(((pb==y)&(pa!=y)).sum());tests.append(dict(train_condition=n,delta_f1=float(macro(y,pa)-macro(y,pb)),ci_low=float(np.quantile(delta,.025)),ci_high=float(np.quantile(delta,.975)),a_only_correct=x,b_only_correct=z,p_mcnemar=binomtest(x,x+z,.5).pvalue if x+z else 1.))
 t=pd.DataFrame(tests);ix=np.argsort(t.p_mcnemar);adjust=np.empty(len(t));adjust[ix]=np.minimum(1,np.maximum.accumulate(t.p_mcnemar.values[ix]*(len(t)-np.arange(len(t)))));t['p_holm']=adjust;t.to_csv(O/'augmentation_tests.csv',index=False)
 (O/'audit.json').write_text(json.dumps(dict(conditions=C,augmentation=A,models=len(tasks),scenarios=183,predictions=len(p),reproduced=len(rep),max_probability_difference=diff,max_shap_additivity_error=max(v[4]['max_shap_additivity_error'] for v in results),source_sha256={z:hashlib.sha256((R/z).read_bytes()).hexdigest() for z in [x[0] for x in sources]+[S,'Saudi_Fish_NoReference_Full_Analysis.zip','Saudi_Emotion_Evidence_Cream_Maroon_Animated.zip']}),indent=2));print('COMPLETE',flush=True)
