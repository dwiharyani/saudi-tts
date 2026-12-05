import sys
import json,zipfile,hashlib,tempfile
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import wilcoxon,binomtest
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score,f1_score,recall_score,confusion_matrix
root=Path(sys.argv[1]).resolve();out=root/'full_v4_analysis';out.mkdir(exist_ok=True);(out/'models').mkdir(exist_ok=True)
z=zipfile.ZipFile(root/'run_49518.zip');old=zipfile.ZipFile(root/'Saudi_Acoustic_Fidelity_V3.zip');m=zipfile.ZipFile(root/'Saudi_SER_5Fold_Results.zip');dg=zipfile.ZipFile(root/'Saudi_SER_Diagnostic_V1.zip');read=lambda z,n:pd.read_csv(z.open(n));cfg=json.loads(z.read('config.json'));mc=json.loads(m.read('config.json'));fs=cfg['features'];labs=mc['class_labels'];cs=['Natural','Fixed_V1','Fixed_V3','Gender_V3','Fixed_V4','Gender_V4'];names=cs+['Natural+'+c for c in cs[1:]]
for k,n in [('baseline_sha256','egemaps_all_conditions.csv'),('scaling_sha256','feature_scaling_and_validity.csv')]:assert hashlib.sha256(old.read('run_49398/'+n)).hexdigest()==cfg[k]
d=read(z,'egemaps_all_conditions.csv');assert len(d)==1038 and len(fs)==88 and fs==mc['feature_names'];assert not d.duplicated(['audio_id','condition']).any();assert np.isfinite(d[fs]).all().all();assert len(read(z,'feature_extraction_errors.csv'))==0
keys=['audio_id','condition'];b=read(old,'run_49398/egemaps_all_conditions.csv').sort_values(keys).reset_index(drop=True);c=d[d.condition.isin(cs[:4])].sort_values(keys).reset_index(drop=True);assert b[keys+['audio_sha256']].equals(c[keys+['audio_sha256']]);assert np.allclose(b[fs],c[fs],rtol=1e-12,atol=1e-12)
sc=read(z,'feature_scaling_and_validity.csv').set_index('feature').loc[fs];nat=d[d.condition=='Natural'].set_index('audio_id').sort_index();pairs=read(z,'paired_acoustic_distances.csv').set_index('audio_id').loc[nat.index].reset_index()
for co in cs[1:]:
 v=d[d.condition==co].set_index('audio_id').loc[nat.index];assert np.allclose((v[fs]-nat[fs]).abs().div(sc.natural_sd,axis=1).mean(axis=1),pairs['distance_'+co]);assert np.allclose((v.rms_dbfs-nat.rms_dbfs).abs(),pairs['rms_error_'+co])
folds=read(m,'fold_assignments.csv');ex=read(m,'excluded_ids.csv');clean=d[d.audio_id.isin(folds.audio_id)].copy();assert len(clean)==996 and clean.groupby('audio_sha256').audio_id.nunique().max()==1;assert set(nat.index)-set(folds.audio_id)==set(ex.audio_id)
oldp=read(dg,'oof_predictions_all.csv');pred=[];aud=[];params=mc['parameters'];params['thread_count']=2
with tempfile.TemporaryDirectory() as tmp:
 for fold in range(1,6):
  te=set(folds[folds.test_fold==fold].audio_id);tr=set(folds.audio_id)-te;train=clean[clean.audio_id.isin(tr)];test=clean[clean.audio_id.isin(te)];assert not set(train.audio_sha256)&set(test.audio_sha256);aud.append(dict(fold=fold,train_ids=len(tr),test_ids=len(te),id_overlap=0,checksum_overlap=0))
  for name in names:
   model=CatBoostClassifier(**params);member=f'models/fold{fold}_{name}.cbm'
   if member in m.namelist():model.load_model(m.extract(member,tmp))
   elif (out/member).exists():model.load_model(str(out/member))
   else:
    a=train[train.condition.isin(name.split('+'))].sort_values(['audio_id','condition']);model.fit(a[fs],a.emotion);model.save_model(str(out/member))
   assert model.feature_names_==fs
   for co in (['Natural'] if '+' in name else cs):
    t=test[test.condition==co].sort_values('audio_id');pro=model.predict_proba(t[fs],thread_count=2);pr=np.asarray(model.classes_)[pro.argmax(axis=1)]
    for j,r in enumerate(t.itertuples()):
     row=dict(fold=fold,train_condition=name,test_condition=co,audio_id=r.audio_id,gender_candidate=r.gender_candidate,target_emotion=r.emotion,predicted_emotion=pr[j],correct=int(pr[j]==r.emotion));row.update({'prob_'+lab:float(pro[j,list(model.classes_).index(lab)]) for lab in labs});row['target_class_score']=row['prob_'+r.emotion];pred.append(row)
  print('fold',fold,'PASS',flush=True)
pr=pd.DataFrame(pred);key=['fold','train_condition','test_condition','audio_id'];rep=oldp.merge(pr,on=key,suffixes=('_old','_new'));assert len(rep)==3154 and (rep.predicted_emotion_old==rep.predicted_emotion_new).all();assert len(pr)==6806 and not pr.duplicated(key).any()
pr.to_csv(out/'oof_predictions.csv',index=False);folds.to_csv(out/'fold_assignments.csv',index=False);ex.to_csv(out/'excluded_ids.csv',index=False);pd.DataFrame(aud).to_csv(out/'fold_audit.csv',index=False)
def score(t):
 y=t.target_emotion;h=t.predicted_emotion;return dict(n=len(t),accuracy=accuracy_score(y,h),macro_f1=f1_score(y,h,labels=labs,average='macro',zero_division=0),uar=recall_score(y,h,labels=labs,average='macro',zero_division=0),mean_target_class_score=t.target_class_score.mean())
metrics=[];cm=[];fm=[]
for (tr,te),g in pr.groupby(['train_condition','test_condition']):
 for scope,t in [('All',g),('Female',g[g.gender_candidate=='female']),('Male',g[g.gender_candidate=='male'])]:
  k=dict(train_condition=tr,test_condition=te,scope=scope);metrics.append({**k,**score(t)});mat=confusion_matrix(t.target_emotion,t.predicted_emotion,labels=labs);cm.extend({**k,'actual':x,'predicted':y,'count':int(mat[i,j])} for i,x in enumerate(labs) for j,y in enumerate(labs))
 for f,t in g.groupby('fold'):fm.append(dict(train_condition=tr,test_condition=te,fold=f,**score(t)))
met=pd.DataFrame(metrics);met.to_csv(out/'metrics.csv',index=False);pd.DataFrame(cm).to_csv(out/'confusion_matrices.csv',index=False);pd.DataFrame(fm).to_csv(out/'fold_metrics.csv',index=False)
print(met[(met.scope=='All')&((met.train_condition=='Natural')|(met.test_condition=='Natural'))].to_string(index=False))
