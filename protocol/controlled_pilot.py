from pathlib import Path
import sys,zipfile,json,hashlib,tempfile
import pandas as pd,numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import confusion_matrix, f1_score, recall_score, accuracy_score
from scipy.stats import binomtest
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('.'); out=Path(__file__).parent
names=['ElevenLabs_Pilot_Evaluation.zip','Fish_V4_Pilot_Evaluation.zip','Saudi_SER_5Fold_Results.zip','Fish_V4_Pilot_SER_Results.zip']
z,f,m,old=[zipfile.ZipFile(root/n) for n in names]; F=json.loads(z.read('feature_config.json'))['features']; c=json.loads(m.read('config.json')); L=c['class_labels']; assert F==c['feature_names']==json.loads(f.read('config.json'))['features'] and len(F)==88
el=pd.read_csv(z.open('pilot_egemaps.csv')); meta=pd.read_csv(z.open('generation_metadata.csv')); plan=pd.read_csv(z.open('pilot_plan.csv')); fish=pd.read_csv(f.open('pilot_egemaps.csv')).query('level=="m24"').copy(); assert len(el)==len(meta)==len(plan)==len(fish)==40 and el.pilot_id.is_unique and el.output_sha256.is_unique and fish.output_sha256.is_unique
assert (meta.status=='SUCCESS').all() and (meta.http_status==200).all() and el.decoded_samples_at_or_above_full_scale.sum()==0
assert hashlib.sha256(z.read('pilot_plan.csv')).hexdigest()==json.loads(z.read('generation_config.json'))['plan_sha256']
pd.testing.assert_frame_equal(el[plan.columns].sort_values('pilot_id').reset_index(drop=True),plan.sort_values('pilot_id').reset_index(drop=True),check_dtype=False)
pd.testing.assert_frame_equal(el[meta.columns].sort_values('pilot_id').reset_index(drop=True),meta.sort_values('pilot_id').reset_index(drop=True),check_dtype=False)
a=el.merge(fish,left_on='fish_key',right_on='generation_key',suffixes=('_el','_fish'),validate='one_to_one'); assert len(a)==40
for l,r in [('fish_sha256','output_sha256_fish'),('seed_el','seed_fish'),('text_id_el','text_id_fish'),('emotion_el','emotion_fish'),('voice_role','gender')]: assert (a[l]==a[r]).all(),(l,r)
assert np.isfinite(el[F]).all().all() and np.isfinite(fish[F]).all().all()
print('AUDIT PASS',len(a),'cost headers',meta.character_cost_header.value_counts().to_dict(),'sum',meta.character_cost_header.sum(),'estimated',meta.estimated_credits.sum());print('EL metadata',meta[['sample_rate','channels','duration_sec','rms_dbfs','peak_dbfs','generation_seconds']].describe().to_string())
keys=['text_id','emotion','gender','seed','rms_dbfs','peak_dbfs','duration_sec']; data=pd.concat([el.rename(columns={'voice_role':'gender','pilot_id':'key'}).assign(engine='ElevenLabs')[['engine','key']+keys+F],fish.rename(columns={'generation_key':'key'}).assign(engine='Fish_V4')[['engine','key']+keys+F]],ignore_index=True)
probs=[]; preds=[]
with tempfile.TemporaryDirectory() as tmp:
 for i in range(1,6):
  p=Path(tmp)/f'{i}.cbm';p.write_bytes(m.read(f'models/fold{i}_Natural.cbm'));model=CatBoostClassifier();model.load_model(str(p));assert list(model.feature_names_)==F and list(model.classes_)==L
  prob=model.predict_proba(data[F],thread_count=2);probs.append(prob);q=data[['engine','key']+keys].copy();q['model']=i;q['predicted_emotion']=np.array(L)[prob.argmax(1)];q[[f'score_{l}' for l in L]]=prob;preds.append(q)
fold=pd.concat(preds);fold.to_csv(out/'individual_model_predictions.csv',index=False);p=np.mean(probs,axis=0);q=data[['engine','key']+keys].copy();q['predicted_emotion']=np.array(L)[p.argmax(1)];q[[f'score_{l}' for l in L]]=p;q['correct']=(q.emotion==q.predicted_emotion).astype(int);q['target_score']=p[np.arange(len(p)),[L.index(x) for x in q.emotion]];q['model_agreement']=np.mean(np.stack([x.argmax(1) for x in probs])==p.argmax(1),axis=0)
prev=pd.read_csv(old.open('ensemble_predictions.csv')).query('level=="m24"'); chk=q.query('engine=="Fish_V4"').merge(prev,left_on='key',right_on='generation_key');assert len(chk)==40 and (chk.predicted_emotion_x==chk.predicted_emotion_y).all(); assert np.allclose(chk[[f'score_{l}_x' for l in L]],chk[[f'score_{l}_y' for l in L]],atol=1e-12);q.to_csv(out/'ensemble_predictions.csv',index=False)
def met(g):
 return dict(n=len(g),accuracy=accuracy_score(g.emotion,g.predicted_emotion),macro_f1=f1_score(g.emotion,g.predicted_emotion,labels=L,average='macro',zero_division=0),uar=recall_score(g.emotion,g.predicted_emotion,labels=L,average='macro',zero_division=0),mean_rms=g.rms_dbfs.mean(),mean_duration=g.duration_sec.mean(),**{f'pred_{l}':int((g.predicted_emotion==l).sum()) for l in L},**({'mean_target_score':g.target_score.mean(),'mean_model_agreement':g.model_agreement.mean()} if 'target_score' in g else {}))
rows=[];cms=[]
for e,g in q.groupby('engine'):
 for scope,h in [('all',g),*g.groupby('gender')]:
  rows.append(dict(engine=e,scope=scope,**met(h)));cm=confusion_matrix(h.emotion,h.predicted_emotion,labels=L);print(e,scope,cm.tolist());
  for i,l in enumerate(L):
   for j,k in enumerate(L):cms.append(dict(engine=e,scope=scope,emotion=l,predicted=k,count=cm[i,j]))
s=pd.DataFrame(rows);print(s.to_string(index=False));s.to_csv(out/'metrics.csv',index=False);pd.DataFrame(cms).to_csv(out/'confusion_matrices.csv',index=False)
paired=q.query('engine=="ElevenLabs"').merge(q.query('engine=="Fish_V4"'),on=['text_id','gender','emotion','seed'],suffixes=('_el','_fish'),validate='one_to_one'); paired.to_csv(out/'paired_predictions.csv',index=False);print('paired correctness',pd.crosstab(paired.correct_fish,paired.correct_el));print('by text',paired.groupby('text_id')[['correct_fish','correct_el']].sum());
loo=pd.DataFrame([dict(engine=e,excluded_text=t,**met(g[g.text_id!=t])) for e,g in q.groupby('engine') for t in sorted(g.text_id.unique())]);loo.to_csv(out/'leave_one_text_out.csv',index=False);print('loo',loo[['engine','excluded_text','macro_f1']].to_string(index=False));
print('RMS by emotion',q.groupby(['engine','gender','emotion']).rms_dbfs.mean().to_string()); print('duration',q.groupby('engine').duration_sec.describe());
# Compare by same five texts; exact cluster permutation (swap all outcomes per text), descriptive only.
from itertools import product
base=paired.emotion.to_numpy(); a=paired.predicted_emotion_el.to_numpy();b=paired.predicted_emotion_fish.to_numpy();texts=paired.text_id.to_numpy(); ts=sorted(set(texts));
stat=lambda x,y:f1_score(base,x,labels=L,average='macro',zero_division=0)-f1_score(base,y,labels=L,average='macro',zero_division=0)
obs=stat(a,b);dist=[]
for bits in product([False,True],repeat=len(ts)):
 mask=np.isin(texts,[t for t,k in zip(ts,bits) if k]);dist.append(stat(np.where(mask,b,a),np.where(mask,a,b)))
print('cluster permutation F1 diff',obs,'p',np.mean(np.abs(dist)>=abs(obs)-1e-12));print('model ranges',fold.groupby(['engine','model']).apply(lambda x:met(x)['macro_f1']).to_string());
pd.DataFrame([dict(engine=e,model=i,**met(g)) for (e,i),g in fold.groupby(['engine','model'])]).to_csv(out/'individual_model_metrics.csv',index=False)
pd.DataFrame([dict(macro_f1_diff=obs,exact_text_swap_p=np.mean(np.abs(dist)>=abs(obs)-1e-12),n_texts=len(ts),permutations=len(dist))]).to_csv(out/'exploratory_text_swap.csv',index=False)
(out/'provenance.json').write_text(json.dumps({n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names},indent=2))
