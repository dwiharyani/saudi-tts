import argparse, json, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import catboost, sklearn
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix
p=argparse.ArgumentParser(); p.add_argument('source',type=Path); p.add_argument('out',type=Path); args=p.parse_args()
labels=['Angry','Happy','Neutral','Sad']; conditions=['Natural','Fixed_V1','Fixed_V3','Gender_V3']
params=dict(iterations=200,depth=4,learning_rate=0.05,loss_function='MultiClass',auto_class_weights='Balanced',random_seed=42,thread_count=2,verbose=False,allow_writing_files=False)
def load(name):
    if args.source.is_dir(): return pd.read_csv(args.source/name)
    with zipfile.ZipFile(args.source) as z:
        paths=[n for n in z.namelist() if n.endswith('/'+name) or n==name]; assert len(paths)==1
        return pd.read_csv(z.open(paths[0]))
df=load('egemaps_all_conditions.csv'); features=load('feature_scaling_and_validity.csv')['feature'].tolist()
assert len(features)==len(set(features))==88
assert len(df)==692 and not df.duplicated(['audio_id','condition']).any()
nat=df[df.condition=='Natural']; assert len(nat)==173
exclude={r.audio_id:'development_pilot' for r in nat.itertuples() if r.development_pilot==1}
for _,g in nat.groupby('audio_sha256'):
    if len(g)>1:
        ids=sorted(g.audio_id)
        if g.emotion.nunique()>1:
            for aid in ids: exclude[aid]='conflicting_duplicate_label'
        else:
            for aid in ids[1:]: exclude[aid]='same_label_duplicate'
assert set(exclude)=={'N001','N070','N101','N138','N036','N141','N132'},exclude
clean=df[~df.audio_id.isin(exclude)].copy()
assert len(clean)==664 and clean.groupby('audio_sha256').audio_id.nunique().max()==1
assert np.isfinite(clean[features]).all().all()
assert clean.groupby('audio_id').emotion.nunique().eq(1).all()
assert clean.groupby('audio_id').condition.nunique().eq(4).all()
base=clean[clean.condition=='Natural'].sort_values('audio_id').reset_index(drop=True); assert len(base)==166
args.out.mkdir(parents=True,exist_ok=False); models=args.out/'models'; models.mkdir()
pd.DataFrame(sorted(exclude.items()),columns=['audio_id','reason']).to_csv(args.out/'excluded_ids.csv',index=False)
folds=[]; predictions=[]; fold_metrics=[]
for fold,(ti,vi) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(base.audio_id,base.emotion),1):
    tr=set(base.iloc[ti].audio_id); te=set(base.iloc[vi].audio_id); assert not tr&te
    folds.extend({'audio_id':aid,'test_fold':fold} for aid in sorted(te))
    train=clean[clean.audio_id.isin(tr)]; test=clean[clean.audio_id.isin(te)]
    assert not set(train.audio_sha256)&set(test.audio_sha256)
    training_sets={'Natural':['Natural']}
    for c in conditions[1:]:
        training_sets[c]=[c]; training_sets['Natural+'+c]=['Natural',c]
    for model_name,train_conditions in training_sets.items():
        a=train[train.condition.isin(train_conditions)].sort_values(['audio_id','condition'])
        model=CatBoostClassifier(**params); model.fit(a[features],a.emotion)
        assert set(model.classes_)==set(labels)
        model.save_model(str(models/f'fold{fold}_{model_name}.cbm'))
        for c in (conditions if model_name=='Natural' else ['Natural']):
            b=test[test.condition==c].sort_values('audio_id')
            prob=model.predict_proba(b[features]); pred=np.asarray(model.classes_)[prob.argmax(axis=1)]
            assert len(b)==len(te)
            for j,r in enumerate(b.itertuples()):
                row=dict(fold=fold,train_condition=model_name,test_condition=c,audio_id=r.audio_id,gender_candidate=r.gender_candidate,target_emotion=r.emotion,predicted_emotion=pred[j],correct=int(pred[j]==r.emotion))
                for lab in labels: row['prob_'+lab]=float(prob[j,list(model.classes_).index(lab)])
                row['target_class_score']=row['prob_'+r.emotion]; predictions.append(row)
    print('Fold',fold,'complete',flush=True)
folds=pd.DataFrame(folds); assert folds.audio_id.nunique()==len(folds)==166
folds.to_csv(args.out/'fold_assignments.csv',index=False)
pr=pd.DataFrame(predictions); assert len(pr)==1660 and not pr.duplicated(['train_condition','test_condition','audio_id']).any()
pr.to_csv(args.out/'oof_predictions.csv',index=False)
def score(b):
    y=b.target_emotion; pred=b.predicted_emotion
    return dict(n=len(b),accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,labels=labels,average='macro',zero_division=0),uar=recall_score(y,pred,labels=labels,average='macro',zero_division=0),mean_target_class_score=b.target_class_score.mean())
metrics=[]; cm=[]
for (tr,te),g in pr.groupby(['train_condition','test_condition'],sort=False):
    for scope,b in [('All',g),('Female',g[g.gender_candidate=='female']),('Male',g[g.gender_candidate=='male'])]:
        key=dict(train_condition=tr,test_condition=te,scope=scope)
        metrics.append({**key,**score(b)})
        mat=confusion_matrix(b.target_emotion,b.predicted_emotion,labels=labels)
        for i,lab in enumerate(labels):
            for j,l2 in enumerate(labels): cm.append(dict(**key,actual=lab,predicted=l2,count=int(mat[i,j])))
    for f,b in g.groupby('fold'): fold_metrics.append(dict(train_condition=tr,test_condition=te,fold=f,**score(b)))
m=pd.DataFrame(metrics); m.to_csv(args.out/'metrics.csv',index=False)
pd.DataFrame(cm).to_csv(args.out/'confusion_matrices.csv',index=False)
pd.DataFrame(fold_metrics).to_csv(args.out/'fold_metrics.csv',index=False)
a=pr[(pr.train_condition=='Natural')&(pr.gender_candidate=='male')].pivot(index='audio_id',columns='test_condition',values='predicted_emotion'); assert (a.Fixed_V3==a.Gender_V3).all()
config=dict(parameters=params,folds=5,feature_names=features,class_labels=labels,catboost_version=catboost.__version__,sklearn_version=sklearn.__version__,source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest() if args.source.is_file() else None,limitations=['Target ID and exact audio checksum disjoint; no verified speaker IDs or transcripts in source ZIP.','Exploratory fixed hyperparameters; no tuning or external test set.','Synthetic labels are intended emotion, not human verified.','Augmentation adds one synthetic variant per target; no independent extra target IDs.','One reference per gender; shared reference voices can affect evaluation.','Scores are uncalibrated model probabilities.'])
(args.out/'config.json').write_text(json.dumps(config,indent=2))
print(m[m.scope=='All'].round(4).to_string(index=False)); print('AUDIT: PASS',len(pr),'predictions',flush=True)
