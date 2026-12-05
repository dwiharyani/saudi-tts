import pandas as pd, numpy as np, zipfile, json, shutil, pathlib, hashlib
from scipy.stats import wilcoxon, rankdata
import argparse
parser=argparse.ArgumentParser(description='Rebuild aggregate acoustic and SER evidence from the two private source archives')
parser.add_argument('acoustic_zip',type=pathlib.Path); parser.add_argument('ser_zip',type=pathlib.Path); parser.add_argument('output',type=pathlib.Path)
args=parser.parse_args(); O=args.output; D=O/'data'; D.mkdir(parents=True,exist_ok=True); (O/'assets').mkdir(exist_ok=True)
z=zipfile.ZipFile(args.acoustic_zip); zs=zipfile.ZipFile(args.ser_zip)
def ac(n): return pd.read_csv(z.open('run_49398/'+n+'.csv'))
f=ac('egemaps_all_conditions'); p=ac('paired_acoustic_distances'); s=ac('acoustic_fidelity_summary'); v=ac('feature_scaling_and_validity'); fs=ac('feature_level_acoustic_distance'); m=pd.read_csv(zs.open('metrics.csv')); cm=pd.read_csv(zs.open('confusion_matrices.csv')); fold=pd.read_csv(zs.open('fold_assignments.csv')); ex=pd.read_csv(zs.open('excluded_ids.csv')); pred=pd.read_csv(zs.open('oof_predictions.csv')); cfg=json.loads(zs.read('config.json')); labels=cfg['class_labels']; cond=['Fixed_V1','Fixed_V3','Gender_V3']; features=v.feature.tolist(); assert len(f)==692 and len(p)==173 and len(features)==88 and len(pred)==1660
for n,df in [('acoustic_summary',s),('feature_scaling',v),('feature_level_distance',fs),('ser_metrics',m),('confusion_matrices',cm),('fold_metrics',pd.read_csv(zs.open('fold_metrics.csv'))),('excluded_ids',ex),('fold_assignments',fold)]: df.to_csv(D/(n+'.csv'),index=False)
(D/'model_config.json').write_text(json.dumps(cfg,indent=2))
# stats with fixed reproducible seed per test, no claim matching earlier bootstrap endpoints exactly
rng=np.random.default_rng(42)
def test(d):
 d=np.asarray(d,float); nz=d[d!=0]; ranks=rankdata(abs(nz)); rb=(ranks[nz>0].sum()-ranks[nz<0].sum())/ranks.sum() if len(nz) else 0
 ci=np.quantile(d[rng.integers(0,len(d),(10000,len(d)))].mean(axis=1),[.025,.975]); return dict(n=len(d),mean=float(d.mean()),median=float(np.median(d)),lo=float(ci[0]),hi=float(ci[1]),p=float(wilcoxon(d).pvalue) if len(nz) else 1.,rank_biserial=float(rb),improved=int((d>1e-10).sum()),worse=int((d<-1e-10).sum()),ties=int((abs(d)<=1e-10).sum()))
def holm(rows):
 order=sorted(range(len(rows)),key=lambda i:rows[i]['p']); a=0
 for k,i in enumerate(order): a=max(a,min(1,(len(rows)-k)*rows[i]['p']));rows[i]['holm_p']=a
q=p[p.development_pilot==0]; fem=q[q.gender_candidate=='female']; stats=[dict(comparison='V1 → Fixed V3',scope='Non-pilot',**test(q.improvement_V1_to_V3)),dict(comparison='Fixed V3 → Gender V3',scope='Female non-pilot',**test(fem.improvement_Gender_Matching))];holm(stats)
emstats=[dict(comparison='V1 → Fixed V3',emotion=e,**test(q[q.emotion==e].improvement_V1_to_V3)) for e in labels];holm(emstats)
# Feature family mapping based on names and verified counts.
def fam(x):
 if x.startswith('F0'): return 'Pitch / F0'
 if x.startswith('loudness') or x.startswith('equivalentSound'):return 'Loudness / Energy'
 if x.startswith('mfcc'):return 'MFCC'
 if x.startswith(('F1','F2','F3')):return 'Formants'
 if x.startswith(('jitter','shimmer','HNR','logRel')):return 'Voice quality'
 if x.startswith('spectralFlux'):return 'Spectral dynamics'
 if x.startswith(('alphaRatio','hammarberg','slope')):return 'Spectral shape'
 return 'Voicing / Timing'
fm=pd.DataFrame({'feature':features,'family':[fam(x) for x in features]});print(fm.family.value_counts());fm.to_csv(D/'feature_families.csv',index=False)
base=f[f.condition=='Natural'].set_index('audio_id'); sd=v.set_index('feature').natural_sd; dist={a:(f[f.condition==a].set_index('audio_id')[features]-base[features]).abs()/sd for a in cond}
family=[]
for scope,sub,a,b in [('Non-pilot',q,'Fixed_V1','Fixed_V3'),('Female non-pilot',fem,'Fixed_V3','Gender_V3')]:
 rows=[]
 for name,g in fm.groupby('family'):
  x=dist[a].loc[sub.audio_id,g.feature].mean(axis=1); y=dist[b].loc[sub.audio_id,g.feature].mean(axis=1); rows.append(dict(scope=scope,family=name,features=len(g),before=float(x.mean()),after=float(y.mean()),**test(x-y)))
 holm(rows);family+=rows
# sensitivity recompute scale on retained natural, excluding development pilot in fit even for full set
bad=set(f[(f.condition=='Natural')&(f.audio_decoder!='soundfile')].audio_id); duplicates={'N036','N141','N132'}; sensitivity=[]
for name,ids in [('All targets',set(p.audio_id)),('Non-pilot',set(q.audio_id)),('Non-pilot, deduplicated',set(q.audio_id)-duplicates),('Non-pilot, SoundFile only',set(q.audio_id)-bad),('Non-pilot, deduplicated, SoundFile only',set(q.audio_id)-duplicates-bad)]:
 ids=sorted(ids); fit=sorted(set(ids)-set(p[p.development_pilot==1].audio_id)); sd2=base.loc[fit,features].std(); d1=((f[f.condition=='Fixed_V1'].set_index('audio_id').loc[ids,features]-base.loc[ids,features]).abs()/sd2).mean(axis=1);d3=((f[f.condition=='Fixed_V3'].set_index('audio_id').loc[ids,features]-base.loc[ids,features]).abs()/sd2).mean(axis=1); sensitivity.append(dict(scope=name,**test(d1-d3)))
for n,rows in [('paired_tests',stats),('emotion_tests',emstats),('family_tests',family),('sensitivity',sensitivity)]:pd.DataFrame(rows).to_csv(D/(n+'.csv'),index=False)
rms=[{'condition':a,'mean_rms':float(q['rms_'+a].mean()),'mean_absolute_rms_error':None if a=='Natural' else float(q['rms_error_'+a].mean())} for a in ['Natural']+cond];pd.DataFrame(rms).to_csv(D/'rms_summary.csv',index=False)
# derive fold integrity from full manifest and actual fold assignments
clean=f[~f.audio_id.isin(ex.audio_id)]; audits=[]
for k in range(1,6):
 te=set(fold[fold.test_fold==k].audio_id); tr=set(fold[fold.test_fold!=k].audio_id); a=clean[clean.audio_id.isin(tr)];b=clean[clean.audio_id.isin(te)]; audits.append(dict(fold=k,train_ids=len(tr),test_ids=len(te),id_overlap=len(tr&te),checksum_overlap=len(set(a.audio_sha256)&set(b.audio_sha256))))
pd.DataFrame(audits).to_csv(D/'fold_audit.csv',index=False)
# paired accuracy test and descriptive bootstrap for augmentation, fixed OOF predictions (not refitting)
from scipy.stats import binomtest
from sklearn.metrics import f1_score
baseline=pred[(pred.train_condition=='Natural')&(pred.test_condition=='Natural')].set_index('audio_id').sort_index(); aug=[]
for a in cond:
 b=pred[(pred.train_condition=='Natural+'+a)&(pred.test_condition=='Natural')].set_index('audio_id').loc[baseline.index]; yes=int(((baseline.correct==0)&(b.correct==1)).sum());no=int(((baseline.correct==1)&(b.correct==0)).sum()); aug.append(dict(condition=a,n=len(b),baseline_wrong_aug_correct=yes,baseline_correct_aug_wrong=no,mcnemar_exact_p=float(binomtest(yes,yes+no,.5).pvalue) if yes+no else 1,accuracy_delta=float(b.correct.mean()-baseline.correct.mean()),macro_f1_delta=float(f1_score(b.target_emotion,b.predicted_emotion,labels=labels,average='macro')-f1_score(baseline.target_emotion,baseline.predicted_emotion,labels=labels,average='macro'))))
pd.DataFrame(aug).to_csv(D/'augmentation_accuracy_audit.csv',index=False)
# publish only aggregate evidence, no paths, hashes of utterances, audio or transcripts. IDs in fold/exclusions non-identifying corpus IDs.
source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.acoustic_zip,args.ser_zip]}
(D/'source_provenance.json').write_text(json.dumps({'snapshot':'2026-12-03','source_sha256':source_hashes,'source_description':'User-provided acoustic evaluation archive and saved CatBoost experiment archive. Source archives not redistributed.'},indent=2))
records=lambda d:json.loads(d.to_json(orient='records'))
obj={'acoustic':records(s),'ser':records(m),'cm':records(cm),'foldMetrics':records(pd.read_csv(zs.open('fold_metrics.csv'))),'foldAudit':audits,'tests':stats,'emotionTests':emstats,'families':family,'sensitivity':sensitivity,'rms':rms,'aug':aug,'features':records(fm),'excluded':records(ex),'counts':{'unique':int(f.audio_sha256.nunique()),'ffmpeg':len(bad),'natural':173,'ser':166,'female':int(baseline.gender_candidate.eq('female').sum())},'hashes':source_hashes}
(O/'assets'/'data.js').write_text('window.EVIDENCE = '+json.dumps(obj,ensure_ascii=False,allow_nan=False)+';\n')
print(stats,aug,audits,source_hashes)
