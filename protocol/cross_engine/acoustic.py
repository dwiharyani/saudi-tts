from pathlib import Path
import zipfile,json,hashlib
import numpy as np,pandas as pd
from scipy.stats import wilcoxon
R=Path('.'); O=R/'eleven_full_analysis'; z=zipfile.ZipFile(R/'ElevenLabs_Full_Matched_Evaluation.zip'); f=zipfile.ZipFile(R/'run_49518.zip'); m=zipfile.ZipFile(R/'Saudi_SER_5Fold_Results.zip'); read=lambda z,n:pd.read_csv(z.open(n)); cfg=lambda z,n:json.load(z.open(n)); sha=lambda b:hashlib.sha256(b).hexdigest()
E=read(z,'egemaps_elevenlabs.csv'); G=read(z,'generation_metadata.csv'); L=read(z,'logical_metadata.csv'); P=read(z,'full_plan.csv'); F=read(f,'egemaps_all_conditions.csv'); A=read(f,'generation_audit.csv'); S=read(f,'feature_scaling_and_validity.csv'); C=cfg(m,'config.json'); fs=C['feature_names']; labs=C['class_labels']; folds=read(m,'fold_assignments.csv'); prov=cfg(z,'plan_provenance.json')
assert sha(z.read('full_plan.csv'))==prov['plan_sha256']==cfg(z,'config.json')['plan_sha256']; assert sha(z.read('fish_v4_audit.csv'))==prov['fish_audit_sha256']; assert A.equals(read(z,'fish_v4_audit.csv')); assert len(E)==len(L)==len(P)==346 and len(G)==234; assert G.status.eq('SUCCESS').all() and G.output_sha256.nunique()==234; assert E.audio_sha256.nunique()==234 and E.audio_sha256.eq(E.output_sha256).all(); assert len(fs)==88 and fs==cfg(z,'feature_config.json')['features']==cfg(f,'config.json')['features']; assert np.isfinite(E[fs]).all().all(); assert E.set_index('record_id')[P.columns[1:]].sort_index().equals(P.set_index('record_id').sort_index()); assert E[E.action=='REUSE_FIXED'].shape[0]==112
J=E.merge(A,left_on=['audio_id','fish_condition'],right_on=['audio_id','condition'],suffixes=('','_fish'),validate='one_to_one');assert J.fish_sha256.eq(J.audio_sha256_fish).all() and J.seed.eq(J.seed_fish).all() and J.emotion.eq(J.emotion_fish).all() and J.gender_candidate.eq(J.gender_candidate_fish).all();assert set(E[E.ser_audited==1].audio_id)==set(folds.audio_id)
for _,g in E.groupby('audio_id'):
 assert g.text_ar.nunique()==g.seed.nunique()==g.emotion.nunique()==1
 if g.gender_candidate.iloc[0]=='male': assert g.audio_sha256.nunique()==1 and np.array_equal(g[fs].iloc[0],g[fs].iloc[1])
D=pd.concat([F,E[F.columns.intersection(E.columns)]],ignore_index=True); cs=['Natural','Fixed_V1','Fixed_V3','Gender_V3','Fixed_V4','Gender_V4','Fixed_EL','Gender_EL']; N=F[F.condition=='Natural'].set_index('audio_id').sort_index(); sd=S.set_index('feature').loc[fs,'natural_sd']; assert np.allclose(N[N.development_pilot==0][fs].std(),sd)
p=N[['emotion','gender_candidate','development_pilot','audio_decoder']].copy();p['rms_Natural']=N.rms_dbfs
for co in cs[1:]:
 t=D[D.condition==co].set_index('audio_id').loc[N.index];p['distance_'+co]=(t[fs]-N[fs]).abs().div(sd,axis=1).mean(axis=1);p['rms_'+co]=t.rms_dbfs;p['rms_error_'+co]=(t.rms_dbfs-N.rms_dbfs).abs();p['duration_'+co]=t.duration_sec
p.to_csv(O/'paired_acoustic_distances.csv'); scopes={'All_173':p,'Nonpilot_169':p[p.development_pilot==0],'Audited_166':p.loc[folds.audio_id],'Audited_female':p.loc[folds.audio_id].query("gender_candidate=='female'"),'Audited_male':p.loc[folds.audio_id].query("gender_candidate=='male'"),'Nonpilot_no_ffmpeg':p[(p.development_pilot==0)&~p.audio_decoder.str.contains('ffmpeg',case=False)]};rows=[]; tests=[];rng=np.random.default_rng(42)
def holm(a):
 a=np.array(a);i=np.argsort(a);res=np.empty(len(a));res[i]=np.minimum(1,np.maximum.accumulate(a[i]*(len(a)-np.arange(len(a)))));return res
for scope,t in scopes.items():
 for em in ['ALL']+labs:
  s=t if em=='ALL' else t[t.emotion==em]
  for co in cs[1:]: rows.append(dict(scope=scope,emotion=em,condition=co,n=len(s),mean_distance=s['distance_'+co].mean(),median_distance=s['distance_'+co].median(),mean_rms=s['rms_'+co].mean(),mae_rms=s['rms_error_'+co].mean()))
 for a,b in [('Fixed_V4','Fixed_EL'),('Gender_V4','Gender_EL')]:
  x=(t['distance_'+a]-t['distance_'+b]).to_numpy(); boot=x[rng.integers(0,len(x),(10000,len(x)))].mean(1);tests.append(dict(scope=scope,fish=a,eleven=b,n=len(x),mean_improvement=x.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),p=wilcoxon(x).pvalue))
q=pd.DataFrame(tests);q['p_holm_within_scope']=q.groupby('scope').p.transform(holm);q.to_csv(O/'acoustic_tests.csv',index=False); ac=pd.DataFrame(rows);ac.to_csv(O/'acoustic_summary.csv',index=False)
audit=dict(logical=len(E),unique=E.audio_sha256.nunique(),features=len(fs),reported_clip=int(G.decoded_samples_at_or_above_full_scale.sum()),cost_header=float(G.character_cost_header.sum()),cost_missing=int(G.character_cost_header.isna().sum()),duration_new=float(G.duration_sec.sum()),generation_seconds=float(G.generation_seconds.sum()),input_chars=int(G.input_characters.sum()),source_sha256=sha((R/'ElevenLabs_Full_Matched_Evaluation.zip').read_bytes()),note='Raw audio not included; hashes and clipping are metadata only. Original source text hashes reported, source metadata not independently available.');(O/'audit.json').write_text(json.dumps(audit,indent=2));print(audit);print(ac.query("scope=='Nonpilot_169' and emotion=='ALL'").to_string(index=False));print(q.to_string(index=False))
