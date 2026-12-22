"""Prefect workflow; all candidates isolated from phase02/04/06 references."""
import json, subprocess, sys, os, hashlib
from pathlib import Path
from datetime import datetime, timezone
import joblib, mlflow, numpy as np, pandas as pd
from prefect import flow, task, get_run_logger
from prefect.runtime import flow_run
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, mean_absolute_error
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits
from src.phase02 import A,B,ROOT,FEATURES,P,dataset,read
from scripts.phase07_policy import quality_gate, explanation_gate, drift_report, GateRejected
OUT7=ROOT/'artifacts/phase07_monitoring'; OUT7.mkdir(parents=True,exist_ok=True)
SEL=read(ROOT/'artifacts/phase04_automl/selected_models.json')
REF={'average_precision':SEL[A]['average_precision'],'mae':SEL[B]['mae']}

def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False,default=str),encoding='utf-8')

def hashes():
    return {k:hashlib.sha256((ROOT/SEL[k]['model_path']).read_bytes()).hexdigest() for k in (A,B)}

@task(retries=2,retry_delay_seconds=5)
def replay_dvc():
    before=hashes()
    r=subprocess.run([sys.executable,'-m','dvc','status','--json','prepare','train','evaluate','package'],cwd=ROOT,capture_output=True,text=True,check=True)
    if json.loads(r.stdout):
        raise RuntimeError('Existing DVC stages are dirty; refusing to overwrite references')
    r=subprocess.run([sys.executable,'-m','dvc','repro'],cwd=ROOT,capture_output=True,text=True,check=True)
    get_run_logger().info(r.stdout[-1200:])
    if before!=hashes(): raise RuntimeError('Reference artifact changed')
    return before

@task
def monitor(scenario,folder):
    x,_=dataset(A,'train'); xv,_=dataset(A,'validation')
    batch=xv.copy()
    real=drift_report(x,xv,P['numeric'])
    batch['number_inpatient']=batch['number_inpatient'].fillna(0)+3
    simulated=drift_report(x,batch,P['numeric'])
    result={'historical_validation':real,'simulated_shift':simulated,'simulation_only':True,'scenario':scenario}
    write(folder/'drift.json',result)
    get_run_logger().info('Historical flags=%s; simulated flags=%s',real['flagged'],simulated['flagged'])
    return result

@task
def retrain(scenario,folder):
    scores={}; importances={}; paths={}
    for key in (A,B):
        x,y=dataset(key,'train'); xv,yv=dataset(key,'validation')
        ref=joblib.load(ROOT/SEL[key]['model_path'])
        candidate=clone(ref)
        if scenario=='degraded' and key==A:
            candidate.set_params(model=DummyClassifier(strategy='prior'))
        with threadpool_limits(2):
            candidate.fit(x,y)
            pred=candidate.predict_proba(xv)[:,1] if key==A else candidate.predict(xv)
            scores.update({'average_precision':float(average_precision_score(yv,pred))} if key==A else {'mae':float(mean_absolute_error(yv,pred))})
            idx=xv.sample(min(1600,len(xv)),random_state=42).index
            imp=permutation_importance(candidate,xv.loc[idx],yv.loc[idx],scoring='average_precision' if key==A else 'neg_mean_absolute_error',n_repeats=3,n_jobs=1,random_state=42)
        importances[key]=dict(zip(xv.columns,map(float,imp.importances_mean)))
        if scenario=='leakage' and key==A:
            # Negative-control metadata injection; no forbidden data used for training.
            importances[key]['readmitted']=1.0
        p=ROOT/'models/phase07'/folder.name/f'{key}.joblib';p.parent.mkdir(parents=True,exist_ok=True)
        joblib.dump(candidate,p,compress=3);paths[key]=str(p.relative_to(ROOT))
    result={'scores':scores,'importances':importances,'paths':paths,'scenario':scenario,'clinical_validation':False}
    write(folder/'candidate.json',result)
    return result

@task
def validate_quality(candidate):
    quality_gate(candidate['scores'],REF)
    return True

@task
def validate_xai(candidate,folder):
    # TP08's 60% positive-importance dominance guardrail, not a clinical criterion.
    results={k:explanation_gate(candidate['importances'][k],FEATURES[k],.60) for k in (A,B)}
    write(folder/'explanation_gate.json',results)
    return results

@task
def stage_candidate(candidate,folder):
    # Register only accepted candidates; never change reference/demo aliases used by the app.
    import mlflow.sklearn
    from mlflow.models import infer_signature
    client=mlflow.MlflowClient(); versions={}
    mlflow.set_experiment('MediReturn-phase07-candidates')
    for k in (A,B):
        p=ROOT/candidate['paths'][k]; model=joblib.load(p); x,_=dataset(k,'validation'); sample=x.head(50)
        with threadpool_limits(2):
            expected=model.predict_proba(sample) if k==A else model.predict(sample)
        with mlflow.start_run(run_name=f'{folder.name}-{k}'):
            mlflow.log_metrics(candidate['scores']); mlflow.set_tags({'clinical_validation':'false','evaluation':'validation','promotion_scope':'candidate_only'})
            kwargs={'pyfunc_predict_fn':'predict_proba'} if k==A else {}
            info=mlflow.sklearn.log_model(model,name='model',signature=infer_signature(sample,expected),serialization_format='cloudpickle',**kwargs)
            name=SEL[k]['registry']; v=mlflow.register_model(info.model_uri,name)
            restored=mlflow.pyfunc.load_model(f'models:/{name}/{v.version}')
            np.testing.assert_allclose(restored.predict(sample),expected,rtol=1e-6,atol=1e-7)
            client.set_model_version_tag(name,v.version,'clinical_validation','false')
            client.set_model_version_tag(name,v.version,'calibration_status','not_revalidated')
            versions[k]={'registry':name,'version':int(v.version)}
    # Alias changes after both models pass reload verification.
    previous={}
    try:
        for k,v in versions.items():
            previous[k]=client.get_registered_model(v['registry']).aliases.get('phase07_candidate')
            client.set_registered_model_alias(v['registry'],'phase07_candidate',v['version'])
    except Exception:
        for k,old in previous.items():
            name=versions[k]['registry']
            if old is None: client.delete_registered_model_alias(name,'phase07_candidate')
            else: client.set_registered_model_alias(name,'phase07_candidate',old)
        raise
    write(folder/'candidate_registry.json',versions)
    return versions

@task
def notify(folder,status,detail):
    event={'utc':datetime.now(timezone.utc).isoformat(),'status':status,'detail':detail,'clinical_validation':False}
    write(folder/'notification.json',event)
    get_run_logger().info('NOTIFICATION: %s %s',status,detail)

@flow(name='medireturn-reentrainement',log_prints=True)
def reentrainement(scenario:str='normal'):
    if scenario not in ('normal','degraded','leakage','drift'): raise ValueError('Unknown scenario')
    mlflow.set_tracking_uri('sqlite:///medireturn_mlflow.db');mlflow.set_registry_uri('sqlite:///medireturn_mlflow.db')
    folder=OUT7/str(flow_run.id); folder.mkdir(parents=True,exist_ok=True)
    before=hashes();client=mlflow.MlflowClient();aliases={k:client.get_model_version_by_alias(SEL[k]['registry'],'reference').version for k in (A,B)}
    status='failed'
    try:
        replay_dvc(); monitor(scenario,folder); candidate=retrain(scenario,folder)
        mlflow.set_experiment('MediReturn-phase07-gates')
        with mlflow.start_run(run_name=folder.name):
            mlflow.log_metrics(candidate['scores']);mlflow.set_tags({'scenario':scenario,'clinical_validation':'false','evaluation':'validation'})
            mlflow.log_artifact(str(folder/'candidate.json'))
            try:
                validate_quality(candidate);validate_xai(candidate,folder)
                mlflow.set_tag('gate_status','accepted')
            except Exception:
                mlflow.set_tag('gate_status','rejected');raise
        if scenario in ('degraded','leakage'): raise RuntimeError('Negative control unexpectedly passed')
        stage_candidate(candidate,folder);status='accepted_candidate';notify(folder,status,'Reference remains unchanged; calibration and clinical review pending.')
    except Exception as exc:
        notify(folder,'rejected_or_failed',str(exc));raise
    finally:
        same=before==hashes() and all(client.get_model_version_by_alias(SEL[k]['registry'],'reference').version==aliases[k] for k in (A,B))
        write(folder/'reference_integrity.json',{'unchanged':same,'aliases':aliases,'scenario':scenario,'status':status,'final_test_used':False})
        if not same: raise RuntimeError('Reference integrity failure')
    return status
