from pathlib import Path
import json
import os
from datetime import datetime, timezone
from importlib.metadata import version
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn import metrics as m
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def classification(y, raw, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = map(int, m.confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return dict(rows=len(y), positives=int(np.sum(y)), prevalence=float(np.mean(y)),
                average_precision=m.average_precision_score(y, p),
                roc_auc=m.roc_auc_score(y, p), brier_raw=m.brier_score_loss(y, raw),
                brier_calibrated=m.brier_score_loss(y, p), threshold=threshold,
                accuracy=m.accuracy_score(y, pred), balanced_accuracy=m.balanced_accuracy_score(y, pred),
                precision=m.precision_score(y, pred, zero_division=0),
                recall=m.recall_score(y, pred, zero_division=0),
                f1=m.f1_score(y, pred, zero_division=0), alert_rate=float(pred.mean()),
                confusion_matrix=dict(tn=tn, fp=fp, fn=fn, tp=tp))


def regression(y, p, radius, median):
    lo, hi = np.maximum(1, p-radius), np.minimum(14, p+radius)
    baseline = m.mean_absolute_error(y, np.full(len(y), median, dtype=float))
    mae = m.mean_absolute_error(y, p)
    return dict(rows=len(y), mae=mae, rmse=m.root_mean_squared_error(y,p),
                r2=m.r2_score(y,p), median_absolute_error=m.median_absolute_error(y,p),
                interval_coverage=float(np.mean((y>=lo)&(y<=hi))),
                interval_mean_width=float(np.mean(hi-lo)), interval_radius_days=radius,
                train_median_baseline=median, baseline_mae=baseline,
                mae_improvement_percent=100*(baseline-mae)/baseline if baseline else None)


def main():
    from src.phase02 import ROOT, DATA, OUT, PRIVATE, P, FEATURES, A, B, dataset, digest, read
    from medireturn_api.inference import ReferenceEngine
    out = ROOT/'artifacts/phase12_final'
    out.mkdir(parents=True,exist_ok=True)
    result_path = out/'test_evaluation.json'
    if result_path.exists():
        print('FINAL EVALUATION ALREADY SAVED - no new test evaluation performed')
        print(result_path.read_text(encoding='utf8'))
        return
    checksum_path = OUT/'checksums.json'
    frozen = [checksum_path, ROOT/'params.yaml', ROOT/'artifacts/phase04_automl/selected_models.json',
              ROOT/'artifacts/phase06_xai/calibration.json', ROOT/'artifacts/phase06_xai/uncertainty.json',
              ROOT/'artifacts/phase06_xai/manifest.json', ROOT/'models/phase06/readmission_sigmoid.joblib']
    engine = ReferenceEngine()
    for task in (A,B): frozen.append(ROOT/engine.sel[task]['model_path'])
    before = {str(p.relative_to(ROOT)):digest(p) for p in frozen}
    checks = read(checksum_path)
    cohort = {}
    data_hashes = {}
    def checked(p):
        h = digest(p)
        if h != checks[p.name]: raise RuntimeError('Frozen dataset hash mismatch: '+str(p))
        data_hashes[p.name]=h
        return p
    def final_data(task):
        manifest = pd.read_csv(checked(PRIVATE/f'{task}_manifest.csv'))
        groups = {part:set(manifest.loc[manifest.partition.eq(part),'patient_nbr']) for part in ('train','validation','test')}
        assert all(groups.values())
        assert not groups['train'] & groups['test'] and not groups['validation'] & groups['test'] and not groups['train'] & groups['validation']
        x = pd.read_csv(checked(DATA/f'{task}_test_X.csv'), keep_default_na=False, na_values=[''], dtype={k:str for k in FEATURES[task] if k not in P['numeric']})
        y = pd.read_csv(checked(DATA/f'{task}_test_y.csv'), keep_default_na=False, na_values=['']).target.to_numpy()
        assert list(x.columns)==FEATURES[task] and len(x)==len(y)==int(manifest.partition.eq('test').sum())
        assert not pd.isna(y).any()
        cohort[task]={'encounters':len(y),'patients':len(groups['test']),'patient_split_disjoint':True}
        # Report strict API domain differences without excluding held-out encounters.
        invalid=np.zeros(len(x),dtype=bool)
        for f,s in engine.schemas[task].items():
            col=x[f]
            bad=col.isna() & (not s['nullable'])
            if s['type']=='integer': bad=bad | (col.notna() & ((col<s['minimum'])|(col>s['maximum'])|(col%1!=0)))
            else: bad=bad | (col.notna() & ~col.isin(s['values']))
            invalid |= bad.to_numpy()
        cohort[task]['rows_outside_strict_api_schema']=int(invalid.sum())
        return x,y
    print('Evaluating frozen references on reserved test data; no training or tuning.',flush=True)
    with threadpool_limits(2):
        x,y=final_data(A)
        assert set(np.unique(y))=={0,1}
        raw=engine.models[A].predict_proba(x)[:,1]
        p=engine.sigmoid.predict_proba(logit(np.clip(raw,1e-7,1-1e-7)).reshape(-1,1))[:,1]
        assert np.isfinite(p).all() and np.isfinite(raw).all()
        cls=classification(y,raw,p,engine.threshold)
        cls['reference_version']=1
        cm=m.confusion_matrix(y,p>=engine.threshold,labels=[0,1])
        fig,ax=plt.subplots(figsize=(5,4));m.ConfusionMatrixDisplay(cm,display_labels=['Non','Oui']).plot(ax=ax,colorbar=False,cmap='Blues');ax.set(title='RÃ©admission : test final',xlabel='PrÃ©dit',ylabel='ObservÃ©');fig.tight_layout();fig.savefig(out/'confusion_test.png',dpi=150);plt.close(fig)
        fig,ax=plt.subplots(figsize=(6,4));m.PrecisionRecallDisplay.from_predictions(y,p,ax=ax,name='HGB calibrÃ©');ax.axhline(y.mean(),ls='--',color='gray',label='PrÃ©valence');ax.legend();ax.set_title('PrÃ©cision-rappel : test final');fig.tight_layout();fig.savefig(out/'precision_recall_test.png',dpi=150);plt.close(fig)
        x,y=final_data(B)
        assert ((y>=1)&(y<=14)).all()
        raw_duration=engine.models[B].predict(x)
        assert np.isfinite(raw_duration).all()
        pred=np.clip(raw_duration,1,14)
        _,train_y=dataset(B,'train')
        reg=regression(y,pred,engine.radius,float(train_y.median()))
        reg['reference_version']=3
        reg['clipped_predictions']=int(np.sum(pred!=raw_duration))
        fig,ax=plt.subplots(figsize=(6,4));ax.hist(y-pred,bins=30);ax.axvline(0,color='gray',ls='--');ax.set(title='Erreurs de durÃ©e : test final',xlabel='DurÃ©e observÃ©e - estimÃ©e (jours)',ylabel='Nombre');fig.tight_layout();fig.savefig(out/'residuals_test.png',dpi=150);plt.close(fig)
    assert before=={str(p.relative_to(ROOT)):digest(p) for p in frozen}, 'Frozen inputs modified'
    result={'evaluation':'held-out patient-disjoint test','evaluated_utc':datetime.now(timezone.utc).isoformat(),'final_test_used':True,'training_performed':False,'threshold_retuned':False,'clinical_validation':False,'cohorts':cohort,'classification':cls,'regression':reg,'frozen_artifacts_sha256':before,'test_data_sha256':data_hashes,'versions':{k:version(k) for k in ['scikit-learn','lightgbm','numpy','pandas','joblib']},'scope':'Full frozen-model cohort evaluation, not HTTP schema filtering. Duration interval is heuristic; no clinical guarantee.'}
    tmp=result_path.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8');os.replace(tmp,result_path)
    print(json.dumps({k:result[k] for k in ['cohorts','classification','regression','clinical_validation','training_performed','threshold_retuned']},indent=2,ensure_ascii=False))
    print('FINAL TEST EVALUATION SAVED:',result_path)

if __name__=='__main__': main()
