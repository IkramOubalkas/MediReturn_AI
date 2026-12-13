"""Academic XAI benchmark. Never loads final-test features or targets."""
import gc
import json
import hashlib
from pathlib import Path
from importlib.metadata import version

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
import mlflow
import numpy as np
import pandas as pd
import shap
from scipy.special import expit, logit
from sklearn import metrics as m
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from fairlearn.metrics import MetricFrame, selection_rate, true_positive_rate, false_positive_rate
from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from lime.lime_tabular import LimeTabularExplainer
from src.phase02 import A, B, P, ROOT, OUT, PRIVATE, FEATURES, dataset, digest, read
from src.baselines import build

OUT6 = ROOT / 'artifacts/phase06_xai'
MODELS6 = ROOT / 'models/phase06'
OUT6.mkdir(parents=True, exist_ok=True)
MODELS6.mkdir(parents=True, exist_ok=True)
SEED = 42
SELECTION = read(ROOT / 'artifacts/phase04_automl/selected_models.json')


def dump(name, value):
    def cast(x):
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, np.ndarray): return x.tolist()
        raise TypeError(type(x).__name__)
    (OUT6 / name).write_text(json.dumps(value, indent=2, default=cast, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def plot_bar(df, name, value, label='importance', top=15):
    s = df.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(s['feature'], s[value]); ax.set_xlabel(label)
    fig.tight_layout(); fig.savefig(OUT6 / name, dpi=150); plt.close(fig)


def manifest(task, part):
    p = PRIVATE / f'{task}_manifest.csv'
    assert digest(p) == read(OUT / 'checksums.json')[p.name]
    z = pd.read_csv(p)
    return z.loc[z.partition.eq(part)].reset_index(drop=True)


def score(task, y, p):
    if task == A:
        return {'average_precision': m.average_precision_score(y,p), 'roc_auc':m.roc_auc_score(y,p), 'brier':m.brier_score_loss(y,p)}
    return {'mae':m.mean_absolute_error(y,p), 'rmse':m.root_mean_squared_error(y,p), 'r2':m.r2_score(y,p)}


def predict(task, model, x):
    return model.predict_proba(x)[:,1] if task == A else model.predict(x)


def log_run(name, scores, files=(), tags=None):
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({'evaluation':'validation_exploratory','clinical_validation':'false', **(tags or {})})
        mlflow.log_metrics({k:float(v) for k,v in scores.items() if np.isfinite(v)})
        for f in files: mlflow.log_artifact(str(OUT6 / f))
        return mlflow.active_run().info.run_id


def group_oof(task, pipe, x, y, groups):
    p = np.full(len(y), np.nan)
    for i,(tr,cal) in enumerate(GroupKFold(n_splits=3).split(x,y,groups),1):
        assert not set(groups.iloc[tr]) & set(groups.iloc[cal])
        model = clone(pipe)
        model.fit(x.iloc[tr],y.iloc[tr]); p[cal] = predict(task,model,x.iloc[cal])
        print(f'  {task} OOF {i}/3',flush=True); del model; gc.collect()
    assert np.isfinite(p).all()
    return p


def classify_calibrate(pipe,x,y,xv,yv,g):
    oof = group_oof(A,pipe,x,y,g)
    i,j = next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=SEED).split(x,y,g))
    assert not set(g.iloc[i]) & set(g.iloc[j])
    def logits(p): return logit(np.clip(p,1e-7,1-1e-7)).reshape(-1,1)
    cal=LogisticRegression(C=1000,random_state=SEED).fit(logits(oof[i]),y.iloc[i])
    p_tune=cal.predict_proba(logits(oof[j]))[:,1]
    pr,re,ts=m.precision_recall_curve(y.iloc[j],p_tune)
    f1=2*pr[:-1]*re[:-1]/np.maximum(pr[:-1]+re[:-1],1e-12)
    t=float(ts[np.argmax(f1)])
    raw=predict(A,pipe,xv); p=cal.predict_proba(logits(raw))[:,1]; pred=(p>=t).astype(int)
    result={'raw':score(A,yv,raw),'calibrated':score(A,yv,p),'threshold':t,'threshold_source':'group-separated training OOF tuning subset','calibration_source':'group-separated training OOF calibration subset','recall':m.recall_score(yv,pred),'precision':m.precision_score(yv,pred,zero_division=0),'f1':m.f1_score(yv,pred,zero_division=0),'alert_rate':float(pred.mean()),'clinical_validation':False}
    joblib.dump(cal,MODELS6/'readmission_sigmoid.joblib',compress=3)
    dump('calibration.json',result)
    fig,ax=plt.subplots(figsize=(6,5)); ax.plot([0,1],[0,1],'--',label='Ideal')
    for p0,label in [(raw,'Original'),(p,'Calibre OOF')]:
        a,b=calibration_curve(yv,p0,n_bins=10,strategy='quantile'); ax.plot(b,a,'o-',label=label)
    ax.set(xlabel='Probabilite moyenne',ylabel='Frequence observee');ax.legend();fig.tight_layout();fig.savefig(OUT6/'calibration.png',dpi=150);plt.close(fig)
    log_run('calibration',{'brier_raw':result['raw']['brier'],'brier_calibrated':result['calibrated']['brier'],'threshold':t,'recall':result['recall'],'precision':result['precision'],'f1':result['f1']},['calibration.json','calibration.png'])
    return p,pred,t


def regression_uncertainty(pipe,x,y,xv,yv,g):
    oof=group_oof(B,pipe,x,y,g); residual=np.abs(y.to_numpy()-oof)
    q=float(np.quantile(residual,.90,method='higher'))
    p=predict(B,pipe,xv); lo=np.clip(p-q,1,14); hi=np.clip(p+q,1,14)
    result={'nominal_level':.9,'oof_absolute_residual_q90_days':q,'validation_coverage':float(((yv>=lo)&(yv<=hi)).mean()),'mean_width_days':float((hi-lo).mean()),'method':'patient-grouped training OOF residual heuristic; not a guaranteed conformal interval','clinical_validation':False}
    dump('uncertainty.json',result); log_run('uncertainty',{'coverage':result['validation_coverage'],'mean_width':result['mean_width_days'],'q90_days':q},['uncertainty.json'])
    return p


def explain(task,pipe,x,y,xv,yv):
    print('Permutation, SHAP, PDP/ICE:',task,flush=True)
    z=xv.sample(min(2500,len(xv)),random_state=SEED); yz=yv.loc[z.index]
    imp=permutation_importance(pipe,z,yz,scoring='average_precision' if task==A else 'neg_mean_absolute_error',n_repeats=3,random_state=SEED,n_jobs=1)
    table=pd.DataFrame({'feature':z.columns,'importance':imp.importances_mean,'std':imp.importances_std}).sort_values('importance',ascending=False)
    table.to_csv(OUT6/f'permutation_{task}.csv',index=False);plot_bar(table,f'permutation_{task}.png','importance')
    prep=pipe.named_steps['prep']; model=pipe.named_steps['model']; names=prep.get_feature_names_out().tolist()
    sample=xv.sample(min(180,len(xv)),random_state=SEED)
    transformed=np.asarray(prep.transform(sample),dtype=float)
    if task==B and hasattr(model,'booster_'):
        contrib=np.asarray(model.booster_.predict(transformed,pred_contrib=True))
        values=contrib[:,:-1];base=np.array([contrib[0,-1]])
        np.testing.assert_allclose(contrib[:,-1],base[0])
    else:
        explainer=shap.TreeExplainer(model,model_output='raw')
        values=np.asarray(explainer.shap_values(transformed)); base=np.asarray(explainer.expected_value).reshape(-1)
    if values.ndim==3: values=values[:,:,1]; base=base[-1:]
    assert values.shape==transformed.shape and base.size==1
    raw=model.decision_function(transformed) if task==A else model.predict(transformed)
    np.testing.assert_allclose(values.sum(axis=1)+base[0],raw,atol=2e-4,rtol=2e-4)
    df=pd.DataFrame({'feature':names,'importance':np.abs(values).mean(axis=0)}).sort_values('importance',ascending=False)
    df.to_csv(OUT6/f'shap_{task}.csv',index=False)
    shap.summary_plot(values,transformed,feature_names=names,max_display=12,show=False);plt.tight_layout();plt.savefig(OUT6/f'shap_{task}.png',dpi=150,bbox_inches='tight');plt.close('all')
    k=int(np.argmax(predict(task,pipe,sample))) if task==A else 0
    loc=sorted(zip(names,values[k]),key=lambda v:abs(v[1]),reverse=True)[:10]
    dump(f'shap_local_{task}.json',{'model_output':'log_odds' if task==A else 'days','base_value':float(base[0]),'output':float(raw[k]),'prediction':float(predict(task,pipe,sample.iloc[[k]])[0]),'additivity_verified':True,'top_contributions':[{'feature':a,'contribution':float(b)} for a,b in loc]})
    # Brute-force PDP and ICE in original feature units, not encoded units.
    features=['number_inpatient','number_emergency'] if task==A else ['number_inpatient','number_outpatient']
    reference=xv.sample(min(400,len(xv)),random_state=SEED).copy()
    for feature in features:
        grid=np.unique(np.quantile(x[feature].dropna(),np.linspace(0,.99,12))).astype(float)
        if len(grid)<2: grid=np.sort(x[feature].dropna().unique())[:12]
        ice=[]
        for v in grid:
            modified=reference.copy(); modified[feature]=v
            ice.append(predict(task,pipe,modified))
        ice=np.array(ice).T
        pd.DataFrame({'value':grid,'pdp':ice.mean(axis=0)}).to_csv(OUT6/f'pdp_{task}_{feature}.csv',index=False)
        fig,ax=plt.subplots(figsize=(7,4));ax.plot(grid,ice[:40].T,color='gray',alpha=.15);ax.plot(grid,ice.mean(axis=0),color='black',lw=2,label='PDP');ax.set(xlabel=feature,ylabel='Probabilite' if task==A else 'Jours');ax.legend();fig.tight_layout();fig.savefig(OUT6/f'ice_{task}_{feature}.png',dpi=150);plt.close(fig)
    if task==A:
        # LIME in transformed feature space; independent perturbations can be unrealistic.
        train=np.asarray(prep.transform(x.sample(min(3000,len(x)),random_state=SEED)),dtype=float)
        indices=list(range(prep.output_indices_['category'].start,prep.output_indices_['category'].stop))
        runs=[]
        for seed in range(5):
            lime=LimeTabularExplainer(train,feature_names=names,class_names=['0','1'],categorical_features=indices,discretize_continuous=True,random_state=seed)
            e=lime.explain_instance(transformed[k],model.predict_proba,labels=(1,),num_features=10,num_samples=1500)
            for idx,w in e.as_map()[1]: runs.append({'seed':seed,'feature':names[idx],'weight':float(w),'local_r2':float(e.score)})
        l=pd.DataFrame(runs);l.to_csv(OUT6/'lime_runs.csv',index=False)
        stability=l.pivot_table(index='feature',columns='seed',values='weight').reindex(columns=range(5)).fillna(0)
        stable=pd.DataFrame({'feature':stability.index,'mean_weight':stability.mean(axis=1).values,'std':stability.std(axis=1).values,'selected_runs':(stability!=0).sum(axis=1).values,'sign_flip':((stability>0).any(axis=1)&(stability<0).any(axis=1)).values})
        stable['abs_mean']=stable.mean_weight.abs();stable.sort_values('abs_mean',ascending=False).to_csv(OUT6/'lime_stability.csv',index=False)
        # Scenario analysis only: historical variables are not actionable clinical interventions.
        case=sample.iloc[[k]].copy(); before=float(predict(A,pipe,case)[0]); trials=[]
        for f in ['number_inpatient','number_emergency','number_outpatient']:
            original=case[f].iloc[0]
            if pd.isna(original) or original<=0: continue
            alt=case.copy(); alt[f]=0
            after=float(predict(A,pipe,alt)[0]);trials.append({'feature':f,'original':float(original),'hypothetical':0,'before':before,'after':after,'delta':after-before})
        dump('counterfactual.json',{'type':'hypothetical model sensitivity, not medical advice; historical fields cannot be changed','trials':trials,'message_fr':'Les antecedents de recours aux soins peuvent influencer le score estime. Ce scenario ne permet pas de modifier le passe ni de recommander un traitement.'})
    return table


def fairness(task,y,p,groups,pred=None):
    rows=[]; gaps={}
    for feature in ['race','gender','age']:
        g=groups[feature].fillna('Unknown').astype(str)
        if task==A:
            funcs={'selection_rate':selection_rate,'tpr':true_positive_rate,'fpr':false_positive_rate,'accuracy':m.accuracy_score}
            mf=MetricFrame(metrics=funcs,y_true=y,y_pred=pred,sensitive_features=g)
        else:
            mf=MetricFrame(metrics={'mae':m.mean_absolute_error},y_true=y,y_pred=p,sensitive_features=g)
        valid=[]
        for group, row in mf.by_group.iterrows():
            mask=g.eq(group); n=int(mask.sum())
            if n<50: continue  # suppress small groups, no individual identifiers
            d={'task':task,'attribute':feature,'group':str(group),'n':n}
            if task==A:
                pos=int(y[mask].sum()); neg=n-pos
                d.update({'positives':pos,'selection_rate':float(row['selection_rate']),'accuracy':float(row['accuracy']),'tpr':float(row['tpr']) if pos>=10 else np.nan,'fpr':float(row['fpr']) if neg>=10 else np.nan})
            else: d['mae']=float(row['mae'])
            rows.append(d);valid.append(d)
        t=pd.DataFrame(valid);gap={}
        for metric in (['selection_rate','tpr','fpr'] if task==A else ['mae']):
            if metric in t and t[metric].notna().sum()>=2:gap[metric]=float(t[metric].max()-t[metric].min())
        gaps[feature]=gap
    pd.DataFrame(rows).to_csv(OUT6/f'fairness_{task}.csv',index=False)
    dump(f'fairness_gaps_{task}.json',{'minimum_group_size':50,'minimum_class_count':10,'gaps':gaps,'note':'Descriptive historical group gaps; not evidence of fairness or causal discrimination.'})


def interpretable(task,pipe,x,y,xv,yv,threshold=None):
    print('Interpretable models:',task,flush=True)
    prep=pipe.named_steps['prep']; names=prep.get_feature_names_out().tolist()
    a=np.asarray(prep.transform(x),dtype=float); b=np.asarray(prep.transform(xv),dtype=float)
    cls=ExplainableBoostingClassifier if task==A else ExplainableBoostingRegressor
    ebm=cls(feature_names=names,interactions=0,outer_bags=3,max_bins=128,max_rounds=300,n_jobs=2,random_state=SEED)
    ebm.fit(a,y); p=predict(task,ebm,b); metrics=score(task,yv,p)
    table=pd.DataFrame({'feature':ebm.term_names_,'importance':ebm.term_importances()}).sort_values('importance',ascending=False)
    table.to_csv(OUT6/f'ebm_{task}.csv',index=False);plot_bar(table,f'ebm_{task}.png','importance')
    loc=ebm.explain_local(b[:1]).data(0); base=float(np.asarray(ebm.intercept_).reshape(-1)[0]); terms=np.asarray(loc['scores'],dtype=float); predicted=float(expit(base+terms.sum()) if task==A else base+terms.sum())
    np.testing.assert_allclose(predicted,p[0],atol=1e-6)
    dump(f'ebm_local_{task}.json',{'intercept':base,'prediction':predicted,'additivity_verified':True,'terms':[{ 'feature':str(n),'contribution':float(v)} for n,v in zip(loc['names'],terms)]})
    joblib.dump(Pipeline([('prep',prep),('model',ebm)]),MODELS6/f'ebm_{task}.joblib',compress=3)
    comparisons={'EBM':metrics}
    # Previously evaluated reference interpretable baselines, same validation partition.
    baseline_scores=read(OUT / f'{task}.json')
    for key in (['LogisticRegression','DecisionTreeClassifier'] if task==A else ['Ridge','DecisionTreeRegressor']):
        if key in baseline_scores: comparisons[key]=baseline_scores[key]
    if task==A:
        # Fit a shallow surrogate to mimic reference model decisions, not ground truth.
        forest=joblib.load(PRIVATE/'RandomForestClassifier.joblib')
        mdi=pd.DataFrame({'feature':forest.named_steps['prep'].get_feature_names_out(),'importance':forest.named_steps['model'].feature_importances_}).sort_values('importance',ascending=False)
        mdi.to_csv(OUT6/'mdi_forest.csv',index=False);plot_bar(mdi,'mdi_forest.png','importance','Mean decrease in impurity')
        reftr=(predict(A,pipe,x)>=threshold).astype(int); refval=(predict(A,pipe,xv)>=threshold).astype(int)
        for depth in [3,5]:
            s=DecisionTreeClassifier(max_depth=depth,random_state=SEED).fit(a,reftr); pr=s.predict(b)
            comparisons[f'surrogate_depth_{depth}']={'fidelity':float((pr==refval).mean()),'positive_fidelity':float((pr[refval==1]==1).mean()) if refval.sum() else None}
        # Illustrative monotonic hypothesis only, not a validated clinical rule.
        constraints=[1 if n.endswith('__number_inpatient') or n.endswith('__number_emergency') else 0 for n in names]
        assert sum(constraints)==2
        fig,ax=plt.subplots(figsize=(7,4)); sample=xv.sample(400,random_state=SEED).copy(); grid=np.sort(x.number_inpatient.dropna().unique());grid=grid[np.isfinite(grid)][:15]
        for lab,con in [('unconstrained',None),('hypothetical_monotonic',constraints)]:
            h=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,random_state=SEED,monotonic_cst=con).fit(a,y)
            comparisons[lab]=score(A,yv,h.predict_proba(b)[:,1]); curve=[]
            for v in grid:
                zz=sample.copy();zz['number_inpatient']=v;curve.append(h.predict_proba(prep.transform(zz))[:,1].mean())
            ax.plot(grid,curve,label=lab)
        ax.set(xlabel='number_inpatient',ylabel='Predicted probability');ax.legend();fig.tight_layout();fig.savefig(OUT6/'monotonicity.png',dpi=150);plt.close(fig)
    dump(f'interpretable_{task}.json',comparisons);log_run('EBM-'+task,metrics,[f'ebm_{task}.csv',f'ebm_{task}.png',f'ebm_local_{task}.json',f'interpretable_{task}.json'])


def leakage_demo(x,y,xv,yv):
    # Deliberately invalid target-derived proxy, isolated in memory only.
    z=x[['number_inpatient','number_emergency']].fillna(0).copy();v=xv[z.columns].fillna(0).copy()
    z['FORBIDDEN_target_proxy']=y.to_numpy();v['FORBIDDEN_target_proxy']=yv.to_numpy()
    model=DecisionTreeClassifier(max_depth=3,random_state=SEED).fit(z,y)
    p=model.predict_proba(v)[:,1]
    r=permutation_importance(model,v,yv,scoring='average_precision',n_repeats=3,random_state=SEED)
    imp=dict(zip(z.columns,r.importances_mean.tolist()))
    assert set(z.columns)-set(FEATURES[A])=={'FORBIDDEN_target_proxy'}
    dump('leakage_demo.json',{'status':'REJECTED','synthetic_target_proxy':True,'average_precision_invalid':m.average_precision_score(yv,p),'importance':imp,'forbidden_features':['FORBIDDEN_target_proxy'],'saved_model':False})


def main():
    mlflow.set_tracking_uri('sqlite:///medireturn_mlflow.db');mlflow.set_experiment('MediReturn-XAI-phase06')
    summary={}
    for task in [A,B]:
        print('\n=== PHASE 6 '+task.upper()+' ===',flush=True)
        x,y=dataset(task,'train');xv,yv=dataset(task,'validation')
        g=manifest(task,'train');gv=manifest(task,'validation');assert len(g)==len(x) and len(gv)==len(xv)
        assert not set(g.patient_nbr)&set(gv.patient_nbr)
        assert list(x.columns)==FEATURES[task] and not {'patient_nbr','encounter_id','race','gender'}&set(x.columns)
        pipe=joblib.load(ROOT / SELECTION[task]['model_path'])
        with threadpool_limits(2):
            if task==A:
                p,pred,t=classify_calibrate(pipe,x,y,xv,yv,g.patient_nbr)
                fairness(task,yv,p,gv,pred);leakage_demo(x,y,xv,yv)
            else:
                p=regression_uncertainty(pipe,x,y,xv,yv,g.patient_nbr);t=None
                fairness(task,yv,p,gv)
            imp=explain(task,pipe,x,y,xv,yv)
            # Surrogate uses original reference exploratory threshold, not calibrated threshold.
            interpretable(task,pipe,x,y,xv,yv,SELECTION[A]['exploratory_threshold'] if task==A else None)
        summary[task]={'algorithm':SELECTION[task]['algorithm'],'validation':score(task,yv,p),'top_permutation_feature':str(imp.feature.iloc[0]),'clinical_validation':False}
        del x,y,xv,yv,g,gv,pipe,p;gc.collect()
    dump('python_xai_summary.json',summary)
    dump('model_card.json',{'purpose':'Academic decision-support prototype; human review only','data':'UCI Diabetes 130-US Hospitals, 1999-2008','readmission_at':'discharge','duration_at':'admission','selection':SELECTION,'validation_is_reused_for_model_selection':True,'clinical_validation':False,'final_test_used':False,'limitations':['Historical US population; no external validation','Low readmission precision and sensitivity; no clinical decision threshold','Negative regression R2 for selected MAE model','Uncertainty interval heuristic, not guaranteed','SHAP and LIME are model explanations, not causal effects','Group metrics are descriptive; small groups suppressed'],'orange_evidence':'See phase05_orange','prefect_gate':'Phase 7'})
    with mlflow.start_run(run_name='xai-evidence'):
        mlflow.set_tags({'clinical_validation':'false','final_test_used':'false'})
        mlflow.log_artifacts(str(OUT6),artifact_path='xai')
    print(json.dumps(summary,indent=2,default=str),flush=True)
    print('PYTHON XAI VERIFIED - FINAL TEST NOT USED',flush=True)

if __name__=='__main__':main()
