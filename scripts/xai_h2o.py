"""Explain saved H2O model, not a new AutoML training."""
import json
import h2o
import mlflow
import psutil
import joblib
import numpy as np
import pandas as pd
from h2o.backend import H2OLocalServer
from scipy.special import expit
from src.phase02 import A, B, P, ROOT, FEATURES, dataset, read
from scripts.run_phase06 import OUT6, SELECTION, plot_bar, dump


def main():
    if psutil.virtual_memory().available < 2.3*1024**3:
        raise RuntimeError('Close unused applications; need 2.3 GiB available for H2O.')
    server=H2OLocalServer.start(port='54331+',nthreads=2,max_mem_size=1500*1024**2,min_mem_size=256*1024**2,bind_to_localhost=True)
    try:
        h2o.connect(server=server); h2o.no_progress()
        # Same deterministic validation sample and case as Python SHAP.
        x,_=dataset(A,'validation'); sample=x.sample(min(180,len(x)),random_state=42)
        pipe=joblib.load(ROOT/SELECTION[A]['model_path']); k=int(np.argmax(pipe.predict_proba(sample)[:,1]))
        selected=read(ROOT/'artifacts/phase04_automl/h2o_best_classification.json')
        model=h2o.load_model(str(ROOT/selected['model_path']))
        df=sample.copy();types={}
        for c in FEATURES[A]:
            if c in P['numeric']:
                df[c]=pd.to_numeric(df[c],errors='coerce').astype(float);types[c]='real'
            else:
                df[c]='cat_'+df[c].fillna('__MISSING__').astype(str);types[c]='enum'
        frame=h2o.H2OFrame(df,column_types=types)
        values=model.predict_contributions(frame,output_format='original').as_data_frame()
        predictions=model.predict(frame).as_data_frame()['p1'].to_numpy()
        assert 'BiasTerm' in values
        np.testing.assert_allclose(expit(values.sum(axis=1)),predictions,rtol=1e-4,atol=1e-5)
        imp=values.drop(columns='BiasTerm').abs().mean().rename('importance').rename_axis('feature').reset_index().sort_values('importance',ascending=False)
        imp.to_csv(OUT6/'h2o_shap_global.csv',index=False);plot_bar(imp,'h2o_shap_global.png','importance','Mean absolute SHAP (log-odds)')
        vi=model.varimp(use_pandas=True);vi.to_csv(OUT6/'h2o_variable_importance.csv',index=False)
        local=values.iloc[k];top=local.drop('BiasTerm').abs().sort_values(ascending=False).index[:10]
        dump('h2o_shap_local.json',{'model_id':selected['model_id'],'prediction':float(predictions[k]),'bias':float(local['BiasTerm']),'log_odds':float(local.sum()),'additivity_verified':True,'top_contributions':[{'feature':str(c),'contribution':float(local[c])} for c in top]})
        mlflow.set_tracking_uri('sqlite:///medireturn_mlflow.db');mlflow.set_experiment('MediReturn-XAI-phase06')
        with mlflow.start_run(run_name='H2O-TreeSHAP'):
            mlflow.set_tags({'model_id':selected['model_id'],'clinical_validation':'false','evaluation':'validation_exploratory'})
            for f in ['h2o_shap_global.csv','h2o_shap_global.png','h2o_variable_importance.csv','h2o_shap_local.json']:mlflow.log_artifact(str(OUT6/f))
        print('H2O XAI VERIFIED',flush=True)
    finally:
        try:
            conn=h2o.connection()
            if conn is not None: conn.close()
        finally:server.shutdown()

if __name__=='__main__':main()
