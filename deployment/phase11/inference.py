"""Load frozen reference artifacts; never use the final test partition."""
from pathlib import Path
import hashlib, json, math
import joblib, numpy as np, pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits
from threading import RLock

A,B='classification','regression'

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

class ReferenceEngine:
    def __init__(self):
        from src.phase02 import ROOT, FEATURES, P, dataset, read
        self.root=ROOT; self.features=FEATURES; self.numeric=set(P['numeric']); self.lock=RLock()
        self.sel=read(ROOT/'artifacts/phase04_automl/selected_models.json')
        self.cal=read(ROOT/'artifacts/phase06_xai/calibration.json')
        self.unc=read(ROOT/'artifacts/phase06_xai/uncertainty.json')
        self.manifest=read(ROOT/'artifacts/phase06_xai/manifest.json')
        self.models={}; self.schemas={}; self.examples={}; self.hashes={}
        forbidden={'patient_nbr','encounter_id','race','gender','readmitted'}
        for k in (A,B):
            assert not forbidden.intersection(FEATURES[k])
            path=ROOT/self.sel[k]['model_path']; h=digest(path)
            if self.sel[k].get('sha256') and h!=self.sel[k]['sha256']: raise RuntimeError('Empreinte du modèle invalide')
            self.hashes[k]=h; self.models[k]=joblib.load(path)
            x,_=dataset(k,'train')
            schema={}
            for f in FEATURES[k]:
                if f in self.numeric:
                    schema[f]={'type':'integer','minimum':0,'maximum':max(int(x[f].max()),1),'nullable':bool(x[f].isna().any())}
                else:
                    schema[f]={'type':'string','values':sorted(x[f].dropna().astype(str).unique().tolist()),'nullable':bool(x[f].isna().any())}
            self.schemas[k]=schema
            # Schema-derived, illustrative input, not an actual patient record.
            example={}
            for f,s in schema.items():
                example[f]=int(x[f].median()) if s['type']=='integer' else str(x[f].dropna().mode().iloc[0])
            self.examples[k]=example
        p=ROOT/'models/phase06/readmission_sigmoid.joblib'
        if digest(p)!=self.manifest['models'][p.name]: raise RuntimeError('Empreinte du calibrateur invalide')
        self.sigmoid=joblib.load(p)
        self.threshold=float(self.cal['threshold']); self.radius=float(self.unc['oof_absolute_residual_q90_days'])
    def validate(self,task,features):
        schema=self.schemas[task]
        if set(features)!=set(schema): raise ValueError('Champs requis ou inattendus : vérifier le schéma.')
        for f,s in schema.items():
            v=features[f]
            if v is None and s['nullable']: continue
            if s['type']=='integer':
                if type(v) is not int or not s['minimum']<=v<=s['maximum']: raise ValueError(f'Valeur numérique hors domaine : {f}')
            elif not isinstance(v,str) or v not in s['values']: raise ValueError(f'Catégorie non prise en charge : {f}')
    def predict(self,task,features):
        self.validate(task,features)
        row=pd.DataFrame([{f:np.nan if features[f] is None else features[f] for f in self.features[task]}],columns=self.features[task])
        with self.lock,threadpool_limits(2):
            if task==A:
                raw=float(self.models[A].predict_proba(row)[0,1]); p=float(self.sigmoid.predict_proba(logit(np.clip([raw],1e-7,1-1e-7)).reshape(-1,1))[0,1])
                if not math.isfinite(p): raise RuntimeError('Prédiction non finie')
                return {'probabilite':p,'probabilite_brute':raw,'seuil_experimental':self.threshold,'revue_humaine':p>=self.threshold,'version_reference':1,'moment':'sortie','validation_clinique':False}
            value=float(self.models[B].predict(row)[0]); value=float(np.clip(value,1,14))
            if not math.isfinite(value): raise RuntimeError('Prédiction non finie')
            return {'duree_estimee_jours':value,'intervalle_jours':[max(1,value-self.radius),min(14,value+self.radius)],'couverture_validation':float(self.unc['validation_coverage']),'intervalle_garanti':False,'version_reference':3,'moment':'admission','validation_clinique':False}
