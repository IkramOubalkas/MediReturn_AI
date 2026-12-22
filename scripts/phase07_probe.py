"""Local academic monitoring probe, not a production API."""
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import sys
import joblib,numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits
from src.phase02 import ROOT,A,dataset,read
from scripts.phase07_policy import drift_report
from src.phase02 import P
selection=read(ROOT/'artifacts/phase04_automl/selected_models.json')
cal=read(ROOT/'artifacts/phase06_xai/calibration.json')
model=joblib.load(ROOT/selection[A]['model_path']);sigmoid=joblib.load(ROOT/'models/phase06/readmission_sigmoid.joblib')
x,_=dataset(A,'validation');train,_=dataset(A,'train')
with threadpool_limits(2):
    p=model.predict_proba(x)[:,1]; p=sigmoid.predict_proba(logit(np.clip(p,1e-7,1-1e-7)).reshape(-1,1))[:,1]
idx=int(np.argmax(p)); sample=x.iloc[[idx]]
normal=drift_report(train,x,P['numeric']); shifted=x.copy();shifted['number_inpatient']=shifted['number_inpatient'].fillna(0)+3
simulated=drift_report(train,shifted,P['numeric'])
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ('/probe','/drift-demo','/health'):
            self.send_error(404);return
        try:
            with threadpool_limits(2):
                raw=model.predict_proba(sample)[:,1];prob=float(sigmoid.predict_proba(logit(np.clip(raw,1e-7,1-1e-7)).reshape(-1,1))[0,1])
            flags=simulated['flagged'] if self.path=='/drift-demo' else normal['flagged']
            payload={'status':'ok','high_risk':bool(prob>=cal['threshold']),'probability':prob,'threshold':cal['threshold'],'drift_flags':flags,'simulated_drift':self.path=='/drift-demo','clinical_validation':False}
            body=json.dumps(payload).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        except Exception: self.send_error(503)
    def log_message(self,*args): pass
ThreadingHTTPServer(('127.0.0.1',int(sys.argv[1])),Handler).serve_forever()
