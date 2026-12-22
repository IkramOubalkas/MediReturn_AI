import json
import pytest
from fastapi.testclient import TestClient
from medireturn_api.app import create_app
class Fake:
    threshold=.14
    schemas={k:{'x':{'type':'integer','minimum':0,'maximum':10,'nullable':False}} for k in ['classification','regression']}
    examples={k:{'x':1} for k in schemas}
    def predict(self,k,f):
        if set(f)!={'x'} or type(f['x']) is not int or not 0<=f['x']<=10:raise ValueError('Données invalides.')
        return {'probabilite':.2,'revue_humaine':True,'validation_clinique':False} if k=='classification' else {'duree_estimee_jours':4,'validation_clinique':False}
@pytest.fixture
def setup(tmp_path):
    config={'jwt_secret':'j'*48,'api_key':'k'*48,'users':[{'username':u,'password':'password-'+u,'role':r} for u,r in [('admin','admin'),('doc','clinicien'),('reader','lecteur')]]}
    (tmp_path/'secrets.json').write_text(json.dumps(config)); app=create_app(tmp_path,Fake(),limit=30); return TestClient(app,base_url='https://testserver'),tmp_path

def auth(c,u='doc'):
    r=c.post('/v1/auth/login',json={'username':u,'password':'password-'+u}); assert r.status_code==200;return {'Authorization':'Bearer '+r.json()['access_token']}
def payload(**kw):return {'task':'classification','features':{'x':1},**kw}
def test_health(setup):assert setup[0].get('/health').status_code==200
def test_https(setup):assert setup[0].get('http://testserver/health').status_code==400
def test_missing_token(setup):assert setup[0].post('/v1/predict',json=payload()).status_code==401
def test_bad_login(setup):assert setup[0].post('/v1/auth/login',json={'username':'doc','password':'wrong'}).status_code==401
def test_login_role(setup):
    c,_=setup; assert c.get('/v1/auth/me',headers=auth(c)).json()['role']=='clinicien'
def test_bad_key(setup):assert setup[0].post('/v1/predict',json=payload(),headers={'X-API-Key':'admin'}).status_code==401
def test_good_key(setup):assert setup[0].post('/v1/predict',json=payload(),headers={'X-API-Key':'k'*48}).status_code==200
def test_reader_forbidden(setup):
    c,_=setup;assert c.post('/v1/predict',json=payload(),headers=auth(c,'reader')).status_code==403
def test_service_no_patients(setup):assert setup[0].get('/v1/patients',headers={'X-API-Key':'k'*48}).status_code==403
def test_invalid_schema(setup):
    c,_=setup;assert c.post('/v1/predict',json=payload(features={'x':'1'}),headers=auth(c)).status_code==422
def test_extra_field(setup):
    c,_=setup;assert c.post('/v1/predict',json={**payload(),'readmitted':True},headers=auth(c)).status_code==422
def test_patient_history(setup):
    c,_=setup; h=auth(c); p=c.post('/v1/patients',json={'label':'Dossier fictif'},headers=h).json()['id']; assert c.post('/v1/predict',json=payload(patient_id=p),headers=h).status_code==200; assert len(c.get('/v1/patients/'+p,headers=h).json()['predictions'])==1;assert c.get('/v1/dashboard',headers=h).json()['predictions_a_revoir']==1
    assert c.patch('/v1/patients/'+p,json={'label':'Démo'},headers=h).status_code==200

def test_batch_atomic(setup):
    c,_=setup;h=auth(c);p=c.post('/v1/patients',json={'label':'Démo'},headers=h).json()['id'];r=c.post('/v1/predict/batch',json={'items':[payload(patient_id=p),payload(features={'x':99})]},headers=h);assert r.status_code==422;assert c.get('/v1/patients/'+p,headers=h).json()['predictions']==[]
def test_rate_limit(setup):
    c,_=setup
    for i in range(30): assert c.get('/health').status_code==200
    assert c.get('/health').status_code==429

def test_audit_no_secrets(setup):
    c,p=setup;h=auth(c);c.post('/v1/predict',headers=h,json=payload());t=(p/'audit.jsonl').read_text();assert h['Authorization'] not in t and 'password-doc' not in t and '"features"' not in t;assert any(json.loads(l)['status']==200 for l in t.splitlines())
def test_nonexistent_patient(setup):
    c,_=setup;assert c.get('/v1/patients/unknown',headers=auth(c)).status_code==404
def test_invalid_bearer(setup):assert setup[0].get('/v1/auth/me',headers={'Authorization':'Bearer nope'}).status_code==401
def test_discreet_errors(setup):
    c,_=setup;c.app.state.engine.predict=lambda *a:(_ for _ in ()).throw(RuntimeError('SECRET_STACK'));r=c.post('/v1/predict',headers=auth(c),json=payload());assert r.status_code==500 and 'SECRET_STACK' not in r.text
