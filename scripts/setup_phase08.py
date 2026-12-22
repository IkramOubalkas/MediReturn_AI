"""Generate local-only TLS and credentials, run actual reference-model smoke tests."""
import os,sys,json,secrets,subprocess,socket,time,ipaddress,statistics
from pathlib import Path
from datetime import datetime,timezone,timedelta
import requests,psutil
from cryptography import x509
from cryptography.x509.oid import NameOID
from cryptography.hazmat.primitives import hashes,serialization
from cryptography.hazmat.primitives.asymmetric import rsa
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
RUNTIME=Path(os.environ.get('LOCALAPPDATA',str(ROOT/'.runtime')))/'MediReturn_AI'/'phase08';OUT=ROOT/'artifacts/phase08_api'
RUNTIME.mkdir(parents=True,exist_ok=True); OUT.mkdir(parents=True,exist_ok=True)

def save(p,value):p.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def configure():
    p=RUNTIME/'secrets.json'
    if not p.exists():
        config={'jwt_secret':secrets.token_urlsafe(48),'api_key':secrets.token_urlsafe(48),'users':[{'username':u,'password':secrets.token_urlsafe(18),'role':r} for u,r in [('admin','admin'),('clinicien','clinicien'),('lecteur','lecteur')]]}
        save(p,config)
        if os.name!='nt':p.chmod(0o600)
    config=json.loads(p.read_text(encoding='utf-8'))
    key=RUNTIME/'server-key.pem'; cert=RUNTIME/'server-cert.pem'
    if not key.exists() or not cert.exists():
        private=rsa.generate_private_key(public_exponent=65537,key_size=2048); name=x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,'localhost')]);now=datetime.now(timezone.utc)
        crt=x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(private.public_key()).serial_number(x509.random_serial_number()).not_valid_before(now-timedelta(days=1)).not_valid_after(now+timedelta(days=180)).add_extension(x509.SubjectAlternativeName([x509.DNSName('localhost'),x509.IPAddress(ipaddress.ip_address('127.0.0.1'))]),critical=False).add_extension(x509.BasicConstraints(ca=False,path_length=None),critical=True).sign(private,hashes.SHA256())
        key.write_bytes(private.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.TraditionalOpenSSL,serialization.NoEncryption()));cert.write_bytes(crt.public_bytes(serialization.Encoding.PEM))
        if os.name!='nt':key.chmod(0o600)
    return config,key,cert

def stop():
    p=RUNTIME/'service.json'
    if not p.exists():return
    state=json.loads(p.read_text());
    try:
        proc=psutil.Process(state['pid'])
        if abs(proc.create_time()-state['created'])<.5:
            proc.terminate()
            try:proc.wait(8)
            except psutil.TimeoutExpired:proc.kill();proc.wait(5)
    except psutil.NoSuchProcess:pass
    p.unlink(missing_ok=True)
def free_port():
    with socket.socket() as s:
        try:s.bind(('127.0.0.1',8443))
        except OSError:s.bind(('127.0.0.1',0))
        return s.getsockname()[1]
def main():
    from medireturn_api.inference import ReferenceEngine
    from flask import Flask,request,jsonify
    from fastapi.testclient import TestClient
    from medireturn_api.app import create_app
    config,key,cert=configure();stop();engine=ReferenceEngine()
    # In-process comparison against the same reference engine, without exposing a vulnerable listener.
    flask=Flask('comparison');flask.logger.disabled=True
    @flask.post('/predict')
    def predict():
        body=request.get_json();return jsonify(engine.predict(body['task'],body['features']))
    sample={'task':'classification','features':engine.examples['classification']};bad={'task':'classification','features':{}}
    fc=flask.test_client(); tc=TestClient(create_app(RUNTIME,engine),base_url='https://testserver');h={'X-API-Key':config['api_key']}
    validf=fc.post('/predict',json=sample);valida=tc.post('/v1/predict',json=sample,headers=h);invalidf=fc.post('/predict',json=bad);invalida=tc.post('/v1/predict',json=bad,headers=h)
    assert validf.status_code==valida.status_code==200 and invalidf.status_code==500 and invalida.status_code==422
    assert abs(validf.json['probabilite']-valida.json()['resultat']['probabilite'])<1e-12
    times=[]
    for _ in range(5):t=time.perf_counter();engine.predict('classification',sample['features']);times.append((time.perf_counter()-t)*1000)
    import joblib
    from scipy.special import logit
    import pandas as pd,numpy as np
    from threadpoolctl import threadpool_limits
    times_reload=[];path=ROOT/engine.sel['classification']['model_path']
    for _ in range(3):
        t=time.perf_counter()
        with threadpool_limits(2):
            m=joblib.load(path);raw=m.predict_proba(pd.DataFrame([sample['features']],columns=engine.features['classification']))[:,1];engine.sigmoid.predict_proba(logit(np.clip(raw,1e-7,1-1e-7)).reshape(-1,1))
        times_reload.append((time.perf_counter()-t)*1000)
    save(OUT/'framework_comparison.json',{'flask_valid':200,'fastapi_valid':200,'flask_invalid':500,'fastapi_invalid':422,'parity':True,'cached_median_ms':statistics.median(times),'reload_median_ms':statistics.median(times_reload),'benchmark':'local illustrative; same inputs, no external network','final_test_used':False})
    port=free_port();url=f'https://127.0.0.1:{port}';env=os.environ.copy();env.update(MEDIRETURN_API_RUNTIME=str(RUNTIME),PYTHONUTF8='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    with (RUNTIME/'uvicorn.log').open('ab') as log:
        proc=subprocess.Popen([sys.executable,'-m','uvicorn','medireturn_api.app:production_app','--factory','--host','127.0.0.1','--port',str(port),'--ssl-keyfile',str(key),'--ssl-certfile',str(cert),'--no-access-log'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0)
    save(RUNTIME/'service.json',{'pid':proc.pid,'created':psutil.Process(proc.pid).create_time(),'url':url})
    s=requests.Session();s.verify=str(cert)
    for _ in range(120):
        if proc.poll() is not None:raise RuntimeError(f'API stopped; read {RUNTIME}/uvicorn.log')
        try:
            if s.get(url+'/health',timeout=2).ok:break
        except requests.RequestException:pass
        time.sleep(1)
    else:raise RuntimeError('API not ready')
    def call(method,path,code,**kw):
        r=s.request(method,url+path,timeout=30,**kw);assert r.status_code==code,(path,r.status_code,r.text[:400]);return r.json()
    checks={}
    call('POST','/v1/predict',401,json=sample);checks['missing_key_rejected']=True
    call('POST','/v1/predict',401,json=sample,headers={'X-API-Key':'admin'});checks['invalid_key_rejected']=True
    for task in engine.schemas:
        sample={'task':task,'features':engine.examples[task]}; actual=call('POST','/v1/predict',200,json=sample,headers=h)['resultat']; expected=engine.predict(task,sample['features'])
        assert actual.keys()==expected.keys()
        for name,v in expected.items():
            if type(v) is float or isinstance(v,list): np.testing.assert_allclose(actual[name],v,rtol=1e-10,atol=1e-12)
            else: assert actual[name]==v
        checks[task+'_reference_parity']=True
    call('POST','/v1/predict',422,json={'task':'classification','features':{}},headers=h);checks['invalid_input_rejected']=True
    u=next(u for u in config['users'] if u['role']=='clinicien'); token=call('POST','/v1/auth/login',200,json={'username':u['username'],'password':u['password']})['access_token']; auth={'Authorization':'Bearer '+token}
    call('GET','/v1/auth/me',200,headers=auth);checks['jwt']=True
    u=next(u for u in config['users'] if u['role']=='lecteur');t=call('POST','/v1/auth/login',200,json={'username':u['username'],'password':u['password']})['access_token'];call('POST','/v1/patients',403,json={'label':'test'},headers={'Authorization':'Bearer '+t});checks['rbac']=True
    # Live API database check on a clearly labelled synthetic dossier, idempotent across reruns.
    pts=call('GET','/v1/patients',200,headers=auth);p=next((v for v in pts if v['label']=='DÉMO — vérification API (fictif)'),None)
    if p is None:p=call('POST','/v1/patients',201,json={'label':'DÉMO — vérification API (fictif)'},headers=auth)
    hist=call('GET','/v1/patients/'+p['id'],200,headers=auth)
    for task in engine.schemas:
        if not any(v['task']==task for v in hist['predictions']):call('POST','/v1/predict',200,json={'task':task,'features':engine.examples[task],'patient_id':p['id']},headers=auth)
    hist=call('GET','/v1/patients/'+p['id'],200,headers=auth);assert {v['task'] for v in hist['predictions']}==set(engine.schemas);checks['database_history']=True
    call('POST','/v1/predict/batch',200,json={'items':[{'task':k,'features':engine.examples[k]} for k in engine.schemas]},headers=auth);checks['batch']=True
    checks['tls_certificate_verified']=True
    try:requests.get(url.replace('https:','http:')+'/health',timeout=3).raise_for_status();raise AssertionError('Plain HTTP accepted')
    except requests.RequestException:checks['plaintext_http_rejected']=True
    audit=(RUNTIME/'audit.jsonl').read_text(encoding='utf-8');assert config['api_key'] not in audit and config['jwt_secret'] not in audit and token not in audit;checks['audit_no_secrets']=True
    save(OUT/'api_verification.json',{'checks':checks,'model_hashes':engine.hashes,'final_test_used':False,'clinical_validation':False,'url':url,'tests_scope':'local single-process HTTPS; distributed rate limit and container checks deferred'})
    save(OUT/'endpoints.json',{'api':url,'docs':url+'/docs','certificate':str(cert),'runtime':str(RUNTIME),'local_only':True})
    status=ROOT/'PROJECT_STATUS.md'
    if status.exists():
        text=status.read_text(encoding='utf-8-sig'); marker='## Phase 8 - API locale HTTPS verifiee'
        if marker not in text: status.write_text(text.rstrip()+'\n\n'+marker+'\n\n- Phase 7 : orchestration, rejet, reprise et rollback verifies.\n- API locale, reference figee, JWT, RBAC, SQLite, HTTPS, audit et tests.\n- Comparaison Flask/FastAPI et chargement unique verifies.\n- Non valide cliniquement ; test final reserve.\n- Git et GitHub en pause. KNIME exclu.\n- Conteneur non-root, comparaison multi-processus et controles Orange supplementaires a finaliser.\n',encoding='utf-8')
    print(json.dumps(checks,indent=2));print('API:',url+'/docs');print('Identifiants locaux (ne pas partager):',RUNTIME/'secrets.json');print('PHASE 8 BACKEND LIVE VERIFIED')
if __name__=='__main__':
    if '--stop' in sys.argv:stop()
    else:main()
