"""Isolated local Docker/kind exercise. Never operates on other projects or the final test set."""
import os,sys,json,time,subprocess,shutil,hashlib,secrets,ipaddress,base64,statistics,tempfile,concurrent.futures
from pathlib import Path
from datetime import datetime,timezone,timedelta
from importlib.metadata import version
import requests
from cryptography import x509
from cryptography.x509.oid import NameOID
from cryptography.hazmat.primitives import hashes,serialization
from cryptography.hazmat.primitives.asymmetric import rsa
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
SRC=Path(__file__).parent;OUT=ROOT/'artifacts/phase11_deployment';OUT.mkdir(parents=True,exist_ok=True)
RUNTIME=Path(os.environ['LOCALAPPDATA'])/'MediReturn_AI'/'phase11';RUNTIME.mkdir(parents=True,exist_ok=True)
CTX=RUNTIME/'build';CTX.mkdir(exist_ok=True);SEC=RUNTIME/'tls';SEC.mkdir(exist_ok=True)
CLUSTER='medireturn-demo';NS='medireturn-demo';CONTEXT='kind-'+CLUSTER;IMAGE='medireturn-prediction-local';CNAME='medireturn-phase11-check';NAME='medireturn-api';K=['kubectl','--context',CONTEXT,'-n',NS]

def save(name,data): (OUT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def run(args,check=True,input=None,quiet=False,timeout=1200):
    if not quiet: print('RUN:',' '.join(str(a) for a in args),flush=True)
    p=subprocess.run([str(a) for a in args],input=input,text=True,encoding='utf-8',errors='replace',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=timeout)
    if not quiet and p.stdout:print(p.stdout,flush=True)
    if check and p.returncode:raise RuntimeError(f'Command failed ({p.returncode}): {args[0]}\n{p.stdout[-3000:]}')
    return p

def configure():
    if not all((SEC/n).exists() for n in ['api-key','cert.pem','key.pem']):
        key=rsa.generate_private_key(public_exponent=65537,key_size=2048);name=x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,'medireturn-api')]);now=datetime.now(timezone.utc)
        cert=x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key()).serial_number(x509.random_serial_number()).not_valid_before(now-timedelta(days=1)).not_valid_after(now+timedelta(days=90)).add_extension(x509.SubjectAlternativeName([x509.DNSName(NAME),x509.DNSName('localhost'),x509.IPAddress(ipaddress.ip_address('127.0.0.1'))]),False).add_extension(x509.BasicConstraints(ca=False,path_length=None),True).sign(key,hashes.SHA256())
        (SEC/'key.pem').write_bytes(key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.TraditionalOpenSSL,serialization.NoEncryption()));(SEC/'cert.pem').write_bytes(cert.public_bytes(serialization.Encoding.PEM));(SEC/'api-key').write_text(secrets.token_urlsafe(48),encoding='ascii')

def prepare():
    from medireturn_api.inference import ReferenceEngine
    engine=ReferenceEngine();b=CTX/'bundle';b.mkdir(exist_ok=True);hashes={}
    for task,source in [('classification',ROOT/engine.sel['classification']['model_path']),('regression',ROOT/engine.sel['regression']['model_path']),('sigmoid',ROOT/'models/phase06/readmission_sigmoid.joblib')]:
        target=b/(task+'.joblib');shutil.copyfile(source,target);hashes[task]=hashlib.sha256(target.read_bytes()).hexdigest()
    data={'features':engine.features,'schemas':engine.schemas,'examples':engine.examples,'cal':engine.cal,'unc':engine.unc,'sha256':hashes}
    (b/'bundle.json').write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf-8');save('bundle_manifest.json',{'sha256':hashes,'final_test_used':False,'clinical_validation':False,'contains_training_rows':False})
    for name in ['Dockerfile','.dockerignore','service.py','client.py']:shutil.copyfile(SRC/name,CTX/name)
    shutil.copyfile(ROOT/'medireturn_api/inference.py',CTX/'inference.py')
    packages=['fastapi','uvicorn','pydantic','numpy','pandas','scipy','scikit-learn','joblib','threadpoolctl','lightgbm','requests']
    (CTX/'requirements.txt').write_text('\n'.join(f'{p}=={version(p)}' for p in packages)+'\n',encoding='ascii');shutil.copyfile(CTX/'requirements.txt',SRC/'requirements.txt');shutil.copyfile(CTX/'inference.py',SRC/'inference.py')
    expected={k:engine.predict(k,v) for k,v in engine.examples.items()};return data,expected

def compare(a,b):
    assert a.keys()==b.keys(),(a,b)
    for k,v in a.items():
        if isinstance(v,float):assert abs(v-b[k])<1e-7,(k,v,b[k])
        elif isinstance(v,list):assert len(v)==len(b[k]) and all(abs(x-y)<1e-7 for x,y in zip(v,b[k])),(k,v,b[k])
        else:assert v==b[k],(k,v,b[k])

def build(tag):
    t=time.monotonic();run(['docker','build','-t',tag,CTX]);return round(time.monotonic()-t,2)
def stop_docker():
    p=run(['docker','inspect',CNAME,'--format','{{index .Config.Labels "medireturn.phase"}}'],False,quiet=True)
    if p.returncode==0:
        if p.stdout.strip()!='11':raise RuntimeError('Container name collision; refusing removal')
        run(['docker','rm','-f',CNAME])
def docker_test(data,expected,workers=1):
    stop_docker();cmd=['docker','run','-d','--name',CNAME,'--label','medireturn.phase=11','--read-only','--tmpfs','/tmp:rw,noexec,nosuid,size=64m','--cap-drop','ALL','--security-opt','no-new-privileges','-p','127.0.0.1::8000','--mount',f'type=bind,source={SEC},target=/run/medireturn,readonly',IMAGE+':1.0']
    if workers!=1:cmd+=['python','-m','uvicorn','service:create_app','--factory','--host','0.0.0.0','--port','8000','--ssl-keyfile','/run/medireturn/key.pem','--ssl-certfile','/run/medireturn/cert.pem','--no-access-log','--workers',str(workers)]
    run(cmd);port=run(['docker','port',CNAME,'8000/tcp'],quiet=True).stdout.strip().split(':')[-1];url='https://127.0.0.1:'+port;cert=str(SEC/'cert.pem');h={'X-API-Key':(SEC/'api-key').read_text().strip()}
    for _ in range(120):
        try:
            if requests.get(url+'/health',verify=cert,timeout=2).ok:break
        except requests.RequestException:pass
        time.sleep(1)
    else:
        run(['docker','logs',CNAME],False);raise RuntimeError('Container startup failed')
    def predict(task,headers=h,features=None):return requests.post(url+'/v1/predict',json={'task':task,'features':data['examples'][task] if features is None else features},headers=headers,verify=cert,timeout=30)
    assert predict('classification',{}).status_code==401;assert predict('classification',{'X-API-Key':'invalid'}).status_code==401;assert predict('classification',features={}).status_code==422
    results={}
    for task in expected:
        d=predict(task).json()['resultat'];compare(d,expected[task]);results[task]=d
    t=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:res=list(pool.map(lambda _:predict('classification'),range(24)))
    assert all(r.ok for r in res);bench={'requests':len(res),'seconds':round(time.monotonic()-t,3),'workers_observed':sorted({r.json()['worker'] for r in res})};bench['requests_per_second']=round(24/max(bench['seconds'],.001),2)
    uid=run(['docker','exec',CNAME,'id','-u'],quiet=True).stdout.strip();assert uid=='10001'
    assert run(['docker','exec',CNAME,'python','-c',"open('/app/write-check','w').write('test')"],False,quiet=True).returncode!=0
    logs=run(['docker','logs',CNAME],quiet=True).stdout;assert h['X-API-Key'] not in logs; (OUT/f'docker_workers_{workers}.log').write_text(logs,encoding='utf-8')
    return {'parity':True,'results':results,'tls_verified':True,'unauthorized_rejected':True,'invalid_input_rejected':True,'uid':uid,'read_only_verified':True,'benchmark':bench,'rate_limit_scope':'per process, not distributed'}

def apply(obj):run(K+['apply','-f','-'],input=json.dumps(obj),quiet=True)
def kget(*args):return json.loads(run(K+['get',*args,'-o','json'],quiet=True).stdout)
def ready():run(K+['rollout','status','deployment/'+NAME,'--timeout=240s'])
def client(seconds):return K+['exec','medireturn-client','--','python','/app/client.py',str(seconds)]
def read_client(text,expected):
    result=json.loads(text.strip().splitlines()[-1]);assert result['success']>0,result
    for k,v in result['results'].items():compare(v,expected[k])
    return result

def during(seconds,action,expected):
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(run,client(seconds),True,None,True,seconds+120);time.sleep(5);action();return read_client(future.result().stdout,expected)

def k8s(data,expected):
    names=run(['kind','get','clusters'],quiet=True).stdout.splitlines()
    if CLUSTER not in names:run(['kind','create','cluster','--name',CLUSTER,'--wait','180s'])
    for tag in ['1.0','2.0','2.1']:run(['kind','load','docker-image',IMAGE+':'+tag,'--name',CLUSTER])
    apply({'apiVersion':'v1','kind':'Namespace','metadata':{'name':NS}})
    apply({'apiVersion':'v1','kind':'Secret','metadata':{'name':'medireturn-runtime','namespace':NS},'type':'Opaque','data':{n:base64.b64encode((SEC/n).read_bytes()).decode() for n in ['api-key','cert.pem','key.pem']}})
    labels={'app':NAME};mounts=[{'name':'runtime','mountPath':'/run/medireturn','readOnly':True},{'name':'tmp','mountPath':'/tmp'}];volumes=[{'name':'runtime','secret':{'secretName':'medireturn-runtime','defaultMode':292}},{'name':'tmp','emptyDir':{'sizeLimit':'64Mi'}}];security={'runAsNonRoot':True,'runAsUser':10001,'runAsGroup':10001,'readOnlyRootFilesystem':True,'allowPrivilegeEscalation':False,'capabilities':{'drop':['ALL']},'seccompProfile':{'type':'RuntimeDefault'}}
    probe={'httpGet':{'path':'/health','port':8000,'scheme':'HTTPS'},'periodSeconds':2,'timeoutSeconds':2,'failureThreshold':3}
    container={'name':'api','image':IMAGE+':1.0','imagePullPolicy':'Never','ports':[{'containerPort':8000}],'securityContext':security,'volumeMounts':mounts,'readinessProbe':probe,'livenessProbe':probe,'startupProbe':{**probe,'failureThreshold':60},'lifecycle':{'preStop':{'exec':{'command':['python','-c','import time;time.sleep(5)']}}},'resources':{'requests':{'memory':'160Mi','cpu':'100m'},'limits':{'memory':'768Mi','cpu':'2'}}}
    deployment={'apiVersion':'apps/v1','kind':'Deployment','metadata':{'name':NAME,'namespace':NS},'spec':{'replicas':2,'selector':{'matchLabels':labels},'strategy':{'type':'RollingUpdate','rollingUpdate':{'maxUnavailable':0,'maxSurge':1}},'template':{'metadata':{'labels':labels},'spec':{'terminationGracePeriodSeconds':25,'automountServiceAccountToken':False,'containers':[container],'volumes':volumes}}}}
    svc={'apiVersion':'v1','kind':'Service','metadata':{'name':NAME,'namespace':NS},'spec':{'selector':labels,'ports':[{'port':8000,'targetPort':8000}]}}
    for obj,file in [(deployment,'deployment.json'),(svc,'service.json')]: (SRC/file).write_text(json.dumps(obj,indent=2),encoding='utf-8');apply(obj)
    ready();run(K+['delete','pod','medireturn-client','--ignore-not-found=true','--wait=true']);apply({'apiVersion':'v1','kind':'Pod','metadata':{'name':'medireturn-client','namespace':NS},'spec':{'automountServiceAccountToken':False,'restartPolicy':'Never','containers':[{'name':'client','image':IMAGE+':1.0','imagePullPolicy':'Never','command':['python','-c','import time;time.sleep(86400)'],'securityContext':security,'volumeMounts':mounts}],'volumes':volumes}});run(K+['wait','--for=condition=Ready','pod/medireturn-client','--timeout=120s'])
    initial=read_client(run(client(20),quiet=True).stdout,expected);save('k8s_initial.json',initial)
    run(K+['scale','deployment/'+NAME,'--replicas=4']);ready();scaled=read_client(run(client(25),quiet=True).stdout,expected);save('k8s_scaled.json',scaled)
    before=kget('pods','-l','app='+NAME);save('pods_before_delete.json',before);victim=before['items'][0]['metadata']['name'];run(K+['delete','pod',victim]);ready();after=kget('pods','-l','app='+NAME);save('pods_after_delete.json',after);assert victim not in [p['metadata']['name'] for p in after['items']];assert len([p for p in after['items'] if not p['metadata'].get('deletionTimestamp')])==4
    run(K+['scale','deployment/'+NAME,'--replicas=2']);ready()
    def update():run(K+['set','image','deployment/'+NAME,'api='+IMAGE+':2.0']);ready()
    rolling=during(70,update,expected);save('rolling_update.json',rolling)
    def bad():
        run(K+['set','image','deployment/'+NAME,'api='+IMAGE+':2.1']);p=run(K+['rollout','status','deployment/'+NAME,'--timeout=35s'],False);assert p.returncode!=0,'Broken image unexpectedly became ready';save('broken_pods.json',kget('pods','-l','app='+NAME));run(K+['rollout','undo','deployment/'+NAME]);ready()
    failed=during(75,bad,expected);save('broken_rollout_client.json',failed)
    final=read_client(run(client(12),quiet=True).stdout,expected);save('k8s_final.json',final);assert set(final['versions'])=={'2.0'}
    evidence={'parity':True,'initial_pods_observed':len(initial['pods']),'scaled_pods_observed':len(scaled['pods']),'self_healing':True,'rolling_update_errors':len(rolling['errors']),'rolling_versions':rolling['versions'],'broken_version_errors':len(failed['errors']),'rollback_verified':True,'final_version':'2.0','context':CONTEXT,'namespace':NS};save('k8s_summary.json',evidence);return evidence

def main():
    run(['docker','info','--format','{{.ServerVersion}}']);configure();data,expected=prepare();save('native_predictions.json',expected)
    first=build(IMAGE+':1.0');cached=build(IMAGE+':1.0');save('build_cache.json',{'first_seconds':first,'cached_seconds':cached,'first_may_use_existing_cache':True})
    try:
        one=docker_test(data,expected,1);save('docker_single_worker.json',one);two=docker_test(data,expected,2);save('docker_two_workers.json',two)
    finally:stop_docker()
    # Save/load only this image. No registry or external push.
    tar=RUNTIME/'transport.tar';run(['docker','save','-o',tar,IMAGE+':1.0']);before=run(['docker','image','inspect',IMAGE+':1.0','--format','{{.Id}}'],quiet=True).stdout.strip();run(['docker','load','-i',tar]);after=run(['docker','image','inspect',IMAGE+':1.0','--format','{{.Id}}'],quiet=True).stdout.strip();assert before==after;save('image_transport.json',{'image_id_unchanged':True,'bytes':tar.stat().st_size});tar.unlink()
    for tag,env in [('2.0','MR_VERSION=2.0'),('2.1','MR_VERSION=2.1 MR_BROKEN=1')]:run(['docker','build','-t',IMAGE+':'+tag,'-f','-',CTX],input=f'FROM {IMAGE}:1.0\nENV {env}\n')
    k=k8s(data,expected);print(json.dumps({'docker':one,'kubernetes':k,'final_test_used':False,'clinical_validation':False},indent=2));print('PHASE 11 LIVE DEPLOYMENT VERIFIED; no Git actions')
if __name__=='__main__':main()
