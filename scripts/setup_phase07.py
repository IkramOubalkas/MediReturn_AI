"""Start isolated local demo services, execute live checks, retain logs. No Git actions."""
import json, os, sys, subprocess, socket, time, shutil, argparse
from pathlib import Path
from datetime import datetime,timezone
import requests, psutil
ROOT=Path(__file__).resolve().parents[1]; os.chdir(ROOT)
OUT=ROOT/'artifacts/phase07_monitoring'; OUT.mkdir(parents=True,exist_ok=True)
RUNTIME=Path(os.environ.get('LOCALAPPDATA',str(ROOT/'.runtime')))/'MediReturn_AI'/'phase07';RUNTIME.mkdir(parents=True,exist_ok=True)
STATE=RUNTIME/'services.json'; LOG=OUT/'service_events.jsonl'
PY=sys.executable; PREFECT=str(Path(PY).with_name('prefect.exe' if os.name=='nt' else 'prefect'))
from scripts.phase07_nodered import make_flows

def save(p,v): p.write_text(json.dumps(v,indent=2,default=str),encoding='utf-8')
def tracked(): return json.loads(STATE.read_text(encoding='utf-8')) if STATE.exists() else {}
def stop_one(label):
    state=tracked(); item=state.get(label)
    if not item:return
    try:
        p=psutil.Process(item['pid'])
        if abs(p.create_time()-item['created'])<.5:
            children=p.children(recursive=True)
            for c in children[::-1]:
                try:c.terminate()
                except psutil.Error:pass
            p.terminate();_,alive=psutil.wait_procs(children+[p],timeout=5)
            for c in alive:
                try:c.kill()
                except psutil.Error:pass
    except psutil.Error: pass
    state.pop(label,None);save(STATE,state)
def stop_all():
    for name in ('node-red','worker','probe','prefect'):stop_one(name)
def port(preferred):
    with socket.socket() as s:
        try:s.bind(('127.0.0.1',preferred))
        except OSError:s.bind(('127.0.0.1',0))
        return s.getsockname()[1]
def spawn(label,cmd,env):
    log=RUNTIME/(label+'.log')
    with log.open('ab') as f:
        p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0))
    state=tracked();state[label]={'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)};save(STATE,state)
    return p
def run(cmd,env):
    print('RUN:', ' '.join(map(str,cmd)),flush=True);subprocess.run(cmd,cwd=ROOT,env=env,check=True,stdin=subprocess.DEVNULL)
def wait_http(url,p=None,timeout=120):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if p and p.poll() is not None:raise RuntimeError(f'Process exited ({p.returncode}) for {url}; inspect {RUNTIME}')
        try:
            r=requests.get(url,timeout=3)
            if r.ok:return r
        except requests.RequestException:pass
        time.sleep(2)
    raise RuntimeError(f'HTTP service not ready: {url}; inspect {RUNTIME}')
def post(url,payload):
    r=requests.post(url,json=payload,timeout=45);r.raise_for_status();return r.json()
def wait_run(api,id,timeout=900):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        r=requests.get(f'{api}/flow_runs/{id}',timeout=15);r.raise_for_status();j=r.json();state=j['state_type']
        if state in ('COMPLETED','FAILED','CRASHED','CANCELLED'):
            return {'id':id,'state':state,'message':(j.get('state') or {}).get('message')}
        time.sleep(3)
    raise RuntimeError(f'Run timed out: {id}')
def wait_event(event,start,timeout=45):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if LOG.exists():
            for line in LOG.read_text(encoding='utf-8').splitlines()[start:]:
                try:j=json.loads(line)
                except ValueError:continue
                if j.get('event')==event:return j
        time.sleep(1)
    raise RuntimeError(f'Node-RED did not log {event}')
def lines():return len(LOG.read_text(encoding='utf-8').splitlines()) if LOG.exists() else 0

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stop',action='store_true');parser.add_argument('--services-only',action='store_true');a=parser.parse_args()
    stop_all()
    if a.stop: print('Phase 7 services stopped.');return
    pport,nport,sport=port(4200),port(1880),port(8101)
    api=f'http://127.0.0.1:{pport}/api'; node=f'http://127.0.0.1:{nport}'; probe=f'http://127.0.0.1:{sport}'
    env=os.environ.copy();env.update(PREFECT_HOME=str(RUNTIME/'prefect_home'),PREFECT_API_URL=api,PREFECT_SERVER_ANALYTICS_ENABLED='false',PREFECT_API_ENABLE_HTTP2='false',PREFECT_UI_URL=f'http://127.0.0.1:{pport}',PYTHONPATH=str(ROOT)+os.pathsep+env.get('PYTHONPATH',''),PYTHONUTF8='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
    env.pop('PREFECT_API_KEY',None)
    server=spawn('prefect',[PREFECT,'server','start','--host','127.0.0.1','--port',str(pport)],env)
    wait_http(api+'/health',server)
    pool='medireturn-local'
    r=requests.get(f'{api}/work_pools/{pool}',timeout=10)
    if r.status_code==404:run([PREFECT,'work-pool','create','--type','process',pool],env)
    else:r.raise_for_status()
    run([PREFECT,'--no-prompt','deploy','scripts/flow_phase07.py:reentrainement','--name','hebdomadaire','--pool',pool,'--cron','0 6 * * 1','--timezone','Africa/Casablanca','--job-variable','working_dir='+str(ROOT)],env)
    dep=requests.get(api+'/deployments/name/medireturn-reentrainement/hebdomadaire',timeout=15);dep.raise_for_status();dep=dep.json();did=dep['id']
    worker=spawn('worker',[PREFECT,'worker','start','--pool',pool,'--limit','1'],env)
    probe_cmd=[PY,'-m','scripts.phase07_probe',str(sport)]
    p=spawn('probe',probe_cmd,env); probe_payload=wait_http(probe+'/probe',p).json()
    userdir=RUNTIME/'nodered';userdir.mkdir(exist_ok=True)
    flow=make_flows(api,did,probe,LOG)
    save(ROOT/'nodered'/'flows.json',flow);save(userdir/'flows.json',flow)
    settings=userdir/'settings.js';settings.write_text("module.exports={uiHost:'127.0.0.1',flowFile:'flows.json',disableEditor:false,editorTheme:{projects:{enabled:false}},logging:{console:{level:'info',metrics:false,audit:false}}};\n",encoding='utf-8')
    nr=RUNTIME/'npm'/'node_modules'/'node-red'/'red.js'
    if not nr.is_file():raise RuntimeError(f'Node-RED installation missing: {nr}')
    start_initial=lines();nodeproc=spawn('node-red',[shutil.which('node') or 'node',str(nr),'--userDir',str(userdir),'--settings',str(settings),'--port',str(nport)],env);wait_http(node,nodeproc)
    endpoints={'prefect':f'http://127.0.0.1:{pport}','node_red':node,'model_probe':probe+'/probe','deployment_id':did,'schedule':'Monday 06:00 Africa/Casablanca','runtime_logs':str(RUNTIME),'local_only':True,'clinical_validation':False}
    save(OUT/'endpoints.json',endpoints);print(json.dumps(endpoints,indent=2),flush=True)
    if a.services_only:return
    first=wait_event('high_risk_review' if probe_payload['high_risk'] else 'no_high_risk_flag',start_initial)
    start=lines();stop_one('probe');failure=wait_event('service_unavailable',start)
    start=lines();p=spawn('probe',probe_cmd,env);wait_http(probe+'/probe',p);recovery=wait_event('high_risk_review' if probe_payload['high_risk'] else 'no_high_risk_flag',start)
    save(OUT/'outage_verification.json',{'before':first,'outage':failure,'recovered':recovery})
    results={}
    # Node-RED triggers a run automatically from a deliberately shifted batch.
    shift=post(node+'/medireturn/drift-demo',{});results['drift_node_red']=wait_run(api,shift['id']);save(OUT/'run_verification.json',results)
    for scenario in ('degraded','leakage'):
        j=post(f'{api}/deployments/{did}/create_flow_run',{'parameters':{'scenario':scenario}})
        results[scenario]=wait_run(api,j['id']);save(OUT/'run_verification.json',results)
    for k,v in results.items():
        folder=OUT/v['id']; candidate=folder/'candidate.json'; notification=folder/'notification.json'; integrity=folder/'reference_integrity.json'
        if not (candidate.is_file() and notification.is_file() and integrity.is_file()):raise RuntimeError(f'Incomplete actual run evidence: {k}: {v}')
        v['notification']=json.loads(notification.read_text(encoding='utf-8'));v['reference_integrity']=json.loads(integrity.read_text(encoding='utf-8'))
        if not v['reference_integrity']['unchanged']:raise RuntimeError('Reference integrity check failed')
    save(OUT/'run_verification.json',results)
    for key,word in [('degraded','Average Precision'),('leakage','Forbidden features')]:
        assert results[key]['state']=='FAILED' and word in results[key]['notification']['detail'],results[key]
    # The real candidate can fail the strict gate; do not fabricate a successful run.
    run([PY,'-m','scripts.phase07_rollback'],env)
    print(json.dumps(results,indent=2),flush=True)
    print('LIVE MONITORING VERIFIED; candidate state:',results['drift_node_red']['state'],flush=True)
    print('Services remain local and running. Use setup_phase07 --stop to stop only these services.',flush=True)
if __name__=='__main__':main()
