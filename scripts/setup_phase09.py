"""Start the compiled French frontend on loopback HTTPS and verify its real API proxy."""
from pathlib import Path
import json,os,sys,time,socket,subprocess,shutil,webbrowser
import requests,psutil
ROOT=Path(__file__).resolve().parents[1]; WEB=ROOT/'frontend'; OUT=ROOT/'artifacts/phase09_website'; OUT.mkdir(parents=True,exist_ok=True)
RUNTIME=Path(os.environ.get('LOCALAPPDATA',str(ROOT/'.runtime')))/'MediReturn_AI'/'phase09'; RUNTIME.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
def stop():
    p=RUNTIME/'service.json'
    if not p.exists():return
    d=read(p)
    try:
        proc=psutil.Process(d['pid'])
        if abs(proc.create_time()-d['created'])<.5:
            proc.terminate()
            try:proc.wait(5)
            except psutil.TimeoutExpired:proc.kill();proc.wait(5)
    except psutil.NoSuchProcess:pass
    p.unlink(missing_ok=True)
def free_port():
    with socket.socket() as s:
        try:s.bind(('127.0.0.1',5173))
        except OSError:s.bind(('127.0.0.1',0))
        return s.getsockname()[1]
def main():
    ep=read(ROOT/'artifacts/phase08_api/endpoints.json'); cert=ep['certificate']; cfg=read(Path(ep['runtime'])/'secrets.json'); api=ep['api'];
    try:requests.get(api+'/health',verify=cert,timeout=4).raise_for_status()
    except requests.RequestException as e:raise RuntimeError('API HTTPS indisponible. Relancer python -m scripts.setup_phase08, puis relancer cette étape.') from e
    assert (WEB/'dist/index.html').exists(),'Build frontend manquant.'
    stop(); port=free_port(); url=f'https://127.0.0.1:{port}'; env=os.environ.copy();env['MEDIRETURN_WEB_PORT']=str(port)
    node=shutil.which('node');assert node,'Node.js introuvable.'
    with (RUNTIME/'frontend.log').open('ab') as log:
        proc=subprocess.Popen([node,str(WEB/'node_modules/vite/bin/vite.js'),'preview','--host','127.0.0.1','--port',str(port),'--strictPort'],cwd=WEB,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0)
    save(RUNTIME/'service.json',{'pid':proc.pid,'created':psutil.Process(proc.pid).create_time(),'url':url})
    s=requests.Session();s.verify=cert
    for _ in range(60):
        if proc.poll() is not None:raise RuntimeError(f'Serveur web arrêté. Consulter {RUNTIME}/frontend.log')
        try:
            if s.get(url+'/',timeout=3).ok:break
        except requests.RequestException:pass
        time.sleep(1)
    else:raise RuntimeError('Serveur web non disponible')
    def req(method,path,code,**kw):
        r=s.request(method,url+path,timeout=45,**kw);assert r.status_code==code,(path,r.status_code);return r
    html=req('GET','/',200).text; assert 'MediReturn AI' in html and 'lang="fr"' in html
    import re
    assets=re.findall(r'(?:src|href)="(/assets/[^"\s]+)"',html);assert assets,'Assets compilés introuvables.'
    for asset in assets:req('GET',asset,200)
    assert req('GET','/health',200).json()['statut']=='ok'
    req('GET','/v1/patients',401)
    req('POST','/demo/session',403,headers={'Origin':'https://example.org','X-MediReturn-Demo':'1'})
    demo=req('POST','/demo/session',200,headers={'Origin':url,'X-MediReturn-Demo':'1'}).json()
    assert demo['role']=='clinicien'
    assert req('GET','/v1/auth/me',200,headers={'Authorization':'Bearer '+demo['access_token']}).json()['role']=='clinicien'
    print('DEMO SESSION VERIFIED - NO LOGIN SCREEN')
    u=next(u for u in cfg['users'] if u['role']=='clinicien'); token=req('POST','/v1/auth/login',200,json={'username':u['username'],'password':u['password']}).json()['access_token']; auth={'Authorization':'Bearer '+token}
    assert req('GET','/v1/auth/me',200,headers=auth).json()['role']=='clinicien'
    pts=req('GET','/v1/patients',200,headers=auth).json(); assert isinstance(pts,list)
    if pts:req('GET','/v1/patients/'+pts[0]['id'],200,headers=auth)
    assert 'dossiers' in req('GET','/v1/dashboard',200,headers=auth).json()
    items=[]
    for task in ['classification','regression']:
        schema=req('GET','/v1/schema/'+task,200,headers=auth).json(); assert set(schema['champs'])==set(schema['exemple_fictif'])
        items.append({'task':task,'features':schema['exemple_fictif']})
        res=req('POST','/v1/predict',200,headers=auth,json=items[-1]).json();assert res['prediction_id'] is None and res['resultat']['validation_clinique'] is False
    batch=req('POST','/v1/predict/batch',200,headers=auth,json={'items':items}).json();assert len(batch)==2
    # No credentials or private key content should be embedded in distributable assets.
    for f in (WEB/'dist').rglob('*'):
        if f.is_file():
            data=f.read_bytes()
            for secret in [cfg['jwt_secret'],cfg['api_key'],*(u['password'] for u in cfg['users'])]:assert secret.encode() not in data,f.name
            assert b'BEGIN RSA PRIVATE KEY' not in data and b'BEGIN PRIVATE KEY' not in data
    checks={'compiled_assets':True,'french_html':True,'tls_verified':True,'proxy_health':True,'unauthorized_rejected':True,'jwt_login':True,'patient_list':True,'dashboard':True,'schemas_and_predictions':True,'batch':True,'no_embedded_secrets':True}
    evidence={'website':url,'api':api,'checks':checks,'final_test_used':False,'clinical_validation':False,'scope':'HTTP integration via Vite preview; browser interaction verification pending','phase10_pending':['persistent follow-up plans','local grounded assistant','similar historical profiles','extended explanations']}
    save(OUT/'website_verification.json',evidence);save(OUT/'endpoints.json',{'website':url,'api':api,'local_only':True})
    status=ROOT/'PROJECT_STATUS.md'; marker='## Phase 9 - Interface web et integration HTTPS'
    if status.exists():
        text=status.read_text(encoding='utf-8-sig')
        if marker not in text:status.write_text(text.rstrip()+'\n\n'+marker+'\n\n- Build React TypeScript, sept pages et connexion.\n- Dossiers, historique, tableau de bord, prédictions, CSV, comparaison de profils.\n- Liste de revue limitée aux 50 derniers dossiers.\n- Assistant, tâches de suivi et profils historiques : phase 10.\n- Tests HTTP via proxy HTTPS ; validation visuelle à effectuer.\n- Aucun commit ni push. KNIME exclu.\n',encoding='utf-8')
    print(json.dumps(evidence,indent=2,ensure_ascii=False));print('SITE:',url);print('PHASE 9 WEB BUILD AND HTTPS INTEGRATION VERIFIED');print('Mode démonstration local : accès direct.')
    webbrowser.open(url)
if __name__=='__main__':
    if '--stop' in sys.argv:stop()
    else:main()
