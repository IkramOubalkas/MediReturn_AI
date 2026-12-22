"""Local academic prototype. No real patient data; no autonomous medical decisions."""
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta
from threading import Lock
import hashlib, hmac, secrets, json, os, time, uuid
from pathlib import Path
from typing import Literal, Any
import jwt
from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import create_engine, String, Text, Integer, ForeignKey, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from medireturn_api.inference import ReferenceEngine

DISCLAIMER='Prototype académique, données historiques américaines, non validé cliniquement. Revue humaine obligatoire.'
def now(): return datetime.now(timezone.utc).isoformat()
class Base(DeclarativeBase): pass
class User(Base):
    __tablename__='users'; username:Mapped[str]=mapped_column(String(80),primary_key=True); password:Mapped[str]=mapped_column(Text); role:Mapped[str]=mapped_column(String(20))
class Patient(Base):
    __tablename__='patients'; id:Mapped[str]=mapped_column(String(36),primary_key=True); label:Mapped[str]=mapped_column(String(100)); created_at:Mapped[str]=mapped_column(String(40))
class Prediction(Base):
    __tablename__='predictions'; id:Mapped[str]=mapped_column(String(36),primary_key=True); patient_id:Mapped[str]=mapped_column(ForeignKey('patients.id')); task:Mapped[str]=mapped_column(String(20)); payload:Mapped[str]=mapped_column(Text); result:Mapped[str]=mapped_column(Text); created_at:Mapped[str]=mapped_column(String(40))
class Strict(BaseModel): model_config=ConfigDict(extra='forbid',strict=True)
class Login(Strict): username:str=Field(min_length=1,max_length=80); password:str=Field(min_length=1,max_length=256)
class PatientIn(Strict): label:str=Field(min_length=1,max_length=100)
class Input(Strict): task:Literal['classification','regression']; features:dict[str,Any]; patient_id:str|None=Field(default=None,max_length=36)
class Batch(Strict): items:list[Input]=Field(min_length=1,max_length=50)
class Output(BaseModel): prediction_id:str|None; task:str; resultat:dict[str,Any]; avertissement:str

def password_hash(p):
    salt=secrets.token_bytes(16); return salt.hex()+':'+hashlib.pbkdf2_hmac('sha256',p.encode(),salt,600000).hex()
def verify(p,hashed):
    salt,expected=hashed.split(':'); actual=hashlib.pbkdf2_hmac('sha256',p.encode(),bytes.fromhex(salt),600000).hex(); return hmac.compare_digest(actual,expected)

def create_app(runtime:Path,engine=None,limit=120,allow_http=False):
    runtime=Path(runtime); runtime.mkdir(parents=True,exist_ok=True)
    config=json.loads((runtime/'secrets.json').read_text(encoding='utf-8'))
    assert len(config['jwt_secret'])>=32 and len(config['api_key'])>=32
    db=create_engine('sqlite:///'+str(runtime/'hospital.sqlite3'),connect_args={'check_same_thread':False})
    Base.metadata.create_all(db); Session=sessionmaker(db,expire_on_commit=False)
    with Session.begin() as s:
        for u in config['users']:
            if not s.get(User,u['username']): s.add(User(username=u['username'],password=password_hash(u['password']),role=u['role']))
    infer=engine or ReferenceEngine(); dummy=password_hash(secrets.token_hex(16)); lock=Lock(); queues=defaultdict(deque)
    app=FastAPI(title='MediReturn AI — API hospitalière',version='1.0.0',description=DISCLAIMER)
    app.state.engine=infer; app.state.Session=Session
    app.add_middleware(CORSMiddleware,allow_origins=['http://localhost:5173','http://127.0.0.1:5173','https://localhost:5173','https://127.0.0.1:5173'],allow_credentials=False,allow_methods=['GET','POST','PATCH','OPTIONS'],allow_headers=['Authorization','Content-Type','X-API-Key'])
    @app.middleware('http')
    async def guard(req:Request,call_next):
        start=time.monotonic(); rid=str(uuid.uuid4()); status=500
        try:
            if not allow_http and req.url.scheme!='https': response=JSONResponse({'detail':'HTTPS obligatoire.'},status_code=400)
            elif req.headers.get('content-length','0').isdigit() and int(req.headers.get('content-length','0'))>1024*1024: response=JSONResponse({'detail':'Requête trop volumineuse.'},status_code=413)
            else:
                ip=req.client.host if req.client else 'local'; login=req.url.path=='/v1/auth/login'; key=(ip,login); cap=8 if login else limit
                with lock:
                    q=queues[key]; t=time.monotonic()
                    while q and q[0]<t-60:q.popleft()
                    blocked=len(q)>=cap
                    if not blocked:q.append(t)
                response=JSONResponse({'detail':'Limite de débit atteinte.'},status_code=429,headers={'Retry-After':'60'}) if blocked else await call_next(req)
            status=response.status_code; response.headers['X-Request-ID']=rid; response.headers['Cache-Control']='no-store'; response.headers['X-Content-Type-Options']='nosniff'; return response
        except Exception:
            return JSONResponse({'detail':'Erreur interne. Référence : '+rid},status_code=500,headers={'X-Request-ID':rid})
        finally:
            # Do not store path parameters, request payloads, keys or tokens.
            route=req.scope.get('route'); path=getattr(route,'path','non_resolue')
            with lock,(runtime/'audit.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'utc':now(),'request_id':rid,'route':path,'method':req.method,'status':status,'actor':getattr(req.state,'actor',None),'latency_ms':round((time.monotonic()-start)*1000,2)})+'\n')
    @app.exception_handler(RequestValidationError)
    async def invalid(req,exc): return JSONResponse({'detail':'Données invalides. Vérifier le schéma.'},status_code=422)
    def identity(req:Request):
        auth=req.headers.get('authorization',''); key=req.headers.get('x-api-key','')
        if auth.startswith('Bearer '):
            try:
                claim=jwt.decode(auth[7:],config['jwt_secret'],algorithms=['HS256'],audience='medireturn',issuer='medireturn-local',options={'require':['exp','iat','sub']})
                with Session() as s: u=s.get(User,claim['sub']); principal=(u.username,u.role) if u else None
                if principal:req.state.actor=principal[0];return principal
            except jwt.InvalidTokenError:pass
        elif key and hmac.compare_digest(key,config['api_key']):req.state.actor='service';return ('service','service')
        raise HTTPException(401,'Authentification requise.',headers={'WWW-Authenticate':'Bearer'})
    def role(*roles):
        def dep(p=Depends(identity)):
            if p[1] not in roles:raise HTTPException(403,'Accès refusé.')
            return p
        return dep
    @app.get('/health')
    def health():return {'statut':'ok','validation_clinique':False}
    @app.post('/v1/auth/login')
    def login(body:Login,req:Request):
        with Session() as s:
            u=s.get(User,body.username); ok=verify(body.password,u.password if u else dummy)
            if not u or not ok:raise HTTPException(401,'Identifiants invalides.')
            req.state.actor=u.username; t=datetime.now(timezone.utc); token=jwt.encode({'sub':u.username,'iat':t,'exp':t+timedelta(minutes=30),'iss':'medireturn-local','aud':'medireturn'},config['jwt_secret'],algorithm='HS256');return {'access_token':token,'token_type':'bearer','role':u.role,'expires_in':1800}
    @app.get('/v1/auth/me')
    def me(p=Depends(role('admin','clinicien','lecteur'))):return {'username':p[0],'role':p[1]}
    @app.get('/v1/model-info')
    def info(p=Depends(identity)):return {'classification':{'reference':1,'moment':'sortie','seuil_experimental':infer.threshold},'regression':{'reference':3,'moment':'admission'},'avertissement':DISCLAIMER}
    @app.get('/v1/schema/{task}')
    def schema(task:Literal['classification','regression'],p=Depends(identity)):return {'champs':infer.schemas[task],'exemple_fictif':infer.examples[task]}
    @app.post('/v1/patients',status_code=201)
    def create_patient(body:PatientIn,p=Depends(role('admin','clinicien'))):
        row=Patient(id=str(uuid.uuid4()),label=body.label.strip(),created_at=now())
        if not row.label:raise HTTPException(422,'Libellé requis.')
        with Session.begin() as s:s.add(row)
        return {'id':row.id,'label':row.label,'created_at':row.created_at}
    @app.get('/v1/patients')
    def patients(p=Depends(role('admin','clinicien','lecteur')),offset:int=0,limit:int=100):
        if not 0<=offset or not 1<=limit<=200:raise HTTPException(422,'Pagination invalide.')
        with Session() as s:return [{'id':r.id,'label':r.label,'created_at':r.created_at} for r in s.scalars(select(Patient).order_by(Patient.created_at.desc()).offset(offset).limit(limit))]
    @app.get('/v1/patients/{patient_id}')
    def patient(patient_id:str,p=Depends(role('admin','clinicien','lecteur'))):
        with Session() as s:
            r=s.get(Patient,patient_id)
            if not r:raise HTTPException(404,'Dossier introuvable.')
            return {'id':r.id,'label':r.label,'created_at':r.created_at,'predictions':[{'id':v.id,'task':v.task,'resultat':json.loads(v.result),'created_at':v.created_at} for v in s.scalars(select(Prediction).where(Prediction.patient_id==r.id).order_by(Prediction.created_at.desc()))]}
    @app.get('/v1/patients/{patient_id}/admission-profile')
    def admission_profile(patient_id:str,p=Depends(role('admin','clinicien'))):
        with Session() as s:
            if not s.get(Patient,patient_id):raise HTTPException(404,'Dossier introuvable.')
            row=s.scalars(select(Prediction).where(Prediction.patient_id==patient_id,Prediction.task=='regression').order_by(Prediction.created_at.desc(),Prediction.id.desc()).limit(1)).first()
            if row is None:return {'features':None,'created_at':None}
            raw=json.loads(row.payload)
            keys=('age','admission_type_id','admission_source_id','number_outpatient','number_emergency','number_inpatient')
            return {'features':{k:raw[k] for k in keys if k in raw},'created_at':row.created_at}
    @app.patch('/v1/patients/{patient_id}')
    def update_patient(patient_id:str,body:PatientIn,p=Depends(role('admin','clinicien'))):
        if not body.label.strip():raise HTTPException(422,'Libellé requis.')
        with Session.begin() as s:
            r=s.get(Patient,patient_id)
            if not r:raise HTTPException(404,'Dossier introuvable.')
            r.label=body.label.strip()
        return {'id':patient_id,'label':body.label.strip()}
    def execute(body,p,s):
        if p[1]=='service' and body.patient_id:raise HTTPException(403,'Clé de service : prédictions sans dossier uniquement.')
        if body.patient_id and not s.get(Patient,body.patient_id):raise HTTPException(404,'Dossier introuvable.')
        try: result=infer.predict(body.task,body.features)
        except ValueError as e:raise HTTPException(422,str(e))
        pid=None
        if body.patient_id:
            pid=str(uuid.uuid4());s.add(Prediction(id=pid,patient_id=body.patient_id,task=body.task,payload=json.dumps(body.features,allow_nan=False),result=json.dumps(result,allow_nan=False),created_at=now()))
        return {'prediction_id':pid,'task':body.task,'resultat':result,'avertissement':DISCLAIMER}
    @app.post('/v1/predict',response_model=Output)
    def predict(body:Input,p=Depends(role('admin','clinicien','service'))):
        with Session.begin() as s:return execute(body,p,s)
    @app.post('/v1/predict/batch',response_model=list[Output])
    def batch(body:Batch,p=Depends(role('admin','clinicien','service'))):
        with Session.begin() as s:return [execute(item,p,s) for item in body.items]
    @app.get('/v1/dashboard')
    def dashboard(p=Depends(role('admin','clinicien','lecteur'))):
        with Session() as s:
            pats=list(s.scalars(select(Patient.id))); preds=list(s.scalars(select(Prediction))); risks=sum(bool(json.loads(v.result).get('revue_humaine')) for v in preds if v.task=='classification')
            return {'dossiers':len(pats),'predictions':len(preds),'predictions_a_revoir':risks,'avertissement':DISCLAIMER}
    from medireturn_api.advanced import install
    install(app,Base,Session,Patient,Prediction,role,infer)
    return app

def production_app(): return create_app(Path(os.environ['MEDIRETURN_API_RUNTIME']))
