"""Stateless HTTPS prediction service for the academic deployment exercise."""
import os, json, secrets, time, socket, hashlib, logging
from collections import defaultdict, deque
from pathlib import Path
from threading import Lock
from typing import Literal, Any
import joblib
from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict
from inference import ReferenceEngine

class FrozenEngine(ReferenceEngine):
    def __init__(self, folder):
        from threading import RLock
        folder=Path(folder); data=json.loads((folder/'bundle.json').read_text(encoding='utf-8'))
        self.features=data['features']; self.schemas=data['schemas']; self.examples=data['examples']; self.cal=data['cal']; self.unc=data['unc']; self.threshold=float(self.cal['threshold']); self.radius=float(self.unc['oof_absolute_residual_q90_days']); self.lock=RLock(); self.models={}
        for name in ('classification','regression','sigmoid'):
            p=folder/(name+'.joblib')
            if hashlib.sha256(p.read_bytes()).hexdigest()!=data['sha256'][name]:raise RuntimeError('Invalid model hash')
            value=joblib.load(p)
            if name=='sigmoid':self.sigmoid=value
            else:self.models[name]=value

class Input(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    task:Literal['classification','regression']; features:dict[str,Any]

def create_app(engine=None,key=None,limit=120):
    if os.getenv('MR_BROKEN')=='1':raise RuntimeError('Intentional invalid release for rollout exercise')
    engine=engine or FrozenEngine(Path(__file__).parent/'bundle')
    key=key or Path('/run/medireturn/api-key').read_text().strip()
    if len(key)<32:raise RuntimeError('Missing strong runtime key')
    app=FastAPI(title='MediReturn AI - service de prediction',version=os.getenv('MR_VERSION','1.0'))
    q=defaultdict(deque); lock=Lock(); logger=logging.getLogger('uvicorn.error')
    @app.middleware('http')
    async def guard(req:Request,call_next):
        start=time.monotonic(); status=500
        try:
            if req.url.scheme!='https':r=JSONResponse({'detail':'HTTPS obligatoire'},400)
            elif req.url.path!='/health':
                ip=req.client.host if req.client else 'local'; now=time.monotonic()
                with lock:
                    a=q[ip]
                    while a and a[0]<now-60:a.popleft()
                    blocked=len(a)>=limit
                    if not blocked:a.append(now)
                if blocked:r=JSONResponse({'detail':'Limite de debit'},429,headers={'Retry-After':'60'})
                elif int(req.headers.get('content-length','0'))>1048576:r=JSONResponse({'detail':'Requete trop volumineuse'},413)
                else:r=await call_next(req)
            else:r=await call_next(req)
            status=r.status_code;r.headers['Cache-Control']='no-store';r.headers['X-Content-Type-Options']='nosniff';return r
        except Exception:return JSONResponse({'detail':'Erreur interne'},500)
        finally:
            logger.info(json.dumps({'route':getattr(req.scope.get('route'),'path','unknown'),'status':status,'ms':round((time.monotonic()-start)*1000,2)}))
    def auth(req:Request):
        if not secrets.compare_digest(req.headers.get('x-api-key',''),key):raise HTTPException(401,'Authentification requise')
    @app.get('/health')
    def health():return {'statut':'ok','version':os.getenv('MR_VERSION','1.0'),'pod':socket.gethostname(),'validation_clinique':False}
    @app.post('/v1/predict')
    def predict(body:Input,_=Depends(auth)):
        try:result=engine.predict(body.task,body.features)
        except ValueError:raise HTTPException(422,'Donnees invalides')
        return {'resultat':result,'version':os.getenv('MR_VERSION','1.0'),'pod':socket.gethostname(),'worker':os.getpid(),'validation_clinique':False}
    return app
