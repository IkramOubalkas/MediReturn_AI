from datetime import datetime,timezone
from medireturn_api.dashboard_v2 import snapshot
NOW=datetime(2026,12,14,10,tzinfo=timezone.utc)
P=[{'id':'a','label':'A'},{'id':'b','label':'B'},{'id':'c','label':'C'}]
def row(id,pid,task,day,**result):return {'id':id,'patient_id':pid,'task':task,'created_at':f'2026-12-{day:02d}T00:00:00+00:00','resultat':result}
def test_empty():
 d=snapshot([],[],{},NOW);assert d['dossiers']==0 and d['sejour_moyen'] is None and d['taches']==0 and len(d['activite'])==90 and d['prioritaires']==0

def test_latest_per_patient():
 r=[row('1','a','classification',11,probabilite=.8,revue_humaine=True),row('2','a','classification',14,probabilite=.1,revue_humaine=False),row('3','b','classification',14,probabilite=.4,revue_humaine=True),row('4','a','regression',11,duree_estimee_jours=10),row('5','a','regression',14,duree_estimee_jours=4),row('6','b','regression',14,duree_estimee_jours=6)]
 d=snapshot(P,r,{},NOW);assert (d['prioritaires'],d['sous_seuil'],d['non_evalues'])==(1,1,1);assert d['sejour_moyen']==5 and d['predictions']==6 and d['priorites'][0]['id']=='b';assert d['activite'][-1]['classification']==2 and d['activite'][-1]['regression']==2

def test_followup():
 plans={'a':{'statut':'approuve','tasks':[{'done':True,'due':'2026-12-13T00:00:00+00:00'},{'done':False,'due':'2026-12-13T00:00:00+00:00'},{'done':False,'due':'2026-12-14T00:00:00+00:00'}]},'b':{'statut':'brouillon','tasks':[{'done':False,'due':None}]}}
 d=snapshot(P,[],plans,NOW);assert d['taches']==3 and d['taches_terminees']==1 and d['taches_aujourdhui']==1 and d['taches_en_retard']==1 and d['plans_brouillons']==1

def test_orphan_and_sort():
 r=[row('1','a','classification',14,probabilite=.2,revue_humaine=True),row('2','b','classification',14,probabilite=.5,revue_humaine=True),row('3','x','classification',14,probabilite=.9,revue_humaine=True)]
 d=snapshot(P,r,{},NOW);assert d['predictions']==2 and [r['id'] for r in d['priorites']]==['b','a'] and d['recentes'][0]['id']=='2'

def test_read_only_endpoint_and_auth():
    from fastapi import FastAPI, HTTPException, Header
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine, String, Text
    from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
    from sqlalchemy.pool import StaticPool
    from medireturn_api.dashboard_v2 import install_dashboard
    import json
    class Base(DeclarativeBase):pass
    class Patient(Base):
        __tablename__='patients';id:Mapped[str]=mapped_column(String,primary_key=True);label:Mapped[str]=mapped_column(String)
    class Prediction(Base):
        __tablename__='predictions';id:Mapped[str]=mapped_column(String,primary_key=True);patient_id:Mapped[str]=mapped_column(String);task:Mapped[str]=mapped_column(String);created_at:Mapped[str]=mapped_column(String);result:Mapped[str]=mapped_column(Text)
    class Plan(Base):
        __tablename__='plans';patient_id:Mapped[str]=mapped_column(String,primary_key=True);data:Mapped[str]=mapped_column(Text)
    engine=create_engine('sqlite://',connect_args={'check_same_thread':False},poolclass=StaticPool);Base.metadata.create_all(engine);Session=sessionmaker(engine)
    with Session.begin() as s:
        s.add(Patient(id='a',label='Fictif'));s.add(Prediction(id='x',patient_id='a',task='classification',created_at=NOW.isoformat(),result=json.dumps({'probabilite':.3,'revue_humaine':True})))
    def read(authorization:str|None=Header(default=None)):
        if authorization!='Bearer fixture':raise HTTPException(401)
        return ('fixture','lecteur')
    app=FastAPI();install_dashboard(app,Session,Patient,Prediction,Plan,read)
    with TestClient(app) as c:
        assert c.get('/v1/dashboard/advanced').status_code==401
        r=c.get('/v1/dashboard/advanced',headers={'Authorization':'Bearer fixture'});assert r.status_code==200 and r.json()['prioritaires']==1
        assert c.post('/v1/dashboard/advanced',headers={'Authorization':'Bearer fixture'}).status_code==405
    with Session() as s:assert s.query(Prediction).count()==1 and s.query(Patient).count()==1
    engine.dispose()
