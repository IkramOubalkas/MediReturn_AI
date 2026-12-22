from test_phase08_api import setup, auth, payload
from medireturn_api import advanced

def make(c,h):
    p=c.post('/v1/patients',json={'label':'Fictif'},headers=h).json()['id']
    assert c.post('/v1/predict',json=payload(patient_id=p),headers=h).status_code==200
    return p

def test_followup_lifecycle(setup):
    c,_=setup;h=auth(c);p=make(c,h);url='/v1/followup/'+p
    assert c.get('/v1/followup',headers=h).json()[0]['id']==p
    r=c.post(url+'/create',headers=h);assert r.status_code==200 and r.json()['statut']=='brouillon'
    assert c.patch(url+'/tasks/0',json={'done':True},headers=h).status_code==409
    assert c.post(url+'/approve',headers=h).json()['tasks'][0]['due']
    assert c.patch(url+'/tasks/0',json={'done':True},headers=h).json()['tasks'][0]['done']
    assert c.patch(url+'/outcome',json={'outcome':'oui'},headers=h).json()['outcome']=='oui'
    assert c.get('/v1/followup',headers=h).json()[0]['plan']['outcome']=='oui'

def test_followup_unauthorized(setup):
    c,_=setup; assert c.get('/v1/followup').status_code==401
    h=auth(c,'reader');assert c.post('/v1/followup/x/create',headers=h).status_code==403

def test_followup_no_prediction(setup):
    c,_=setup;h=auth(c);p=c.post('/v1/patients',json={'label':'Fictif'},headers=h).json()['id'];assert c.post('/v1/followup/'+p+'/create',headers=h).status_code==409

def test_explain(setup):
    c,_=setup;h=auth(c);r=c.post('/v1/explain',json={'task':'classification','features':{'x':3}},headers=h);assert r.status_code==200 and r.json()['validation_clinique'] is False

def test_grounded_fallback(monkeypatch):
    def fail(*a,**kw):raise OSError('offline')
    monkeypatch.setattr(advanced.requests,'post',fail)
    result=advanced.grounded_answer('réadmission',advanced.DOCS);assert result['sources'] and all(s['texte'] in result['reponse'] for s in result['sources']);assert result['mode']=='extraits locaux'

def test_grounded_model_selection(monkeypatch):
    class Response:
        def raise_for_status(self):pass
        def json(self):return {'message':{'content':'{"ids":["guide-sortie","invented"]}'}}
    monkeypatch.setattr(advanced.requests,'post',lambda *a,**kw:Response())
    d=advanced.grounded_answer('réadmission',[('guide-sortie','Texte vérifié.')]);assert d['mode'].startswith('Ollama') and d['reponse']=='Texte vérifié. [guide-sortie]'
