from fastapi.testclient import TestClient
from service import create_app
class Engine:
    def predict(self,task,features):
        if features!={'a':1}:raise ValueError('invalid')
        return {'probabilite':.2,'validation_clinique':False}
def test_security_and_prediction():
    c=TestClient(create_app(Engine(),'x'*40),base_url='https://testserver'); p={'task':'classification','features':{'a':1}}; h={'X-API-Key':'x'*40}
    assert c.get('/health').status_code==200
    assert c.post('/v1/predict',json=p).status_code==401
    assert c.post('/v1/predict',json=p,headers=h).json()['resultat']['probabilite']==.2
    assert c.post('/v1/predict',json={**p,'features':{}},headers=h).status_code==422
    assert c.post('/v1/predict',json={**p,'extra':1},headers=h).status_code==422
    assert c.get('http://testserver/health').status_code==400

def test_rate_limit():
    c=TestClient(create_app(Engine(),'x'*40,limit=2),base_url='https://testserver');p={'task':'classification','features':{'a':1}}
    assert [c.post('/v1/predict',json=p).status_code for _ in range(3)]==[401,401,429]
