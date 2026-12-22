from pathlib import Path
import json, requests
root=Path.cwd(); ep=json.loads((root/'artifacts/phase09_website/endpoints.json').read_text(encoding='utf8')); api=json.loads((root/'artifacts/phase08_api/endpoints.json').read_text(encoding='utf8'));url=ep['website']; s=requests.Session();s.verify=api['certificate']
def req(m,p,c=200,**kw):
    r=s.request(m,url+p,timeout=210,**kw);assert r.status_code==c,(p,r.status_code,r.text[:200]);return r.json()
t=req('POST','/demo/session',headers={'Origin':url,'X-MediReturn-Demo':'1'});s.headers['Authorization']='Bearer '+t['access_token'];assert t['role']=='clinicien'
checks={'direct_access':True}
for task in ('classification','regression'):
    f=req('GET','/v1/schema/'+task)['exemple_fictif']; body={'task':task,'features':f};e=req('POST','/v1/explain',json=body);assert e['validation_clinique'] is False
    z=req('POST','/v1/similar',json=body);assert z['n']==50 and z['validation_clinique'] is False;checks[task+'_explain_and_similar']=True
assert isinstance(req('GET','/v1/followup'),list);checks['followup_queue']=True
a=req('POST','/v1/assistant',json={'question':'Que signifie le score de réadmission ?','patient_id':None});assert a['sources'] and all(x['texte'] in a['reponse'] for x in a['sources']);checks['grounded_assistant']=True
out=root/'artifacts/phase10_advanced';out.mkdir(parents=True,exist_ok=True)
evidence={'checks':checks,'assistant_mode':a['mode'],'retrieval':a['recherche'],'final_test_used':False,'clinical_validation':False,'scope':'Live HTTP verification; followup lifecycle tested with isolated synthetic database; browser interaction pending.'}
(out/'verification.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False),encoding='utf8');print(json.dumps(evidence,indent=2,ensure_ascii=False));print('PHASE 10 LIVE CHECKS VERIFIED')

status=root/'PROJECT_STATUS.md'
if status.exists():
    text=status.read_text(encoding='utf-8-sig'); marker='## Phase 10 - Fonctions avancees'
    if marker not in text:status.write_text(text.rstrip()+'\n\n'+marker+'\n\n- Acces direct local et verification HTTP.\n- Plans de suivi simules, explications univariees, profils historiques agreges.\n- Assistant documentaire : '+a['mode']+' ; '+a['recherche']+'.\n- Validation visuelle, verification Ollama/Chroma si repli, conteneurs et test final a terminer.\n- Aucun commit ni push. KNIME exclu.\n',encoding='utf8')
