import sys,json,time,collections
from pathlib import Path
import requests
base='https://medireturn-api:8000'; secret=Path('/run/medireturn'); headers={'X-API-Key':(secret/'api-key').read_text().strip()}; examples=json.loads((Path(__file__).parent/'bundle'/'bundle.json').read_text())['examples']
seconds=float(sys.argv[1]); end=time.monotonic()+seconds; versions=collections.Counter();pods=collections.Counter();errors=[]; results={}; success=0
while time.monotonic()<end:
    task=('classification','regression')[success%2]
    try:
        r=requests.post(base+'/v1/predict',json={'task':task,'features':examples[task]},headers=headers,verify=str(secret/'cert.pem'),timeout=5);r.raise_for_status();d=r.json();versions[d['version']]+=1;pods[d['pod']]+=1;results[task]=d['resultat'];success+=1
    except Exception as e:errors.append(type(e).__name__)
    time.sleep(.55)
print(json.dumps({'success':success,'versions':versions,'pods':pods,'errors':errors,'results':results}),flush=True)
