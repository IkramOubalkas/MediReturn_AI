"""Export the project's frozen train/validation splits; never read test."""
from pathlib import Path
import sys, gzip, csv, json, hashlib
from urllib.parse import quote
import pandas as pd
from workflows import make, explain, combine
HERE=Path(__file__).resolve().parent
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
from src.phase02 import A,B,P,FEATURES,dataset,ROOT,OUT,read
assert ROOT.resolve()==root, (ROOT,root)
DATA=HERE/'data'; RESULTS=HERE/'results'
DATA.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)

def cat(v):
    return '' if pd.isna(v) else 'v_'+quote(str(v),safe='[]()-_.')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

manifest={'evaluation':'validation','clinical_validation':False,'test_exported':False,'tasks':{}}
expected={A:{'train':70058,'validation':14918},B:{'train':71220,'validation':15187}}
for task in (A,B):
    xtr,ytr=dataset(task,'train'); xv,yv=dataset(task,'validation')
    cols=list(FEATURES[task]); numeric=set(P['numeric'])
    assert set(xtr.columns)==set(cols)==set(xv.columns)
    assert not set(cols)&{'patient_nbr','encounter_id','race','gender','target','readmitted'}
    for split,x in [('train',xtr),('validation',xv)]:
        assert len(x)==expected[task][split]
    types=[]; vocab={}
    for c in cols:
        if c in numeric: types.append('continuous')
        else:
            values=sorted(set(xtr[c].map(cat))- {''})
            if not values: values=['v___EMPTY__']
            vocab[c]=set(values); types.append(' '.join(values) if len(values)>1 else 'discrete')
    # Explicit train-defined categorical vocabulary when possible. Unseen validation levels are missing.
    def export(x,y,split):
        data=x[cols].copy(); unknown={}
        for c,values in vocab.items():
            s=data[c].map(cat); mask=(s!='') & ~s.isin(values)
            unknown[c]=int(mask.sum()); data[c]=s.mask(mask,'')
        for c in numeric.intersection(cols): data[c]=pd.to_numeric(data[c],errors='coerce')
        data['target']=y.to_numpy()
        filename=f'{task}_{split}.tab.gz'; p=DATA/filename
        with gzip.open(p,'wt',encoding='utf-8',newline='') as f:
            writer=csv.writer(f,delimiter='\t',lineterminator='\n')
            writer.writerow(cols+['target'])
            writer.writerow(types+(['0 1'] if task==A else ['continuous']))
            writer.writerow(['']*len(cols)+['class'])
            data.to_csv(f,sep='\t',header=False,index=False,na_rep='',lineterminator='\n')
        # CSV for subsequent KNIME use, same rows and columns, no identifiers.
        if split!='explain': data.to_csv(DATA/f'{task}_{split}.csv',index=False,na_rep='')
        return {'rows':len(data),'features':cols,'sha256':sha(p),'unknown_categories':unknown,'file':filename}
    manifest['tasks'][task]={
        'train':export(xtr,ytr,'train'), 'validation':export(xv,yv,'validation')}
    if task==A:
        indices=xv.sample(n=250,random_state=42).index
        # dataset() returns aligned pandas rows, but use positions to avoid index assumptions.
        positions=pd.Series(range(len(xv)),index=xv.index).loc[indices].to_numpy()
        manifest['tasks'][task]['explain']=export(xv.iloc[positions],yv.iloc[positions],'explain')
    print(task, len(xtr),len(xv), 'features',len(cols),flush=True)
    del xtr,ytr,xv,yv
make(A); make(B); explain(); combine()
(RESULTS/'export_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('ORANGE DATA PREPARED - test final non exporte')
