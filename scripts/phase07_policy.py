"""Pure, testable quality and monitoring policies (academic demo only)."""
import numpy as np
import pandas as pd

class GateRejected(ValueError):
    pass

def quality_gate(scores, reference, ap_margin=.002, mae_margin=.02):
    ap, mae = float(scores['average_precision']), float(scores['mae'])
    if not np.isfinite([ap, mae]).all():
        raise GateRejected('Non-finite validation metrics')
    if ap < reference['average_precision']-ap_margin:
        raise GateRejected(f'Average Precision {ap:.6f} below allowed floor')
    if mae > reference['mae']+mae_margin:
        raise GateRejected(f'MAE {mae:.6f} above allowed ceiling')
    return True

def explanation_gate(importances, allowed, max_share=.60):
    unknown = set(importances)-set(allowed)
    if unknown:
        raise GateRejected(f'Forbidden features: {sorted(unknown)}')
    if not importances or not np.isfinite(list(importances.values())).all():
        raise GateRejected('Missing or non-finite explanation')
    positive = {k:max(float(v),0.) for k,v in importances.items()}
    total = sum(positive.values())
    if total <= 0:
        raise GateRejected('No positive permutation importance')
    top = max(positive,key=positive.get)
    share = positive[top]/total
    if share > max_share:
        raise GateRejected(f'Importance dominance: {top} = {share:.2%} > {max_share:.0%}')
    return {'top':top,'share':share,'max_share':max_share}

def distribution_distance(a,b,numeric=False):
    # Total variation distance on bins fitted only on reference data.
    a,b=pd.Series(a),pd.Series(b)
    if numeric:
        a=pd.to_numeric(a,errors='coerce'); b=pd.to_numeric(b,errors='coerce')
        q=np.unique(a.dropna().quantile(np.linspace(0,1,11)).to_numpy())
        edges=np.r_[-np.inf,q,np.inf]
        a=pd.cut(a,edges,include_lowest=True).astype(object)
        b=pd.cut(b,edges,include_lowest=True).astype(object)
    pa=a.fillna('__MISSING__').value_counts(normalize=True)
    pb=b.fillna('__MISSING__').value_counts(normalize=True)
    return float(.5*pa.subtract(pb,fill_value=0).abs().sum())

def drift_report(reference,batch,numeric,threshold=.20):
    if list(reference.columns)!=list(batch.columns) or not len(reference) or not len(batch):
        raise ValueError('Invalid monitoring schema or empty batch')
    distances={k:distribution_distance(reference[k],batch[k],k in numeric) for k in reference}
    return {'distances':distances,'threshold':threshold,'flagged':sorted(k for k,v in distances.items() if v>=threshold),'metric':'total_variation_binned','clinical_validation':False}

def classify_probe(status,payload):
    if status!=200 or not isinstance(payload,dict) or payload.get('status')!='ok':
        return 'service_unavailable'
    if type(payload.get('high_risk')) is not bool:
        return 'service_unavailable'
    return 'high_risk_review' if payload['high_risk'] else 'no_high_risk_flag'
