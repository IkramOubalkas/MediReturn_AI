import pandas as pd
import pytest
from scripts.phase07_policy import quality_gate, explanation_gate, drift_report, classify_probe, GateRejected

def test_quality_accept():
    assert quality_gate({'average_precision':.23,'mae':2.2},{'average_precision':.228,'mae':2.204})
@pytest.mark.parametrize('ap,mae',[(.1,2.2),(.23,3), (float('nan'),2.2)])
def test_quality_reject(ap,mae):
    with pytest.raises(GateRejected): quality_gate({'average_precision':ap,'mae':mae},{'average_precision':.228,'mae':2.204})
def test_xai_accept():
    assert explanation_gate({'a':.4,'b':.3,'c':.3},['a','b','c'])['share']==.4
@pytest.mark.parametrize('imp',[{'a':.3,'leak':.2},{'a':.9,'b':.1},{'a':0,'b':-1}])
def test_xai_reject(imp):
    with pytest.raises(GateRejected): explanation_gate(imp,['a','b'])
def test_drift():
    a=pd.DataFrame({'count':[0]*80+[1]*20,'category':['x']*100})
    b=a.copy();b['count']=3
    assert not drift_report(a,a,['count'])['flagged']
    assert 'count' in drift_report(a,b,['count'])['flagged']
@pytest.mark.parametrize('status,payload,expected',[(200,{'status':'ok','high_risk':True},'high_risk_review'),(200,{'status':'ok','high_risk':False},'no_high_risk_flag'),(500,{},'service_unavailable'),(200,{'status':'ok','high_risk':'false'},'service_unavailable')])
def test_probe(status,payload,expected): assert classify_probe(status,payload)==expected
