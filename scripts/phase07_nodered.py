import json
from pathlib import Path

def make_flows(api, deployment, probe, log):
    nodes=[]
    def n(id,type,z=None,name='',x=0,y=0,wires=None,**kwargs):
        o={'id':id,'type':type,**kwargs}
        if z: o.update(z=z,name=name,x=x,y=y,wires=wires or [])
        nodes.append(o);return o
    n('mr_trigger','tab',label='MediReturn - Reentrainement',disabled=False,info='Prototype local; aucune promotion clinique')
    n('mr_monitor','tab',label='MediReturn - Surveillance',disabled=False,info='Sondes historiques sans identifiant patient')
    z='mr_trigger'; url=f'{api}/deployments/{deployment}/create_flow_run'
    def inject(id,z,name,x,y,wires,repeat=''):
        n(id,'inject',z,name,x,y,wires,props=[{'p':'payload'}],repeat=repeat,crontab='',once=bool(repeat),onceDelay=1,topic='',payload='{}',payloadType='json')
    def http(id,z,name,x,y,wires,url,method='GET'):
        n(id,'http request',z,name,x,y,wires,method=method,ret='obj',paytoqs='ignore',url=url,tls='',persist=False,proxy='',insecureHTTPParser=False,authType='',senderr=False,headers=[])
    def fn(id,z,name,x,y,wires,code,outputs=1):
        n(id,'function',z,name,x,y,wires,func=code,outputs=outputs,noerr=0,initialize='',finalize='',libs=[])
    def debug(id,z,name,x,y):
        n(id,'debug',z,name,x,y,active=True,tosidebar=True,console=False,tostatus=True,complete='payload',targetType='msg',statusVal='payload',statusType='auto')
    inject('mr_inject',z,'Lancer le reentrainement',160,80,[['mr_body']])
    n('mr_httpin','http in',z,'POST test local',150,140,[['mr_body']],url='/medireturn/trigger',method='post',upload=False,swaggerDoc='')
    fn('mr_body',z,'Scenario normal',380,100,[['mr_post']],"msg.headers={'Content-Type':'application/json'}; msg.payload={parameters:{scenario:'normal'}}; return msg;")
    http('mr_post',z,'Prefect : creer une execution',620,100,[['mr_result']],url,'POST')
    fn('mr_result',z,'Verifier reponse Prefect',850,100,[['mr_debug'],['mr_response']],"let p=msg.payload; let ok=msg.statusCode>=200 && msg.statusCode<300 && p && p.id; msg.payload=ok?{id:p.id,state:p.state_type||'Scheduled'}:{error:'Prefect request failed',status:msg.statusCode}; msg.statusCode=ok?200:502; return [RED.util.cloneMessage(msg),msg.res?msg:null];",2)
    debug('mr_debug',z,'Execution Prefect',1090,60)
    n('mr_response','http response',z,'Reponse locale',1080,140,[],statusCode='',headers={})
    z='mr_monitor'
    inject('mr_tick',z,'Toutes les 10 secondes',160,80,[['mr_probe']],repeat='10')
    http('mr_probe',z,'Sonde du modele',400,80,[['mr_status']],probe+'/probe')
    fn('mr_status',z,'Etat / alerte humaine',650,80,[['mr_mdebug','mr_file']],"let p=msg.payload; let valid=msg.statusCode===200 && p && p.status==='ok' && typeof p.high_risk==='boolean'; let event=valid?(p.high_risk?'high_risk_review':'no_high_risk_flag'):'service_unavailable'; msg.payload=JSON.stringify({utc:new Date().toISOString(),event,drift_flags:valid?p.drift_flags:[]}); return msg;")
    n('mr_catch','catch',z,'Erreur appel modele',400,150,[['mr_error']],scope=['mr_probe'],uncaught=False)
    fn('mr_error',z,'Incident horodate',650,150,[['mr_mdebug','mr_file']],"msg.payload=JSON.stringify({utc:new Date().toISOString(),event:'service_unavailable',error:String(msg.error?.message||'network error')}); return msg;")
    debug('mr_mdebug',z,'Surveillance',930,70)
    n('mr_file','file',z,'Journal local',930,150,[],filename=str(log),filenameType='str',appendNewline=True,createDir=True,overwriteFile='false',encoding='utf8')
    # A simulated drift event automatically triggers a retraining request if the drift rule is met.
    inject('mr_driftbutton',z,'Simuler un lot decale',160,250,[['mr_driftprobe']])
    n('mr_driftin','http in',z,'POST simulation locale',160,310,[['mr_driftprobe']],url='/medireturn/drift-demo',method='post',upload=False,swaggerDoc='')
    http('mr_driftprobe',z,'Mesurer derive simulee',410,270,[['mr_driftgate']],probe+'/drift-demo')
    fn('mr_driftgate',z,'Derive detectee ?',650,270,[['mr_driftpost'],['mr_driftresponse']],"if(msg.statusCode===200 && msg.payload?.simulated_drift===true && msg.payload.drift_flags?.length){msg.headers={'Content-Type':'application/json'}; msg.payload={parameters:{scenario:'drift'}}; return [msg,null];} msg.statusCode=422;msg.payload={error:'No simulated drift detected'};return [null,msg.res?msg:null];",2)
    http('mr_driftpost',z,'Declencher Prefect',880,250,[['mr_driftresult']],url,'POST')
    fn('mr_driftresult',z,'Verifier execution',1100,250,[['mr_driftdebug'],['mr_driftresponse']],"let p=msg.payload;let ok=msg.statusCode>=200&&msg.statusCode<300&&p?.id;msg.payload=ok?{id:p.id,state:p.state_type||'Scheduled'}:{error:'Prefect request failed'};msg.statusCode=ok?200:502;return [RED.util.cloneMessage(msg),msg.res?msg:null];",2)
    debug('mr_driftdebug',z,'Derive / execution',1340,210)
    n('mr_driftresponse','http response',z,'Reponse simulation',1330,310,[],statusCode='',headers={})
    return nodes

if __name__=='__main__':
    import sys
    p=Path(sys.argv[1]);p.write_text(json.dumps(make_flows(*sys.argv[2:]),indent=2),encoding='utf-8')
