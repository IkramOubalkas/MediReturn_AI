"""Read-only aggregate analytics for the academic demonstration."""
import json
from datetime import datetime, timezone, timedelta
from math import isfinite
from statistics import mean


def snapshot(patients, predictions, plans, now=None):
    now = now or datetime.now(timezone.utc)
    day = now.astimezone(timezone.utc).date()
    names = {p['id']:p['label'] for p in patients}
    rows = sorted((r for r in predictions if r['patient_id'] in names), key=lambda r:(r['created_at'],r['id']), reverse=True)
    latest = {}
    for r in rows:
        latest.setdefault((r['patient_id'],r['task']),r)
    risks=[]; stays=[]
    for (pid,task),r in latest.items():
        data=r['resultat']
        if task=='classification':
            v=data.get('probabilite')
            if isinstance(v,(int,float)) and isfinite(v) and 0<=v<=1:
                risks.append({'id':pid,'label':names[pid],'score':v,'revue':bool(data.get('revue_humaine')),'statut':plans.get(pid,{}).get('statut'),'date':r['created_at']})
        elif task=='regression':
            v=data.get('duree_estimee_jours')
            if isinstance(v,(int,float)) and isfinite(v): stays.append(v)
    priority=sorted((r for r in risks if r['revue']),key=lambda r:(-r['score'],r['label']))
    valid_plans=[p for pid,p in plans.items() if pid in names]
    approved=[p for p in valid_plans if p.get('statut')=='approuve']
    tasks=[t for p in approved for t in p.get('tasks',[])]
    done=sum(bool(t.get('done')) for t in tasks)
    due=0; overdue=0
    for t in tasks:
        if t.get('done') or not t.get('due'):continue
        d=datetime.fromisoformat(t['due'].replace('Z','+00:00')).astimezone(timezone.utc).date()
        due+=d==day;overdue+=d<day
    activity={(day-timedelta(days=i)).isoformat():{'date':(day-timedelta(days=i)).isoformat(),'regression':0,'classification':0} for i in range(89,-1,-1)}
    recent=[]
    for r in rows:
        d=datetime.fromisoformat(r['created_at'].replace('Z','+00:00')).astimezone(timezone.utc).date().isoformat()
        if d in activity and r['task'] in ('classification','regression'):activity[d][r['task']]+=1
        if len(recent)<10:
            recent.append({'id':r['id'],'label':names[r['patient_id']],'task':r['task'],'date':r['created_at'],'value':r['resultat'].get('probabilite' if r['task']=='classification' else 'duree_estimee_jours')})
    return {'dossiers':len(names),'predictions':len(rows),'evalues':len(risks),'prioritaires':len(priority),'sous_seuil':len(risks)-len(priority),'non_evalues':len(names)-len(risks),'sejour_moyen':mean(stays) if stays else None,'sejours_evalues':len(stays),'plans':len(valid_plans),'plans_approuves':len(approved),'plans_brouillons':sum(p.get('statut')=='brouillon' for p in valid_plans),'taches':len(tasks),'taches_terminees':done,'taches_aujourdhui':due,'taches_en_retard':overdue,'priorites':priority[:10],'activite':list(activity.values()),'recentes':recent,'validation_clinique':False,'date_utc':now.isoformat()}


def install_dashboard(app, Session, Patient, Prediction, Plan, read):
    from fastapi import Depends
    from sqlalchemy import select
    @app.get('/v1/dashboard/advanced')
    def dashboard_advanced(p=Depends(read)):
        with Session() as s:
            patients=[{'id':r.id,'label':r.label} for r in s.scalars(select(Patient))]
            predictions=[{'id':r.id,'patient_id':r.patient_id,'task':r.task,'created_at':r.created_at,'resultat':json.loads(r.result)} for r in s.scalars(select(Prediction))]
            plans={r.patient_id:json.loads(r.data) for r in s.scalars(select(Plan))}
        return snapshot(patients,predictions,plans)
