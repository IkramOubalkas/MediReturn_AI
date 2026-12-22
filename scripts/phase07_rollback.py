"""Verify rollback on a separate demonstration alias, never on active references."""
import json
import mlflow
from src.phase02 import ROOT, read, A,B
mlflow.set_tracking_uri('sqlite:///medireturn_mlflow.db');mlflow.set_registry_uri('sqlite:///medireturn_mlflow.db')
c=mlflow.MlflowClient();sel=read(ROOT/'artifacts/phase04_automl/selected_models.json');out={}
alias='phase07_rollback_demo'
for k in (A,B):
    name=sel[k]['registry']; reference=c.get_model_version_by_alias(name,'reference').version
    versions=c.search_model_versions(f"name = '{name}'")
    alternate=next(v.version for v in versions if v.version!=reference)
    old=c.get_registered_model(name).aliases.get(alias)
    try:
        c.set_registered_model_alias(name,alias,reference)
        c.set_registered_model_alias(name,alias,alternate)
        assert c.get_model_version_by_alias(name,alias).version==alternate
        c.set_registered_model_alias(name,alias,reference)
        assert c.get_model_version_by_alias(name,alias).version==reference
        assert c.get_model_version_by_alias(name,'reference').version==reference
        out[k]={'registry':name,'reference':reference,'demo_alternate':alternate,'rollback_verified':True,'active_alias_unchanged':True}
    finally:
        if old is None:c.delete_registered_model_alias(name,alias)
        else:c.set_registered_model_alias(name,alias,old)
(ROOT/'artifacts/phase07_monitoring/rollback_verification.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print('ROLLBACK DEMO VERIFIED; references unchanged')
