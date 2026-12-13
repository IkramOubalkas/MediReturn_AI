from datetime import datetime, timezone
from importlib.metadata import version
import platform
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from src.phase02 import (A, B, P, FEATURES, TARGET, WHEN, LOCK, MODELS, OUT, PRIVATE,
                         ROOT, dataset, digest, read, write)


def package():
    MODELS.mkdir(parents=True, exist_ok=True)
    versions = {n:version(n) for n in ("pandas","numpy","scikit-learn","scipy","joblib",
                                       "threadpoolctl","PyYAML","matplotlib")}
    versions["python"] = platform.python_version()
    run = dict(utc=datetime.now(timezone.utc).isoformat(), versions=versions, config=P,
               dataset=read(LOCK), selection=read(OUT/"selection.json"), evaluation="validation",
               sources={str(p.relative_to(ROOT)):digest(p) for folder in ["src","scripts"]
                        for p in (ROOT/folder).glob("*.py")})
    for task,name in run["selection"].items():
        pipe = joblib.load(PRIVATE/f"{name}.joblib")
        path = MODELS/f"{task}.joblib"
        joblib.dump(pipe,path,compress=3)
        restored = joblib.load(path)
        x,_ = dataset(task,"validation")
        expected = pd.read_csv(PRIVATE/f"{task}_validation.csv",float_precision="round_trip")
        for method,key in [("predict",name)]+([("predict_proba",name+"_prob")] if task==A else []):
            before = getattr(pipe,method)(x)
            after = getattr(restored,method)(x)
            np.testing.assert_array_equal(before,after)
            np.testing.assert_allclose(after[:,1] if method=="predict_proba" else after,
                                       expected[key],rtol=1e-12,atol=1e-12)
        metadata = dict(algorithm=name, target=TARGET[task], available_at=WHEN[task],
                        features=FEATURES[task], types=x.dtypes.astype(str).to_dict(),
                        dataset=run["dataset"], parameters=pipe["model"].get_params(),
                        config=P, versions=versions, validation=read(OUT/f"{task}.json")[name],
                        sha256=digest(path), reload_exact=True, status="Académique, non validé en clinique")
        for folder in (OUT,MODELS):
            write(folder/f"{task}_metadata.json",metadata)
    run["outputs"] = {str(p.relative_to(OUT)):digest(p) for p in OUT.rglob("*")
                      if p.is_file() and p.name!="execution.json"}
    write(OUT/"execution.json",run)


if __name__ == "__main__":
    with threadpool_limits(P["threads"]):
        package()
