from time import perf_counter
import joblib
import numpy as np
from sklearn import dummy, ensemble, linear_model, tree
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from threadpoolctl import threadpool_limits
from src.phase02 import P, FEATURES, PRIVATE, dataset, write


def build(task, name):
    algo = "LogisticRegression" if name == "Balanced" else name
    cls = next(getattr(m,algo) for m in (dummy,ensemble,linear_model,tree) if hasattr(m,algo))
    estimator = cls(**P[task][name])
    for key, value in [("random_state",P["seed"]),("n_jobs",P["threads"])]:
        if key in estimator.get_params():
            estimator.set_params(**{key:value})
    dense = name.startswith("Hist")
    numbers = [k for k in FEATURES[task] if k in P["numeric"]]
    categories = [k for k in FEATURES[task] if k not in numbers]
    numeric = make_pipeline(SimpleImputer(strategy="median"),
                            FunctionTransformer(np.log1p,feature_names_out="one-to-one"),
                            StandardScaler())
    categorical = make_pipeline(SimpleImputer(strategy="constant",fill_value="Missing"),
        OneHotEncoder(handle_unknown="infrequent_if_exist", sparse_output=not dense,
                      dtype=np.float32, **P["encoder"]))
    prep = ColumnTransformer([("numeric",numeric,numbers),("category",categorical,categories)],
                             sparse_threshold=0 if dense else 1)
    return Pipeline([("prep",prep),("model",estimator)])


def train(task):
    x,y = dataset(task,"train")
    times = {}
    with threadpool_limits(P["threads"]):
        for name in P[task]:
            pipe = build(task,name)
            start = perf_counter()
            pipe.fit(x,y)
            times[name] = perf_counter()-start
            joblib.dump(pipe, PRIVATE/f"{name}.joblib")
            print(name, times[name],flush=True)
    write(PRIVATE/f"{task}_times.json",times)
