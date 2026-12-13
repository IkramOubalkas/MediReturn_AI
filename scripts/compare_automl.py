import json
import joblib
import mlflow
import numpy as np
import pandas as pd

from sklearn import metrics as m
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from lightgbm import LGBMRegressor
from threadpoolctl import threadpool_limits

from src.baselines import build
from src.phase02 import (
    A, B, P, ROOT, OUT, LOCK, PRIVATE, dataset, read
)

output = ROOT / "artifacts/phase04_automl"
models = ROOT / "models/phase04"

mlflow.set_tracking_uri("sqlite:///medireturn_mlflow.db")

results = []

print("\n=== CLASSIFICATION BASELINE THRESHOLD ===")

x, y = dataset(A, "validation")

classifier = joblib.load(
    PRIVATE / "HistGradientBoostingClassifier.joblib"
)

with threadpool_limits(2):
    prob = classifier.predict_proba(x)[:, 1]

precision, recall, thresholds = m.precision_recall_curve(y, prob)

f1 = (
    2 * precision[:-1] * recall[:-1]
    / np.maximum(precision[:-1] + recall[:-1], 1e-12)
)

i = int(np.argmax(f1))
threshold = float(thresholds[i])
pred = (prob >= threshold).astype(int)

classification = {
    "algorithm": "HistGradientBoostingClassifier",
    "average_precision": m.average_precision_score(y, prob),
    "roc_auc": m.roc_auc_score(y, prob),
    "brier": m.brier_score_loss(y, prob),
    "exploratory_threshold": threshold,
    "exploratory_recall": m.recall_score(y, pred),
    "exploratory_precision": m.precision_score(y, pred),
    "exploratory_f1": m.f1_score(y, pred),
    "exploratory_alert_rate": float(pred.mean()),
    "clinical_validation": False
}

(output / "baseline_threshold.json").write_text(
    json.dumps(classification, indent=2),
    encoding="utf-8"
)

print(json.dumps(classification, indent=2))

print("\n=== MAE OPTIMIZATION ===")

x_train, y_train = dataset(B, "train")
x_val, y_val = dataset(B, "validation")

candidates = {
    "HistGradientBoosting_MAE":
        HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=15,
            random_state=42
        ),
    "LightGBM_MAE":
        LGBMRegressor(
            objective="regression_l1",
            n_estimators=150,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=40,
            random_state=42,
            n_jobs=2,
            verbosity=-1
        )
}

baseline = read(OUT / "regression.json")["DummyRegressor"]

mlflow.set_experiment("MediReturn-MAE-Optimization")

for name, model in candidates.items():

    prep = build(
        B, "HistGradientBoostingRegressor"
    ).named_steps["prep"]

    pipeline = Pipeline([
        ("prep", prep),
        ("model", model)
    ])

    with threadpool_limits(2):
        pipeline.fit(x_train, y_train)
        prediction = pipeline.predict(x_val)

    scores = {
        "mae": m.mean_absolute_error(y_val, prediction),
        "rmse": m.root_mean_squared_error(y_val, prediction),
        "r2": m.r2_score(y_val, prediction),
        "medae": m.median_absolute_error(y_val, prediction)
    }

    path = models / f"{name}.joblib"

    joblib.dump(pipeline, path, compress=3)

    restored = joblib.load(path)

    with threadpool_limits(2):
        np.testing.assert_allclose(
            restored.predict(x_val.head(100)),
            prediction[:100]
        )

    with mlflow.start_run(run_name=name):

        mlflow.log_params({
            k: str(v)
            for k, v in model.get_params().items()
        })

        mlflow.log_metrics(scores)

        mlflow.set_tags({
            "evaluation": "validation",
            "clinical_validation": "false",
            "dataset_sha256": read(LOCK)["diabetic_data.csv"]
        })

        mlflow.log_artifact(str(path))

        run_id = mlflow.active_run().info.run_id

    result = {
        "task": B,
        "algorithm": name,
        "model_path": path.relative_to(ROOT).as_posix(),
        "baseline_improved": scores["mae"] < baseline["mae"],
        "run_id": run_id,
        "reload_verified": True,
        **scores
    }

    results.append(result)

    print(json.dumps(result, indent=2))

(output / "mae_optimization.json").write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)

print("\n=== GLOBAL MODEL COMPARISON ===")

flaml = read(output / "flaml_results.json")
h2o = read(output / "h2o_results.json")

rows = []

for task in (A, B):

    for name, scores in read(OUT / f"{task}.json").items():

        rows.append({
            "task": task,
            "engine": "scikit-learn",
            "algorithm": name,
            **scores
        })

for engine, candidates in [
    ("FLAML", flaml),
    ("H2O", h2o),
    ("MAE optimization", results)
]:
    for candidate in candidates:
        rows.append({
            "engine": engine,
            **candidate
        })

table = pd.DataFrame(rows)

table.to_csv(
    output / "global_comparison.csv",
    index=False
)

for task in (A, B):

    metric = "average_precision" if task == A else "mae"

    ranking = table[table["task"] == task].sort_values(
        metric,
        ascending=(task == B)
    )

    print("\n", task.upper())

    print(
        ranking[
            ["engine", "algorithm", metric]
        ].head(10).to_string(index=False)
    )

    ranking.to_csv(
        output / f"ranking_{task}.csv",
        index=False
    )

print("\nGLOBAL COMPARISON VERIFIED")
print("Test dataset remains untouched.")
