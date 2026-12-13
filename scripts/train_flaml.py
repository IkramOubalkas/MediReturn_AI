import gc
import json
from time import perf_counter

import joblib
import mlflow
import numpy as np
import pandas as pd

from flaml import AutoML
from sklearn.pipeline import Pipeline
from sklearn import metrics as m
from threadpoolctl import threadpool_limits

from src.baselines import build
from src.phase02 import (
    A, B, P, ROOT, OUT, LOCK, dataset, read
)

output = ROOT / "artifacts/phase04_automl"
models = ROOT / "models/phase04"

output.mkdir(parents=True, exist_ok=True)
models.mkdir(parents=True, exist_ok=True)

mlflow.set_tracking_uri("sqlite:///medireturn_mlflow.db")

results = []

def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, default=str),
        encoding="utf-8"
    )

for task in (A, B):

    print("\n" + "=" * 60)
    print("TASK:", task)
    print("=" * 60, flush=True)

    x_train, y_train = dataset(task, "train")
    x_val, y_val = dataset(task, "validation")

    base_name = (
        "HistGradientBoostingClassifier"
        if task == A
        else "HistGradientBoostingRegressor"
    )

    prep = build(task, base_name).named_steps["prep"]

    with threadpool_limits(2):
        train = np.asarray(
            prep.fit_transform(x_train, y_train),
            dtype=np.float32
        )

        validation = np.asarray(
            prep.transform(x_val),
            dtype=np.float32
        )

    print("Train:", train.shape)
    print("Validation:", validation.shape)

    metric = "ap" if task == A else "mae"

    baseline_name = read(OUT / "selection.json")[task]

    baseline = read(OUT / f"{task}.json")[baseline_name]

    mlflow.set_experiment(f"MediReturn-FLAML-{task}")

    for budget in (10, 60):

        print(
            f"\nFLAML {task} - {budget}s",
            flush=True
        )

        automl = AutoML()

        start = perf_counter()

        with threadpool_limits(2):

            automl.fit(
                X_train=train,
                y_train=y_train.to_numpy(),
                X_val=validation,
                y_val=y_val.to_numpy(),
                task=task,
                metric=metric,
                time_budget=budget,
                eval_method="holdout",
                estimator_list=[
                    "lgbm",
                    "xgboost",
                    "rf",
                    "extra_tree"
                ],
                n_jobs=2,
                seed=42,
                sample=False,
                retrain_full=False,
                verbose=1,
                log_file_name=str(
                    output / f"flaml_{task}_{budget}s.log"
                )
            )

        elapsed = perf_counter() - start

        estimator = automl.model.estimator

        pipeline = Pipeline([
            ("prep", prep),
            ("model", estimator)
        ])

        pred = automl.predict(validation)

        np.testing.assert_allclose(
            pipeline.predict(x_val),
            pred,
            rtol=1e-6,
            atol=1e-7
        )

        if task == A:

            prob = automl.predict_proba(validation)[:, 1]

            np.testing.assert_allclose(
                pipeline.predict_proba(x_val)[:, 1],
                prob,
                rtol=1e-6,
                atol=1e-7
            )

            scores = {
                "average_precision":
                    m.average_precision_score(y_val, prob),
                "roc_auc":
                    m.roc_auc_score(y_val, prob),
                "accuracy":
                    m.accuracy_score(y_val, pred),
                "precision":
                    m.precision_score(
                        y_val, pred, zero_division=0
                    ),
                "recall":
                    m.recall_score(y_val, pred),
                "f1":
                    m.f1_score(y_val, pred),
                "brier":
                    m.brier_score_loss(y_val, prob)
            }

            # Exploratory threshold analysis.
            # Not an approved clinical threshold.
            precision, recall, thresholds = (
                m.precision_recall_curve(y_val, prob)
            )

            f1 = (
                2 * precision[:-1] * recall[:-1]
                / np.maximum(
                    precision[:-1] + recall[:-1], 1e-12
                )
            )

            index = int(np.argmax(f1))
            threshold = float(thresholds[index])
            adjusted = (prob >= threshold).astype(int)

            scores.update({
                "exploratory_threshold": threshold,
                "exploratory_f1":
                    m.f1_score(y_val, adjusted),
                "exploratory_recall":
                    m.recall_score(y_val, adjusted),
                "exploratory_precision":
                    m.precision_score(
                        y_val, adjusted, zero_division=0
                    ),
                "exploratory_alert_rate":
                    float(adjusted.mean())
            })

            improvement = (
                scores["average_precision"]
                > baseline["average_precision"]
            )

        else:

            scores = {
                "mae":
                    m.mean_absolute_error(y_val, pred),
                "rmse":
                    m.root_mean_squared_error(y_val, pred),
                "r2":
                    m.r2_score(y_val, pred),
                "medae":
                    m.median_absolute_error(y_val, pred)
            }

            improvement = scores["mae"] < baseline["mae"]

        path = models / f"flaml_{task}_{budget}s.joblib"

        joblib.dump(pipeline, path, compress=3)

        restored = joblib.load(path)

        np.testing.assert_allclose(
            restored.predict(x_val.head(100)),
            pipeline.predict(x_val.head(100))
        )

        if task == A:
            np.testing.assert_allclose(
                restored.predict_proba(x_val.head(100)),
                pipeline.predict_proba(x_val.head(100))
            )

        result = {
            "task": task,
            "budget": budget,
            "algorithm": automl.best_estimator,
            "best_config": automl.best_config,
            "elapsed_seconds": elapsed,
            "baseline_improved": bool(improvement),
            "model_path": str(path.relative_to(ROOT)),
            **scores
        }

        with mlflow.start_run(
            run_name=f"FLAML-{budget}s"
        ):
            mlflow.log_params({
                "budget": budget,
                "algorithm": automl.best_estimator,
                "seed": 42,
                "threads": 2
            })

            mlflow.set_tags({
                "task": task,
                "evaluation": "validation",
                "clinical_validation": "false",
                "dataset_sha256":
                    read(LOCK)["diabetic_data.csv"],
                "baseline_improved": str(improvement)
            })

            mlflow.log_metrics({
                k: float(v)
                for k, v in scores.items()
            })

            mlflow.log_metric(
                "elapsed_seconds", elapsed
            )

            mlflow.log_dict(
                json.loads(
                    json.dumps(
                        automl.best_config, default=str
                    )
                ),
                "best_config.json"
            )

            mlflow.log_artifact(str(path))

            result["run_id"] = mlflow.active_run().info.run_id

        results.append(result)

        save_json(
            output / "flaml_results.json",
            results
        )

        pd.DataFrame(results).to_csv(
            output / "flaml_results.csv",
            index=False
        )

        print(json.dumps(result, indent=2, default=str))

        del automl, estimator, pipeline, restored
        gc.collect()

    del train, validation, x_train, x_val, prep
    gc.collect()

print("\nFLAML AUTOML VERIFIED")
print("Completed experiments:", len(results))
