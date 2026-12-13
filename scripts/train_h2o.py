import gc
import json
import psutil
import h2o
import mlflow
import numpy as np
import pandas as pd

from time import perf_counter
from h2o.automl import H2OAutoML
from h2o.backend import H2OLocalServer
from h2o.estimators.gbm import H2OGradientBoostingEstimator
from sklearn import metrics as m

from src.phase02 import (
    A, B, P, ROOT, OUT, LOCK, FEATURES, dataset, read
)

output = ROOT / "artifacts/phase04_automl"
models = ROOT / "models/phase04/h2o"

output.mkdir(parents=True, exist_ok=True)
models.mkdir(parents=True, exist_ok=True)

mlflow.set_tracking_uri("sqlite:///medireturn_mlflow.db")

results = []

def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, default=str),
        encoding="utf-8"
    )

def convert(x, task, y=None):
    data = x.copy()
    types = {}

    for col in FEATURES[task]:
        if col in P["numeric"]:
            data[col] = pd.to_numeric(
                data[col], errors="coerce"
            ).astype(float)
            types[col] = "real"
        else:
            data[col] = (
                "cat_" + data[col].fillna(
                    "__MISSING__"
                ).astype(str)
            )
            types[col] = "enum"

    if y is not None:
        data["target"] = y.to_numpy()
        types["target"] = "int"

    frame = h2o.H2OFrame(
        data,
        column_types=types
    )

    if y is not None and task == A:
        frame["target"] = frame["target"].asfactor()
        assert frame["target"].levels()[0] == ["0", "1"]

    return frame

def evaluate(model, frame, y, task):

    start = perf_counter()

    prediction = model.predict(frame).as_data_frame()

    elapsed = perf_counter() - start

    if task == A:
        prob = prediction["p1"].to_numpy()
        pred = (prob >= 0.5).astype(int)

        precision, recall, thresholds = (
            m.precision_recall_curve(y, prob)
        )

        f1 = (
            2 * precision[:-1] * recall[:-1]
            / np.maximum(
                precision[:-1] + recall[:-1], 1e-12
            )
        )

        i = int(np.argmax(f1))
        threshold = float(thresholds[i])
        adjusted = (prob >= threshold).astype(int)

        scores = {
            "average_precision":
                m.average_precision_score(y, prob),
            "roc_auc":
                m.roc_auc_score(y, prob),
            "accuracy":
                m.accuracy_score(y, pred),
            "recall":
                m.recall_score(y, pred),
            "precision":
                m.precision_score(y, pred, zero_division=0),
            "f1":
                m.f1_score(y, pred),
            "brier":
                m.brier_score_loss(y, prob),
            "exploratory_threshold": threshold,
            "exploratory_recall":
                m.recall_score(y, adjusted),
            "exploratory_f1":
                m.f1_score(y, adjusted),
            "exploratory_precision":
                m.precision_score(
                    y, adjusted, zero_division=0
                ),
            "exploratory_alert_rate":
                float(adjusted.mean())
        }

    else:
        pred = prediction["predict"].to_numpy()

        scores = {
            "mae":
                m.mean_absolute_error(y, pred),
            "rmse":
                m.root_mean_squared_error(y, pred),
            "r2":
                m.r2_score(y, pred),
            "medae":
                m.median_absolute_error(y, pred)
        }

    scores["predict_seconds"] = elapsed

    return scores

free_ram = psutil.virtual_memory().available / 1024**3

print("Available RAM:", round(free_ram, 2), "GB")

if free_ram < 2.3:
    raise SystemExit(
        "Close unused applications and rerun this script."
    )

server = H2OLocalServer.start(
    port="54331+",
    nthreads=2,
    max_mem_size=1500 * 1024**2,
    min_mem_size=256 * 1024**2,
    bind_to_localhost=True
)

try:
    h2o.connect(server=server)
    h2o.no_progress()

    print("H2O version:", h2o.__version__)
    print("H2O connection established.")

    for task in (A, B):

        print("\n" + "=" * 60)
        print("H2O AUTOML:", task, flush=True)
        print("=" * 60)

        x_train, y_train = dataset(task, "train")
        x_val, y_val = dataset(task, "validation")

        train = convert(x_train, task, y_train)
        validation = convert(x_val, task, y_val)

        val_features = validation[FEATURES[task]]

        sort_metric = "AUCPR" if task == A else "MAE"

        aml = H2OAutoML(
            max_models=6,
            max_runtime_secs=90,
            max_runtime_secs_per_model=35,
            seed=42,
            nfolds=0,
            include_algos=["GBM", "DRF", "GLM"],
            sort_metric=sort_metric,
            stopping_metric=sort_metric,
            project_name=f"medireturn_{task}"
        )

        start = perf_counter()

        aml.train(
            x=FEATURES[task],
            y="target",
            training_frame=train,
            validation_frame=validation,
            leaderboard_frame=validation
        )

        elapsed = perf_counter() - start

        leaderboard = aml.leaderboard.as_data_frame()

        print(leaderboard.to_string(index=False))

        leaderboard.to_csv(
            output / f"h2o_leaderboard_{task}.csv",
            index=False
        )

        candidates = [
            h2o.get_model(mid)
            for mid in leaderboard["model_id"]
        ]

        if task == B:
            print("\nTraining MAE-oriented GBM")

            median_model = H2OGradientBoostingEstimator(
                model_id="GBM_Laplace_duration",
                distribution="laplace",
                ntrees=100,
                max_depth=4,
                learn_rate=0.05,
                min_rows=30,
                seed=42,
                max_runtime_secs=45
            )

            median_model.train(
                x=FEATURES[task],
                y="target",
                training_frame=train,
                validation_frame=validation
            )

            candidates.append(median_model)

        baseline_name = read(
            OUT / "selection.json"
        )[task]

        baseline = read(
            OUT / f"{task}.json"
        )[baseline_name]

        mlflow.set_experiment(
            f"MediReturn-H2O-{task}"
        )

        task_results = []

        for candidate in candidates:

            scores = evaluate(
                candidate,
                val_features,
                y_val,
                task
            )

            metric = (
                "average_precision" if task == A
                else "mae"
            )

            improved = (
                scores[metric] > baseline[metric]
                if task == A
                else scores[metric] < baseline[metric]
            )

            with mlflow.start_run(
                run_name=candidate.model_id
            ):
                mlflow.log_params({
                    "algorithm": candidate.algo,
                    "seed": 42,
                    "nfolds": 0,
                    "automl_budget": 90
                })

                mlflow.set_tags({
                    "task": task,
                    "evaluation": "validation",
                    "clinical_validation": "false",
                    "dataset_sha256":
                        read(LOCK)["diabetic_data.csv"]
                })

                mlflow.log_metrics(scores)

                run_id = mlflow.active_run().info.run_id

            result = {
                "task": task,
                "algorithm": candidate.algo,
                "model_id": candidate.model_id,
                "automl_leader":
                    candidate.model_id == aml.leader.model_id,
                "baseline_improved": bool(improved),
                "run_id": run_id,
                **scores
            }

            task_results.append(result)

        metric = (
            "average_precision" if task == A
            else "mae"
        )

        best = sorted(
            task_results,
            key=lambda r: r[metric],
            reverse=(task == A)
        )[0]

        best_model = h2o.get_model(best["model_id"])

        before = best_model.predict(
            val_features.head(100)
        ).as_data_frame()

        path = h2o.save_model(
            model=best_model,
            path=str(models),
            force=True
        )

        restored = h2o.load_model(path)

        after = restored.predict(
            val_features.head(100)
        ).as_data_frame()

        column = "p1" if task == A else "predict"

        np.testing.assert_allclose(
            before[column],
            after[column],
            rtol=1e-7,
            atol=1e-9
        )

        best["model_path"] = str(
            ROOT.joinpath(path).relative_to(ROOT)
        )

        best["reload_verified"] = True

        mlflow.MlflowClient().log_artifact(
            best["run_id"], path
        )

        save_json(
            output / f"h2o_best_{task}.json",
            best
        )

        print("\nBEST H2O MODEL")
        print(json.dumps(best, indent=2))
        print("AutoML elapsed:", elapsed)

        results.extend(task_results)

        save_json(
            output / "h2o_results.json",
            results
        )

        pd.DataFrame(results).to_csv(
            output / "h2o_results.csv",
            index=False
        )

        h2o.remove_all()
        del train, validation, val_features
        del x_train, x_val, candidates, aml
        gc.collect()

finally:
    server.shutdown()

print("\nH2O AUTOML VERIFIED")
print("Completed models:", len(results))
print("Local H2O server stopped.")
