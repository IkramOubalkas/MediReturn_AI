import mlflow
import numpy as np

from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error
)
from threadpoolctl import threadpool_limits

from src.baselines import build
from src.phase02 import (
    A, B, P, OUT, LOCK, dataset, read
)

selection = read(OUT / "selection.json")

with mlflow.start_run():
    mlflow.set_tags({
        "project": "MediReturn AI",
        "evaluation": "validation",
        "clinical_validation": "false",
        "dataset_sha256": read(LOCK)["diabetic_data.csv"]
    })

    for task in (A, B):
        name = selection[task]

        with mlflow.start_run(
            run_name=name,
            nested=True
        ):
            x_train, y_train = dataset(task, "train")
            x_val, y_val = dataset(task, "validation")

            with threadpool_limits(P["threads"]):
                model = build(task, name)
                model.fit(x_train, y_train)

                if task == A:
                    metric = "average_precision"
                    score = average_precision_score(
                        y_val,
                        model.predict_proba(x_val)[:, 1]
                    )
                else:
                    metric = "mae"
                    score = mean_absolute_error(
                        y_val, model.predict(x_val)
                    )

            expected = read(
                OUT / f"{task}.json"
            )[name][metric]

            np.testing.assert_allclose(
                score, expected, rtol=1e-7, atol=1e-9
            )

            mlflow.log_param("algorithm", name)
            mlflow.log_param("task", task)
            mlflow.log_param("seed", P["seed"])
            mlflow.log_metric(metric, score)

            print(task, name, metric, score)
            print("Reproducibility verified")

print("MLFLOW PROJECT VERIFIED")
