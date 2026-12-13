import subprocess
import joblib
import mlflow

from pathlib import Path
from mlflow import MlflowClient
from src.phase02 import A, B, P, OUT, PRIVATE, LOCK, FEATURES, read

ROOT = Path.cwd()

mlflow.set_tracking_uri("sqlite:///medireturn_mlflow.db")
mlflow.set_registry_uri("sqlite:///medireturn_mlflow.db")

client = MlflowClient()

source = subprocess.check_output(
    ["git", "rev-parse", "fe60f89"],
    text=True
).strip()

for task in (A, B):
    experiment_name = f"MediReturn-{task}"

    experiment = client.get_experiment_by_name(
        experiment_name
    )

    if experiment is None:
        experiment_id = client.create_experiment(
            experiment_name,
            artifact_location=(
                ROOT / "mlartifacts" / task
            ).as_uri()
        )
    else:
        experiment_id = experiment.experiment_id

    results = read(OUT / f"{task}.json")
    selected = read(OUT / "selection.json")[task]

    for name, scores in results.items():

        existing = client.search_runs(
            [experiment_id],
            filter_string=(
                f"tags.algorithm = '{name}' "
                f"AND tags.source_commit = '{source}' "
                "AND attributes.status = 'FINISHED'"
            )
        )

        if existing:
            print("Already logged:", name)
            continue

        pipe = joblib.load(PRIVATE / f"{name}.joblib")

        with mlflow.start_run(
            experiment_id=experiment_id,
            run_name=name
        ):

            mlflow.set_tags({
                "project": "MediReturn AI",
                "task": task,
                "algorithm": name,
                "source_commit": source,
                "evaluation": "validation",
                "selected": str(name == selected),
                "clinical_validation": "false",
                "origin": "imported_phase02_results",
                "dataset_sha256": read(LOCK)["diabetic_data.csv"]
            })

            mlflow.log_params({
                k: str(v)
                for k, v in pipe["model"].get_params().items()
            })

            mlflow.log_metrics({
                k: float(v)
                for k, v in scores.items()
            })

            mlflow.log_dict(
                {
                    "features": FEATURES[task],
                    "seed": P["seed"],
                    "dataset": read(LOCK)
                },
                "configuration.json"
            )

            mlflow.log_artifact(
                str(PRIVATE / f"{name}.joblib"),
                artifact_path="baseline"
            )

            print("Logged:", task, name)

    runs = client.search_runs(
        [experiment_id],
        filter_string=(
            f"tags.source_commit = '{source}' "
            "AND attributes.status = 'FINISHED'"
        )
    )

    print(experiment_name, ":", len(runs), "runs")

    assert {r.data.tags["algorithm"] for r in runs} == set(results)

print("MLFLOW TRACKING VERIFIED")
print("No tracking server required.")
