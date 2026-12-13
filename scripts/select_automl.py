import json
import hashlib
import joblib
import mlflow
import mlflow.sklearn
import numpy as np

from importlib.metadata import version
from mlflow import MlflowClient
from mlflow.models import infer_signature
from threadpoolctl import threadpool_limits

from src.phase02 import (
    A, B, ROOT, OUT, FEATURES, dataset, read
)

output = ROOT / "artifacts/phase04_automl"

mlflow.set_tracking_uri("sqlite:///medireturn_mlflow.db")
mlflow.set_registry_uri("sqlite:///medireturn_mlflow.db")

client = MlflowClient()

name = "medireturn-duration"

results = read(output / "mae_optimization.json")

best = min(results, key=lambda r: r["mae"])

baseline = read(OUT / "regression.json")["DummyRegressor"]

assert best["algorithm"] == "LightGBM_MAE"
assert best["mae"] < baseline["mae"]

path = ROOT / best["model_path"]

checksum = hashlib.sha256(path.read_bytes()).hexdigest()

pipeline = joblib.load(path)

x, y = dataset(B, "validation")

sample = x.head(100)

with threadpool_limits(2):
    expected = pipeline.predict(sample)

signature = infer_signature(sample, expected)

existing = [
    v for v in client.search_model_versions(
        f"name = '{name}'"
    )
    if v.tags.get("model_sha256") == checksum
]

if existing:
    new_version = int(existing[0].version)

else:
    mlflow.set_experiment("MediReturn-final-selection")

    with mlflow.start_run(run_name="LightGBM-MAE-selection"):

        mlflow.log_metrics({
            k: float(best[k])
            for k in ("mae", "rmse", "r2", "medae")
        })

        mlflow.set_tags({
            "source_run_id": best["run_id"],
            "clinical_validation": "false",
            "evaluation": "validation",
            "selection_metric": "mae"
        })

        info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=signature,
            serialization_format="cloudpickle",
            pip_requirements=[
                f"{p}=={version(p)}"
                for p in [
                    "mlflow",
                    "scikit-learn",
                    "lightgbm",
                    "numpy",
                    "pandas",
                    "scipy",
                    "joblib",
                    "cloudpickle"
                ]
            ]
        )

        registered = mlflow.register_model(
            info.model_uri, name
        )

        new_version = int(registered.version)

        for key, value in {
            "algorithm": "LightGBM_MAE",
            "model_sha256": checksum,
            "clinical_validation": "false",
            "selection_metric": "mae"
        }.items():
            client.set_model_version_tag(
                name, new_version, key, value
            )

restored = mlflow.pyfunc.load_model(
    f"models:/{name}/{new_version}"
)

with threadpool_limits(2):
    np.testing.assert_allclose(
        restored.predict(sample),
        expected
    )

client.set_registered_model_alias(
    name, "previous_reference", 1
)

client.set_registered_model_alias(
    name, "reference", new_version
)

assert int(
    client.get_model_version_by_alias(
        name, "reference"
    ).version
) == new_version

classification = client.get_model_version_by_alias(
    "medireturn-readmission", "reference"
)

assert classification.tags["algorithm"] == (
    "HistGradientBoostingClassifier"
)

threshold = read(output / "baseline_threshold.json")

selection = {
    "evaluation": "validation",
    "clinical_validation": False,
    "classification": {
        "algorithm": "HistGradientBoostingClassifier",
        "registry": "medireturn-readmission",
        "version": int(classification.version),
        "model_path": "models/phase02/classification.joblib",
        "features": FEATURES[A],
        **threshold
    },
    "regression": {
        **best,
        "registry": name,
        "version": new_version,
        "features": FEATURES[B],
        "previous_mae": baseline["mae"],
        "mae_improvement_pct": (
            100 * (baseline["mae"] - best["mae"])
            / baseline["mae"]
        ),
        "model_sha256": checksum
    }
}

(output / "selected_models.json").write_text(
    json.dumps(selection, indent=2),
    encoding="utf-8"
)

print(json.dumps(selection, indent=2))
print("MODEL SELECTION VERIFIED")
print("Registry version:", new_version)

