import joblib
import mlflow
import mlflow.sklearn
import numpy as np

from mlflow import MlflowClient
from mlflow.models import infer_signature
from threadpoolctl import threadpool_limits
from src.phase02 import A, B, P, PRIVATE, OUT, dataset, read

mlflow.set_tracking_uri("sqlite:///medireturn_mlflow.db")
mlflow.set_registry_uri("sqlite:///medireturn_mlflow.db")

client = MlflowClient()

registry = {
    A: (
        "medireturn-readmission",
        "HistGradientBoostingClassifier",
        "Balanced",
        "average_precision"
    ),
    B: (
        "medireturn-duration",
        "DummyRegressor",
        "HistGradientBoostingRegressor",
        "mae"
    )
}

for task, config in registry.items():
    name, reference, challenger, metric = config

    mlflow.set_experiment(f"MediReturn-registry-{task}")

    x, _ = dataset(task, "validation")
    sample = x.head(100)

    versions = {}
    scores = read(OUT / f"{task}.json")

    for algorithm in (reference, challenger):
        pipe = joblib.load(
            PRIVATE / f"{algorithm}.joblib"
        )

        method = "predict_proba" if task == A else "predict"

        with threadpool_limits(P["threads"]):
            expected = getattr(pipe, method)(sample)

        signature = infer_signature(sample, expected)

        existing = [
            v for v in client.search_model_versions(
                f"name = '{name}'"
            )
            if v.tags.get("algorithm") == algorithm
        ]

        if existing:
            version = int(existing[0].version)
        else:
            with mlflow.start_run(run_name=algorithm):
                mlflow.log_metrics(scores[algorithm])

                mlflow.set_tags({
                    "algorithm": algorithm,
                    "clinical_validation": "false",
                    "evaluation": "validation"
                })

                info = mlflow.sklearn.log_model(
                    pipe,
                    name="model",
                    signature=signature,
                    pyfunc_predict_fn=method,
                    serialization_format="cloudpickle",
                    pip_requirements=[
                        "mlflow==3.18.1",
                        "scikit-learn==1.7.2",
                        "numpy==2.2.6",
                        "pandas==2.3.3",
                        "scipy==1.15.3"
                    ]
                )

                registered = mlflow.register_model(
                    info.model_uri, name
                )

                version = int(registered.version)

                client.set_model_version_tag(
                    name, version, "algorithm", algorithm
                )

                client.set_model_version_tag(
                    name, version,
                    "clinical_validation", "false"
                )

        versions[algorithm] = version

        restored = mlflow.pyfunc.load_model(
            f"models:/{name}/{version}"
        )

        with threadpool_limits(P["threads"]):
            np.testing.assert_allclose(
                restored.predict(sample), expected
            )

        print(name, "version", version, algorithm)

    reference_version = versions[reference]
    challenger_version = versions[challenger]

    client.set_registered_model_alias(
        name, "reference", reference_version
    )

    client.set_registered_model_alias(
        name, "challenger", challenger_version
    )

    old = scores[reference][metric]
    new = scores[challenger][metric]

    accepted = new > old if task == A else new < old

    print("Reference:", old)
    print("Challenger:", new)
    print("Quality gate:", "ACCEPTED" if accepted else "REJECTED")

    if accepted:
        client.set_registered_model_alias(
            name, "reference", challenger_version
        )

    client.set_registered_model_alias(
        name, "demo", reference_version
    )

    client.set_registered_model_alias(
        name, "demo", challenger_version
    )

    assert int(
        client.get_model_version_by_alias(
            name, "demo"
        ).version
    ) == challenger_version

    print("Demo promotion verified")

    client.set_registered_model_alias(
        name, "demo", reference_version
    )

    assert int(
        client.get_model_version_by_alias(
            name, "demo"
        ).version
    ) == reference_version

    print("Rollback verified")

print("MLFLOW REGISTRY VERIFIED")
