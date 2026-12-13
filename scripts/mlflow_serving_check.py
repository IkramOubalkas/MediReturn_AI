import json
import socket
import subprocess
import sys
import tempfile
import time

from pathlib import Path

import mlflow
import numpy as np
import requests

from src.phase02 import A, B, dataset

mlflow.set_tracking_uri("sqlite:///medireturn_mlflow.db")
mlflow.set_registry_uri("sqlite:///medireturn_mlflow.db")

cli = Path(sys.executable).with_name("mlflow.exe")

session = requests.Session()
session.trust_env = False

results = {}

for task, name in [
    (A, "medireturn-readmission"),
    (B, "medireturn-duration")
]:
    uri = f"models:/{name}@reference"

    x, _ = dataset(task, "validation")
    sample = x.head(5)

    expected = mlflow.pyfunc.load_model(uri).predict(sample)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    url = f"http://127.0.0.1:{port}"

    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(
            [
                str(cli),
                "models", "serve",
                "--model-uri", uri,
                "--env-manager", "local",
                "--host", "127.0.0.1",
                "--port", str(port)
            ],
            stdout=log,
            stderr=subprocess.STDOUT
        )

        try:
            deadline = time.monotonic() + 120

            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("Serving process exited")

                try:
                    response = session.get(
                        url + "/ping", timeout=2
                    )
                    if response.status_code == 200:
                        break
                except requests.RequestException:
                    pass

                time.sleep(1)
            else:
                raise RuntimeError("Serving startup timeout")

            payload = {
                "dataframe_split": json.loads(
                    sample.to_json(orient="split")
                )
            }

            response = session.post(
                url + "/invocations",
                json=payload,
                timeout=60
            )

            response.raise_for_status()

            prediction = np.asarray(
                response.json()["predictions"]
            )

            np.testing.assert_allclose(
                prediction, expected,
                rtol=1e-7, atol=1e-9
            )

            results[task] = {
                "model": uri,
                "http_status": response.status_code,
                "samples": len(sample),
                "prediction_parity": True
            }

            print(name, "HTTP 200 - VERIFIED")

        except Exception:
            log.seek(0)
            print(log.read().decode(
                "utf-8", errors="replace"
            ))
            raise

        finally:
            if process.poll() is None:
                subprocess.run(
                    [
                        "taskkill", "/PID",
                        str(process.pid), "/T", "/F"
                    ],
                    capture_output=True
                )

                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

            print("Serving process stopped")

folder = Path("artifacts/phase03_mlops")
folder.mkdir(parents=True, exist_ok=True)

(folder / "serving_verification.json").write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)

print("MLFLOW SERVING VERIFIED")
