import joblib
import numpy as np
import pandas as pd
import pytest

from scipy import sparse
from sklearn.base import clone
from sklearn.metrics import average_precision_score, mean_absolute_error
from threadpoolctl import threadpool_limits

from src.phase02 import (
    A, B, P, FEATURES, DATA, RAW, LOCK,
    MODELS, OUT, PRIVATE, PARTS,
    dataset, digest, read, mapping, clean
)
from src.policy import split
from src.baselines import build


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(
        RAW / "diabetic_data.csv",
        keep_default_na=False,
        dtype={"diag_1": str, "diag_2": str, "diag_3": str}
    )


def test_raw_integrity():
    for name, expected in read(LOCK).items():
        assert digest(RAW / name) == expected


def test_prepared_integrity():
    for name, expected in read(OUT / "checksums.json").items():
        folder = PRIVATE if name.endswith("_manifest.csv") else DATA
        assert digest(folder / name) == expected


def test_cohort_eligibility(raw):
    mapping()
    eligible = ~raw.discharge_disposition_id.isin(P["death"])
    assert eligible.sum() == 100114
    assert (~eligible).sum() == 1652
    assert raw.readmitted.eq("<30").sum() == 11357

    manifest = pd.read_csv(PRIVATE / f"{A}_manifest.csv")

    np.testing.assert_array_equal(
        manifest.encounter_id,
        raw.loc[eligible, "encounter_id"]
    )


def test_feature_policy():
    forbidden = {
        "patient_nbr", "encounter_id",
        "readmitted", "race", "gender",
        "weight", "examide", "citoglipton"
    }

    for task in (A, B):
        assert not forbidden.intersection(FEATURES[task])
        assert len(FEATURES[task]) == len(set(FEATURES[task]))

    assert set(FEATURES[B]) == {
        "age",
        "admission_type_id",
        "admission_source_id",
        "number_outpatient",
        "number_emergency",
        "number_inpatient"
    }


def test_missing_values(raw):
    cleaned = clean(raw)

    assert not cleaned.astype(str).eq("?").any().any()

    for column in ("A1Cresult", "max_glu_serum"):
        mask = raw[column].eq("None")
        assert cleaned.loc[mask, column].eq("None").all()


@pytest.mark.parametrize("task", [A, B])
def test_patient_isolation(task):
    manifest = pd.read_csv(PRIVATE / f"{task}_manifest.csv")

    patients = {
        part: set(
            manifest.loc[
                manifest.partition.eq(part), "patient_nbr"
            ]
        )
        for part in PARTS
    }

    assert not patients["train"] & patients["validation"]
    assert not patients["train"] & patients["test"]
    assert not patients["validation"] & patients["test"]

    expected = manifest.patient_nbr.map(split).map({
        "entra\u00eenement": "train",
        "validation": "validation",
        "test": "test"
    })

    assert expected.eq(manifest.partition).all()


@pytest.mark.parametrize("task", [A, B])
@pytest.mark.parametrize("part", ["train", "validation"])
def test_targets_and_schema(task, part, raw):
    x, y = dataset(task, part)

    assert list(x.columns) == FEATURES[task]
    assert len(x) == len(y)
    assert not y.isna().any()

    manifest = pd.read_csv(PRIVATE / f"{task}_manifest.csv")
    ids = manifest.loc[
        manifest.partition.eq(part), "encounter_id"
    ]

    original = raw.set_index("encounter_id").loc[ids]

    if task == A:
        expected = original.readmitted.eq("<30").astype(int)
    else:
        expected = original.time_in_hospital

    np.testing.assert_array_equal(y, expected)


@pytest.mark.parametrize("task", [A, B])
def test_reserved_test_partition(task):
    with pytest.raises(ValueError):
        dataset(task, "test")


@pytest.mark.parametrize("task", [A, B])
def test_packaged_model(task):
    path = MODELS / f"{task}.joblib"
    metadata = read(MODELS / f"{task}_metadata.json")

    assert path.exists()
    assert digest(path) == metadata["sha256"]
    assert metadata["features"] == FEATURES[task]
    assert metadata["reload_exact"] is True

    pipe = joblib.load(path)
    x, y = dataset(task, "validation")

    assert list(pipe.feature_names_in_) == FEATURES[task]

    with threadpool_limits(P["threads"]):
        prediction = pipe.predict(x)

        assert np.isfinite(prediction).all()
        assert len(prediction) == len(y)

        if task == A:
            probability = pipe.predict_proba(x)[:, 1]
            assert np.isfinite(probability).all()
            assert ((probability >= 0) & (probability <= 1)).all()

            score = average_precision_score(y, probability)

            assert score == pytest.approx(
                metadata["validation"]["average_precision"]
            )
        else:
            assert (prediction > 0).all()

            score = mean_absolute_error(y, prediction)

            assert score == pytest.approx(
                metadata["validation"]["mae"]
            )


@pytest.mark.parametrize("task", [A, B])
def test_training_only_preprocessing(task):
    pipe = joblib.load(MODELS / f"{task}.joblib")

    x_train, y_train = dataset(task, "train")
    x_validation, _ = dataset(task, "validation")

    saved = pipe.named_steps["prep"]
    reference = clone(saved)

    with threadpool_limits(P["threads"]):
        reference.fit(x_train, y_train)

        sample = x_validation.head(200)
        actual = saved.transform(sample)
        expected = reference.transform(sample)

    if sparse.issparse(actual):
        actual = actual.toarray()

    if sparse.issparse(expected):
        expected = expected.toarray()

    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("task", [A, B])
def test_unknown_category(task):
    pipe = joblib.load(MODELS / f"{task}.joblib")
    x, _ = dataset(task, "validation")

    sample = x.head(5).copy()
    sample["age"] = "__unknown_category__"

    with threadpool_limits(P["threads"]):
        prediction = pipe.predict(sample)

    assert len(prediction) == 5
    assert np.isfinite(prediction).all()


@pytest.mark.parametrize(
    "task,name",
    [(A, "LogisticRegression"), (B, "Ridge")]
)
def test_reproducible_training(task, name):
    x, y = dataset(task, "train")

    x = x.head(1500)
    y = y.head(1500)

    with threadpool_limits(P["threads"]):
        first = build(task, name).fit(x, y)
        second = build(task, name).fit(x, y)

        np.testing.assert_allclose(
            first.predict(x.head(100)),
            second.predict(x.head(100))
        )


def test_selection_rules():
    selected = read(OUT / "selection.json")

    classification = pd.read_csv(OUT / "classification.csv")
    regression = pd.read_csv(OUT / "regression.csv")

    best = classification.sort_values(
        ["average_precision", "recall", "f1", "brier"],
        ascending=[False, False, False, True]
    ).iloc[0]["model"]

    assert selected[A] == best

    assert selected[B] == regression.loc[
        regression.mae.idxmin(), "model"
    ]
