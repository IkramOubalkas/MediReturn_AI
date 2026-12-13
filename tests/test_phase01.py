import io
import json
import pytest
from scripts import download as dl
from scripts.eda import load
from src.policy import COLUMNS, IDS, LOS, RETURN, UNCERTAIN, split


@pytest.fixture(scope="module")
def data():
    return load()


def test_integrity():
    assert dl.LOCK.exists()
    assert all((dl.RAW / name).is_file() for name in dl.FILES)
    assert dl.download() == json.loads(dl.LOCK.read_text())


def test_schema(data):
    assert data.shape == (101766, 50)
    assert set(data) == COLUMNS


def test_targets(data):
    assert set(data.readmitted) == {"NO", "<30", ">30"}
    assert data.time_in_hospital.between(1, 14).all()


def test_ids(data):
    assert data.encounter_id.is_unique
    assert data.patient_nbr.nunique() == 71518


def test_policy():
    assert LOS == {"age","gender","race","admission_type_id","admission_source_id",
                   "number_emergency","number_inpatient","number_outpatient"}
    assert not (LOS | RETURN) & (IDS | UNCERTAIN | {"readmitted"})
    assert "time_in_hospital" in RETURN


def test_groups(data):
    groups = data.patient_nbr.map(split)
    assert groups.groupby(data.patient_nbr).nunique().max() == 1
    assert groups.equals(data.patient_nbr.iloc[::-1].map(split).iloc[::-1])
    assert set(groups) == {"entraînement","validation","test"}


def test_download(tmp_path, monkeypatch):
    payload = (dl.RAW / "uci296.zip").read_bytes()
    monkeypatch.setattr(dl, "urlopen", lambda *a, **kw: io.BytesIO(payload))
    expected = dl.download(tmp_path)
    before = {p:p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    monkeypatch.setattr(dl, "urlopen", lambda *a, **kw: pytest.fail("accès réseau"))
    assert dl.download(tmp_path) == expected
    assert all(p.stat().st_mtime_ns == t for p,t in before.items())
    mapping = tmp_path / "IDS_mapping.csv"
    mapping.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        dl.download(tmp_path)
    assert mapping.read_bytes() == b"corrupt"
