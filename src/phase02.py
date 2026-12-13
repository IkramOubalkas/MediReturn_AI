"""Deterministic preparation. No statistics learned from the full cohort."""
import csv
import hashlib
import json
import pandas as pd
import yaml
from scripts.download import ROOT, RAW, LOCK
from src.policy import split, RETURN

P = yaml.safe_load((ROOT/"params.yaml").read_text(encoding="utf-8-sig"))
DATA = ROOT/"data/processed/phase02"
OUT = ROOT/"artifacts/phase02_baselines"
PRIVATE = OUT/"private"
MODELS = ROOT/"models/phase02"
A, B = "classification", "regression"
FEATURES = {A: P["admission"] + P["discharge_extra"], B: P["admission"]}
TARGET = {A: "readmitted == '<30'", B: "time_in_hospital"}
WHEN = {A: "sortie", B: "admission"}
PARTS = ("train", "validation", "test")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def mapping():
    codes = {}
    for key, description, *_ in csv.reader((RAW/"IDS_mapping.csv").read_text().splitlines()):
        if key.endswith("_id"):
            group = codes[key] = {}
        elif key:
            group[key] = description.strip()
    dispositions = codes["discharge_disposition_id"]
    for rule, word in [("death", "Expired"), ("hospice", "Hospice")]:
        if {int(i) for i, text in dispositions.items() if text.startswith(word)} != set(P[rule]):
            raise ValueError(rule)
    return codes


def clean(raw):
    d = raw.replace(["?", ""], float("nan")).copy()
    d["gender"] = d.gender.replace("Unknown/Invalid", "Unknown")
    for name, codes in mapping().items():
        valid = [k for k,v in codes.items() if v not in
                 ("NULL", "Unknown/Invalid", "Not Mapped", "Not Available")]
        s = d[name].astype(str)
        d[name] = s.where(s.isin(valid), "Unknown")
    for name in ("diag_1","diag_2","diag_3"):
        d[name] = d[name].astype("category")
    return d


def prepare():
    for folder in (DATA, PRIVATE, MODELS):
        folder.mkdir(parents=True, exist_ok=True)
    for name, expected in read(LOCK).items():
        if digest(RAW/name) != expected:
            raise ValueError(name)
    if set(FEATURES[A]) - (RETURN - {"race","gender","examide","citoglipton"}):
        raise ValueError("Forbidden discharge feature")
    if set(FEATURES[B]) != {"age","admission_type_id","admission_source_id",
                            "number_outpatient","number_emergency","number_inpatient"}:
        raise ValueError("Unsafe admission schema")
    raw = pd.read_csv(RAW/"diabetic_data.csv", keep_default_na=False,
                      dtype={f"diag_{i}":str for i in range(1,4)})
    d = clean(raw)
    part = raw.patient_nbr.map(split).map({"entraînement":"train","test":"test","validation":"validation"})
    eligible = ~raw.discharge_disposition_id.isin(P["death"])
    if part.isna().any() or eligible.sum() != 100114:
        raise ValueError("Unexpected cohort")
    audit = d[["encounter_id","patient_nbr","race","gender","age"]].copy()
    audit["hospice"] = raw.discharge_disposition_id.isin(P["hospice"])
    audit["partition"] = part
    stats = dict(raw=len(raw), excluded=int((~eligible).sum()), hospice=int(audit.hospice.sum()),
                 unknown={k:int((d[k]=="Unknown").sum()) for k in [*mapping(),"gender"]})
    hashes = {}
    for task in FEATURES:
        rows = eligible if task == A else part.notna()
        target = raw.readmitted.eq("<30").astype(int) if task == A else raw.time_in_hospital
        stats[task] = {"patients":raw.patient_nbr[rows].nunique(), "rows":int(rows.sum())}
        manifest = PRIVATE/f"{task}_manifest.csv"
        audit[rows].to_csv(manifest,index=False)
        hashes[manifest.name] = digest(manifest)
        for subset in PARTS:
            mask = rows & part.eq(subset)
            y = target[mask].rename("target")
            stats[task][subset] = dict(n=len(y), patients=raw.patient_nbr[mask].nunique(),
                                       mean=y.mean(), counts=y.value_counts().sort_index().to_dict())
            for key, obj in [("X",d.loc[mask,FEATURES[task]]),("y",y)]:
                path = DATA/f"{task}_{subset}_{key}.csv"
                obj.to_csv(path,index=False)
                hashes[path.name] = digest(path)
    write(OUT/"checksums.json",hashes)
    write(OUT/"schemas.json",FEATURES)
    write(OUT/"preparation.json",stats)
    print(stats)


def dataset(task, subset):
    if subset not in ("train","validation"):
        raise ValueError("Partition réservée")
    def load(key):
        path = DATA/f"{task}_{subset}_{key}.csv"
        if digest(path) != read(OUT/"checksums.json")[path.name]:
            raise ValueError(path)
        return pd.read_csv(path,keep_default_na=False,na_values=[""],
                           dtype={k:str for k in FEATURES[task] if k not in P["numeric"]})
    return load("X"), load("y").target
