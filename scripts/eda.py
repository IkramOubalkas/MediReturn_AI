"""Analyse descriptive de la cohorte brute, sans apprentissage."""
import json
from io import StringIO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.download import ROOT, RAW, download
from src.policy import COLUMNS, MEDS, audit, split

OUT = ROOT / "artifacts/phase01_eda"
NUM = """time_in_hospital num_lab_procedures num_procedures num_medications
number_outpatient number_emergency number_inpatient number_diagnoses""".split()


def load():
    download()
    df = pd.read_csv(RAW / "diabetic_data.csv", keep_default_na=False,
                     dtype={f"diag_{i}": str for i in range(1, 4)})
    if set(df) != COLUMNS:
        raise ValueError("Schéma inattendu")
    return df


def save(frame, name):
    frame.to_csv(OUT / f"{name}.csv", encoding="utf-8-sig")


def plot(series, file, title, label):
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    bars = ax.bar(range(len(series)), series, width=.69, color="#167d74")
    bars[np.argmax(series.values)].set_color("#163960")
    ax.bar_label(bars, padding=4, fontsize=9)
    ax.set_xticks(range(len(series)), series.index.astype(str), rotation=25 if len(series)>7 else 0)
    ax.set_title(title, loc="left", color="#163960", weight="bold", fontsize=16, pad=18)
    ax.set(xlabel=label, ylabel="Nombre de séjours", ylim=(0, series.max()*1.17))
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#dee7ed")
    ax.set_axisbelow(True)
    fig.savefig(OUT / f"{file}.png", dpi=180)
    plt.close(fig)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = load()
    d = raw.replace(["?", ""], np.nan)
    profile = pd.DataFrame({"type": d.dtypes, "modalités": d.nunique(),
                            "marqueurs_?": raw.eq("?").sum(), "absents": d.isna().sum(),
                            "absents_pct": d.isna().mean()*100})
    save(profile, "colonnes")
    save(d[NUM].describe(percentiles=[.01,.25,.50,.75,.95,.99]).T, "numeriques")
    save(pd.DataFrame(map(audit, d.columns), columns=["variable","disponibilité","motif",
         "durée_autorisée","réadmission_autorisée"]).set_index("variable"), "audit")
    for name, cols in {"medicaments": MEDS, "diagnostics": ["diag_1","diag_2","diag_3"],
                       "frequences": sorted(COLUMNS - {"encounter_id","patient_nbr"})}.items():
        counts = pd.concat({k:d[k].value_counts(dropna=False) for k in cols},
                           names=["variable","valeur"])
        save(pd.DataFrame({"effectif":counts, "pourcentage":counts*100/len(d)}), name)
    visits = d.groupby("patient_nbr").size()
    save(visits.value_counts().sort_index().rename_axis("séjours").rename("patients"), "repetitions")
    y = d.readmitted.eq("<30")
    binary = y.value_counts().sort_index().rename(index={False:"Non", True:"Oui"})
    save(binary.rename("effectif"), "binaire")
    mapping = (RAW/"IDS_mapping.csv").read_text().split("discharge_disposition_id,description")[1]
    codes = pd.read_csv(StringIO(mapping.strip().split("\n,\n")[0]), header=None,
                        names=["code","description"], index_col=0, keep_default_na=False)
    codes["décision"] = np.select([codes.index.isin([11,19,20,21]), codes.index.isin([13,14])],
                                  ["Exclure décès","Analyse de sensibilité hospice"], default="Conserver")
    save(codes.join(pd.crosstab(d.discharge_disposition_id,d.readmitted)).fillna(0), "sorties")
    alive = ~d.discharge_disposition_id.isin([11,19,20,21])
    groups = d.patient_nbr.map(pd.Series(visits.index.map(split), index=visits.index))
    partitions = pd.DataFrame({"patient":d.patient_nbr,"positifs":y,"éligibles":alive,
                               "positifs_éligibles":y & alive,"jours":d.time_in_hospital})
    save(partitions.groupby(groups.rename("lot")).agg(patients=("patient","nunique"),
         séjours=("patient","size"), positifs=("positifs","sum"), éligibles=("éligibles","sum"),
         positifs_éligibles=("positifs_éligibles","sum"), durée_moyenne=("jours","mean")), "partitions")
    stats = dict(sejours=len(d), colonnes=len(d.columns), patients=len(visits),
                 patients_recurrents=int((visits>1).sum()), maximum=int(visits.max()),
                 doublons=int(d.duplicated().sum()), rencontres_repetees=int(d.encounter_id.duplicated().sum()),
                 classes=d.readmitted.value_counts().to_dict(), positifs_pct=100*y.mean(),
                 jours_moyens=d.time_in_hospital.mean(), jours_medians=d.time_in_hospital.median(),
                 deces=int((~alive).sum()), deces_positifs=int((~alive & y).sum()),
                 hospice=int(d.discharge_disposition_id.isin([13,14]).sum()),
                 eligibles=int(alive.sum()), taux_eligible_pct=100*y[alive].mean(),
                 absents=profile.absents[profile.absents>0].to_dict())
    (OUT/"resume.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    plot(binary, "binaire", "Réadmission avant 30 jours", "Événement enregistré")
    plot(d.readmitted.value_counts().rename({"NO":"Aucune enregistrée",">30":"Plus de 30 jours",
         "<30":"Moins de 30 jours"}), "classes", "Réadmissions enregistrées", "Classe UCI")
    plot(d.age.value_counts().sort_index(), "age", "Âge lors du séjour", "Tranche d’âge (ans)")
    plot(d.gender.value_counts().rename({"Male":"Homme","Female":"Femme","Unknown/Invalid":"Inconnu ou invalide"}),
         "genre", "Genre enregistré", "Genre")
    plot(d.time_in_hospital.value_counts().sort_index(), "duree", "Durée du séjour hospitalier", "Jours")
    plot(profile.absents[profile.absents>0].rename({"weight":"Poids","race":"Origine","payer_code":"Payeur",
         "medical_specialty":"Spécialité","diag_1":"Diagnostic 1","diag_2":"Diagnostic 2","diag_3":"Diagnostic 3"}
         ).sort_values(ascending=False), "absences", "Données manquantes", "Variable")
    return stats


if __name__ == "__main__":
    print(run())
