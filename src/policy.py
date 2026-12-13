"""Politique de disponibilité et partition stable par patient."""
from hashlib import sha256

IDS = {"patient_nbr", "encounter_id"}
TARGETS = {"readmitted", "time_in_hospital"}
ADMISSION = {
    "age", "race", "gender", "admission_type_id", "admission_source_id",
    "number_outpatient", "number_emergency", "number_inpatient",
}
UNCERTAIN = {"weight", "medical_specialty", "payer_code", "diag_1", "diag_2",
             "diag_3", "number_diagnoses"}
MEDS = """metformin repaglinide nateglinide chlorpropamide glimepiride
acetohexamide glipizide glyburide tolbutamide pioglitazone rosiglitazone
acarbose miglitol troglitazone tolazamide examide citoglipton insulin
glyburide-metformin glipizide-metformin glimepiride-pioglitazone
metformin-rosiglitazone metformin-pioglitazone change diabetesMed""".split()
DISCHARGE = set(MEDS) | {"discharge_disposition_id", "num_lab_procedures",
                         "num_procedures", "num_medications", "A1Cresult", "max_glu_serum"}
COLUMNS = IDS | TARGETS | ADMISSION | UNCERTAIN | DISCHARGE
LOS = ADMISSION.copy()
RETURN = ADMISSION | DISCHARGE | {"time_in_hospital"}


def split(patient):
    value = int(sha256(f"medi-v1:{patient}".encode()).hexdigest(), 16) % 100
    return "entraînement" if value < 70 else "validation" if value < 85 else "test"


def audit(name):
    if name in IDS:
        reason = "Identifiant", "Risque de mémorisation"
    elif name == "readmitted":
        reason = "Cible", "Événement futur"
    elif name == "time_in_hospital":
        reason = "Cible", "Durée connue à la sortie uniquement"
    elif name in UNCERTAIN:
        reason = "Incertaine", "Horodatage ou finalisation du codage à vérifier"
    elif name in ADMISSION:
        reason = "Admission", ("Historique antérieur à l'admission" if name.startswith("number")
                               else "Donnée démographique ou administrative d'entrée")
    elif name in DISCHARGE:
        reason = "Sortie", "Bilan du séjour ou décision de sortie, fuite à l'entrée"
    else:
        raise ValueError(name)
    return name, *reason, name in LOS, name in RETURN
