# MediReturn AI

Projet académique de cinquième année. L’objectif est de simuler une aide à la décision hospitalière. Aucune validation clinique. La phase 1 couvre les données et leur exploration, sans modèle ni interface.

## Reproduire sous PowerShell

Depuis la racine du dépôt avec Python 3.11.9 et le virtualenv existant, exécuter les commandes suivantes.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-phase01.txt
.\.venv\Scripts\python.exe scripts/download.py
.\.venv\Scripts\python.exe -m scripts.eda
.\.venv\Scripts\python.exe -m pytest -q
```

Le premier téléchargement utilise [UCI 296, Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008) de Beata Strack et coll., [DOI](https://doi.org/10.24432/C5230J), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Conserver configs/uci296.json, référence SHA-256 calculée au premier téléchargement HTTPS. La vérification CRC et les empreintes protègent les relances. Un fichier différent bloque l’opération. Les originaux restent dans data/raw hors Git.

Le notebook notebooks/01_eda.ipynb réutilise le module d’analyse. Dans VS Code, choisir le noyau de .venv si Jupyter et ipykernel sont disponibles. La commande en ligne suffit pour régénérer tous les résultats sans Jupyter.

## Lire les résultats

Dans [artifacts/phase01_eda](artifacts/phase01_eda), consulter resume.json et les six graphiques puis colonnes.csv, numeriques.csv, frequences.csv et repetitions.csv. Les tableaux medicaments.csv et diagnostics.csv détaillent les modalités. Les pourcentages portent sur les séjours bruts sauf mention explicite. Les marqueurs ? et les champs vides indiquent une absence. La modalité None des analyses biologiques indique un examen non effectué et reste distincte. Vérifier les codes administratifs NULL, non mappés ou inconnus avant encodage.

La tranche de 70 à moins de 80 ans domine avec 26 068 séjours. Trois genres sont inconnus ou invalides. Le poids manque dans près de 97 % des cas. Les antécédents hospitaliers et les passages aux urgences ont une médiane nulle, avec des maxima de 21 et 76. Vérifier ces extrêmes sans les supprimer automatiquement. L’insuline est codée stable dans 30 849 séjours. Inscrire les diagnostics comme codes catégoriels, y compris les codes alphanumériques. Écarter les constantes examide et citoglipton lors de la préparation future.

## Contrat de prédiction

- À la sortie, prédire readmitted == '<30'. NO et >30 forment la classe négative. NO ne garantit pas l’absence de réadmission hors du réseau. D’après IDS_mapping.csv, exclure les décès 11, 19, 20 et 21 uniquement pour cette cible. Les 771 sorties en hospice 13 et 14 restent possibles pour une réadmission. Comparer ultérieurement avec et sans elles. Examiner séparément transferts et séjours non terminés avant tout déploiement simulé. Voir sorties.csv.
- À l’admission, prédire time_in_hospital en jours sur la cohorte entière. Seuls âge, genre, origine enregistrée, type et source d’admission et trois compteurs de recours antérieurs sont autorisés. Vérifier la disponibilité effective des historiques et évaluer l’équité des variables sensibles avant usage. Exclure toute information du séjour en cours, notamment actes, traitements, résultats, orientation de sortie et durée. Le payeur, la spécialité, le poids et les diagnostics restent incertains pour les deux modèles. Voir audit.csv pour les 50 décisions. Une autorisation temporelle ne signifie pas sélection définitive.
- Ne jamais utiliser les deux identifiants en entrée. src/policy.py affecte chaque patient selon SHA-256 de medi-v1: suivi du patient_nbr décimal, modulo 100. Les intervalles [0,70), [70,85) et [85,100) correspondent à entraînement, validation et test. Appliquer la même fonction avant filtrage pour les deux tâches. Ajuster les transformations sur l’entraînement seul. Réserver la validation aux choix et à la calibration, le test à l’évaluation finale. Le profil descriptif global ne constitue pas une évaluation. Sans dates ni identifiants de centre, aucune validation chronologique ou interhospitalière n’est démontrable.

Les résultats techniques restent séparés du futur site. Voir AGENTS.md pour les exigences permanentes et PROJECT_STATUS.md pour le suivi.
