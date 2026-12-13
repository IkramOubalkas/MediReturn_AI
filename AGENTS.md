Act as a senior AI engineer, full-stack developer and MLOps architect.

We are building an advanced fifth-year AI engineering academic project called MediReturn AI.

PROJECT ENVIRONMENT:
- Windows and PowerShell.
- VS Code.
- Current project directory:
  C:\Users\ikram\OneDrive\Desktop\MediReturn_AI
- Python 3.11.9.
- Existing working .venv.
- Git 2.49.0.
- Node.js 24.18.0.
- npm 11.16.0.
- All tools have already been verified.
- Always use the existing virtual environment.
- Do not recreate the project elsewhere.
- No paid cloud services.

PROJECT OBJECTIVE:

Build a professional hospital decision-support website for diabetic patient readmission risk prediction, hospital length-of-stay estimation, patient management and intelligent follow-up, supported by a complete MLOps architecture.

PERMANENT WEBSITE REQUIREMENTS:

The entire website must be in French, including navigation, labels, charts, forms, buttons, notifications and error messages.

The website must have exactly seven main pages:

1. Accueil
2. Tableau de bord
3. Patients
4. Prédictions
5. Suivi des patients
6. Simulation
7. Assistant IA

A secure login page will also be implemented.

Frontend:
- React
- TypeScript
- Vite
- Tailwind CSS
- Professional, modern, responsive hospital design.
- Navy blue, medical green, soft blue and light backgrounds.

Backend:
- FastAPI
- SQLAlchemy
- SQLite

The website must NOT display:
- Model comparisons.
- Training or evaluation metrics.
- AutoML leaderboards.
- Technical XAI charts.
- MLflow experiments.
- DVC information.
- MLOps monitoring.
- Kubernetes administration.
- Technical infrastructure details.

All technical results must be preserved separately for the final academic presentation.

No written academic report is required.
No dedicated Reports page is required.

FINAL FUNCTIONALITIES:

- Prediction of hospital readmission within 30 days.
- Prediction of hospital length of stay.
- Individual and batch predictions.
- Patient management.
- Patient prediction history.
- Hospital analytics dashboard.
- Patient record prioritization for human review.
- Simulated 30-day patient follow-up.
- Automated alerts.
- Similar historical patient profiles.
- What-if simulations.
- Simple French explanations of predictions.
- Probability calibration and uncertainty handling.
- Local conversational RAG assistant using Ollama.
- Secure authentication and role-based access.

MANDATORY COURSE TECHNOLOGIES:

The final project must cover TP01 through TP10 and TP04bis:

- Python
- Pandas
- NumPy
- Scikit-learn
- Git
- DVC
- YAML
- MLflow Tracking
- MLflow Projects
- MLflow Model Registry
- FLAML
- Orange
- Orange Explain
- KNIME
- H2O AutoML
- H2O Flow
- Prefect
- Node-RED
- SHAP
- LIME
- InterpretML
- Explainable Boosting Machine
- Fairlearn
- Feature importance
- Permutation importance
- PDP and ICE
- Counterfactual explanations
- Flask
- FastAPI
- Uvicorn
- pytest
- Docker
- Kubernetes
- kind
- kubectl

Also plan for:
- Evidently or equivalent drift detection.
- Ollama.
- Qwen2.5:3b.
- ChromaDB.
- JWT and RBAC.
- HTTPS.
- API keys.
- Rate limiting.
- Audit logging.
- Champion/challenger validation.
- Automated retraining.
- Model rollback.

PHASE 1 historical scope. Retain these constraints. Consult PROJECT_STATUS.md before starting any new phase. Phase-specific prohibitions apply until the user authorizes later work.

Complete the following tasks directly in the current workspace.

1. Inspect existing files and preserve anything useful.

2. Create a clean project structure with directories for:

   data/raw
   data/processed
   src
   notebooks
   models
   artifacts
   backend
   frontend
   workflows
   lowcode
   deployment
   tests
   scripts
   configs

3. Create AGENTS.md containing all permanent requirements from this prompt so future Codex sessions preserve our decisions.

4. Create a French README.md.

5. Configure a suitable .gitignore. Exclude virtual environments, secrets, raw data, generated databases and large artifacts from ordinary Git tracking.

6. Create a Phase 1 requirements file.

7. Install only the dependencies required for Phase 1 using the existing .venv.

8. Download the official UCI dataset:
   Diabetes 130-US Hospitals for Years 1999-2008.

   Official source:
   https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008

   Official download:
   https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip

9. Create a reproducible and idempotent download script.

10. Validate the ZIP archive and record SHA256 checksums.

11. Extract the original files into data/raw without modifying their contents.

12. Verify the presence of diabetic_data.csv and the official ID mapping file.

13. Perform a complete exploratory data analysis using the actual dataset.

Analyse:
- Dataset dimensions.
- Column names and types.
- Missing values including '?'.
- Duplicate rows and encounters.
- Unique patients.
- Repeated encounters per patient.
- Distribution of readmission classes.
- Binary readmission class imbalance.
- Distribution of hospital length of stay.
- Age distribution.
- Gender distribution.
- Categorical cardinality.
- Numerical distributions.
- Previous hospitalizations.
- Previous emergency visits.
- Medication variables.
- Diagnosis variables.
- Potential data quality issues.
- Potential target leakage.

14. Generate professional EDA figures with French titles and labels.

15. Save real EDA results as JSON, CSV and PNG files under artifacts/phase01_eda for the final presentation.

16. Create a reproducible EDA notebook.

17. Define our two prediction objectives:

MODEL 1:
Binary classification of readmission within 30 days.
Positive class: readmitted == '<30'.
Prediction performed at discharge.

MODEL 2:
Regression of time_in_hospital.
Prediction performed at admission.

18. Create a detailed feature availability audit.

Separate:
- Admission-time features.
- Discharge-time features.
- Features with uncertain availability.
- Identifiers.
- Targets.
- Potential leakage features.

For the length-of-stay model, exclude all features that cannot be confidently established as available at admission.

19. Identify discharge dispositions incompatible with readmission, using the official ID mapping file. Document proposed eligibility exclusions.

20. Establish the patient-level train/validation/test splitting strategy using patient_nbr as a grouping identifier.

Never allow the same patient to appear across different splits.

Never use encounter_id or patient_nbr as predictive input features.

21. Do not invent dates, hospital identifiers or clinical information that are absent from the dataset.

22. Create automated tests for:
- Dataset availability.
- Required columns.
- Valid target values.
- Unique encounter identifiers.
- Dataset integrity.
- Feature leakage rules.
- Reproducible download behavior.

23. Execute all Phase 1 scripts and tests.

24. Fix errors automatically.

25. Initialize Git if necessary and create a Phase 1 commit if Git identity is configured.

26. Create PROJECT_STATUS.md to track all project phases, completed requirements, test evidence and remaining work.

IMPORTANT EXECUTION RULES:

- Work autonomously and efficiently.
- Execute terminal commands yourself.
- Do not simply give instructions.
- Avoid unnecessary confirmation requests.
- Ask permission only when technically necessary.
- Do not fabricate metrics, patient data or results.
- Do not use synthetic data as a substitute for the real dataset.
- Do not modify the original raw dataset.
- Do not train models yet.
- Do not build the frontend yet.
- Do not install all future dependencies yet.
- Preserve evidence for the final presentation.
- Keep all patient-related operational demonstrations academic and simulated.
- Do not claim clinical validation.
- If a command fails, diagnose and fix the problem before continuing.


## Parcours apres detection d'un risque eleve

Le site en francais doit generer une alerte, signaler le
dossier pour examen humain et proposer un programme de
suivi simule sur 30 jours.

Le professionnel valide ou modifie le programme.
Le site permet de planifier les taches, les rendez-vous
et les rappels, puis d'enregistrer le resultat final.

Aucune prescription ni modification autonome de traitement.
Toutes les comparaisons de modeles et metriques techniques
restent reservees a la presentation finale.

Sept pages principales. Aucun rapport PDF obligatoire.
