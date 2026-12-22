# Suivi de MediReturn AI

## Phase 1 terminée

- Structure créée dans le dépôt existant. Environnement .venv conservé. Exigences et exclusions Git enregistrées.
- Source UCI 296 téléchargée, CRC vérifié, trois empreintes conservées dans configs/uci296.json. Originaux hors Git.
- Analyse et notebook exécutés avec les données réelles. 101 766 lignes, 50 colonnes, 71 518 patients, 16 773 patients récurrents, maximum de 40 séjours. Aucun doublon exact ou identifiant de séjour répété.
- 11 357 positifs sur 101 766 séjours (11,16 %). Après exclusion proposée de 1 652 décès, 100 114 séjours et 11,34 % de positifs. Durée moyenne de 4,40 jours, médiane de 4 jours.
- Audit des 50 variables, éligibilité et séparation déterministe documentés dans README.md et artifacts/phase01_eda. Entraînement, validation et test contiennent respectivement 49 944, 10 685 et 10 889 patients distincts.
- Preuves locales sous Python 3.11.9, pip check sans conflit, python -m pytest -q avec 7 tests réussis. Schéma, intégrité, cibles, identifiants, règles de fuite, séparation et relance hors ligne vérifiés. Cellules du notebook exécutées séquentiellement par Python sans serveur Jupyter. Six PNG, dix CSV et un JSON générés.

## Suite proposée, en attente d’autorisation

| Phase | Travail restant |
| --- | --- |
| 2 | Préparation par lot, contrôle qualité, versionnement DVC et YAML |
| 3 | Modèles de référence et AutoML pour les deux objectifs, suivi MLflow |
| 4 | Calibration, incertitude, interprétation, équité, comparaisons et outils visuels |
| 5 | Registre, API, stockage, authentification, rôles et sécurité |
| 6 | Sept pages en français, connexion, parcours simulés et assistant RAG local |
| 7 | Orchestration, dérive, réentraînement, validation champion/challenger et retour arrière |
| 8 | Conteneurs, Kubernetes local, tests intégrés et démonstration académique |

Conserver la liste exhaustive des technologies TP01 à TP10 et TP04bis dans AGENTS.md. Vérifier la correspondance avec les énoncés des TP lors des phases concernées. Aucun entraînement ni développement du site engagé.


## Phase 2 - Validation terminee

- Preparation des deux cohortes terminee.
- Sept classificateurs et six regresseurs entraines.
- Evaluation effectuee uniquement sur la validation.
- Classificateur provisoire : HistGradientBoostingClassifier.
- Average Precision : 0.228767.
- Rappel au seuil par defaut : 0.007009.
- Regression provisoire : DummyRegressor.
- MAE : 2.262066 jours.
- Les deux pipelines ont ete sauvegardes et verifies.
- Les tests des phases 1 et 2 ont reussi.
- Les performances restent insuffisantes pour un usage clinique.
- Calibration, seuils et optimisation AutoML restent a realiser.
- Les donnees de test restent reservees a l'evaluation finale.

Avancement global estime : 22 %.
Prochaine phase : MLflow, Git et DVC.


## Phase 3 - MLOps terminee

- DVC : donnees originales versionnees et sauvegardees.
- Pipeline DVC : prepare, train, evaluate, package.
- Experimentation boosting-110 executee.
- MLflow Tracking : 13 experimentations de reference.
- Model Registry : deux registres et quatre versions.
- Controles de promotion et rollback verifies.
- MLflow Projects : reproductibilite des deux modeles.
- Serving HTTP : deux tests reussis.
- Serveurs temporaires arretes automatiquement.
- Tests automatises : 29/29.
- Cache DVC et stockage local synchronises.

Avancement global estime : 30 %.
Prochaine phase : FLAML et H2O AutoML.


## Phase 4 - AutoML terminee

- FLAML : 4 experimentations.
- H2O : 13 modeles evalues.
- Optimisation MAE : 2 modeles supplementaires.
- Comparaison globale : 32 configurations.
- Classification : HistGradientBoosting V1.
- Average Precision : 0.2287668.
- Seuil exploratoire : 0.1369904.
- Regression : LightGBM MAE V3.
- MAE : 2.2043894 jours.
- Amelioration MAE : 2.55 %.
- Model Registry et rechargement verifies.
- Modeles sauvegardes avec DVC.
- Prototype non valide cliniquement.
- Ensemble de test reserve.

Avancement global estime : 38 %.
Prochaine phase : Orange et KNIME.

## Phase 5 - Orange verifie (KNIME exclu)

- Classification, regression et SHAP global verifies par captures.
- KNIME retire du perimetre a la demande de l utilisateur.
- Avancement estime revise : 43.3 %.
- Les autres widgets Orange Explain du TP08 restent a verifier si requis.

## Phase 6 - XAI Python et H2O verifies

- SHAP global et local.
- LIME et stabilite des explications.
- EBM, MDI et permutation importance.
- PDP, ICE et scenarios contrefactuels.
- Fairlearn et analyse des disparites.
- Modeles monotones et modeles de substitution.
- Demonstration de fuite de donnees rejetee.
- Calibration avec separation par patient.
- Seuil experimental calibre : 0.1427599.
- Recall validation : 0.4240654.
- MAE : 2.2043894 jours.
- Couverture empirique intervalle : 90.89 %.
- Calibration sans amelioration du score Brier.
- H2O XAI verifie.
- Orange : captures archivees.
- KNIME exclu.
- Ensemble de test reserve.
- Prototype non valide cliniquement.
- Tests existants : 29/29.
- Garde-fou Prefect prevu en phase 7.
- Widgets Orange Explain supplementaires a verifier.

Avancement estime : 52 %.
Prochaine phase : Prefect, Node-RED et monitoring.

## Phase 8 - API locale HTTPS verifiee

- Phase 7 : orchestration, rejet, reprise et rollback verifies.
- API locale, reference figee, JWT, RBAC, SQLite, HTTPS, audit et tests.
- Comparaison Flask/FastAPI et chargement unique verifies.
- Non valide cliniquement ; test final reserve.
- Git et GitHub en pause. KNIME exclu.
- Conteneur non-root, comparaison multi-processus et controles Orange supplementaires a finaliser.

## Phase 9 - Interface web et integration HTTPS

- Build React TypeScript, sept pages et connexion.
- Dossiers, historique, tableau de bord, prédictions, CSV, comparaison de profils.
- Liste de revue limitée aux 50 derniers dossiers.
- Assistant, tâches de suivi et profils historiques : phase 10.
- Tests HTTP via proxy HTTPS ; validation visuelle à effectuer.
- Aucun commit ni push. KNIME exclu.

## Phase 10 - Fonctions avancees

- Acces direct local et verification HTTP.
- Plans de suivi simules, explications univariees, profils historiques agreges.
- Assistant documentaire : extraits locaux ; ChromaDB (vecteurs lexicaux).
- Validation visuelle, verification Ollama/Chroma si repli, conteneurs et test final a terminer.
- Aucun commit ni push. KNIME exclu.
