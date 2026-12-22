# MediReturn AI — Orange (canvas unique)

Extraire ce ZIP dans le dossier racine MediReturn_AI. Depuis PowerShell :

```powershell
cd "$env:USERPROFILE\OneDrive\Desktop\MediReturn_AI\MediReturn_Orange"
powershell -NoProfile -ExecutionPolicy Bypass -File .\PREPARER.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\OUVRIR.ps1
```

Le script utilise le Python du projet existant. Il recrée les fichiers train/validation depuis le pipeline de phase 2, sans exporter le test final, puis génère le canvas combiné avec les chemins locaux. Les workflows individuels sont conservés uniquement en secours. Ouvrir uniquement MediReturn_Orange_Complet.ows pour voir les trois sections ensemble. Si Explain Model manque, installer Orange3-Explain via Options > Add-ons dans Orange, puis redémarrer et rouvrir le canvas. Les contributions expliquent le Random Forest candidat, pas le modèle MLflow de référence. Classe positive : 1. Les modèles sont des prototypes académiques non validés cliniquement. Le ZIP ne contient pas de données patient ni de résultats simulés ; ils sont reconstruits localement. Les résultats de classification et régression ont déjà été observés sur les workflows individuels, le canvas combiné et Explain restent à vérifier dans Orange.
