param([string]$ProjectRoot = "$env:USERPROFILE\OneDrive\Desktop\MediReturn_AI")
$ErrorActionPreference = 'Stop'
$python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
if (!(Test-Path $python)) { throw "Python du projet introuvable : $python. Utiliser -ProjectRoot." }
& $python (Join-Path $PSScriptRoot 'prepare.py') $ProjectRoot
if ($LASTEXITCODE -ne 0) { throw 'Preparation Orange en echec.' }
Write-Host 'Ouvrir MediReturn_Orange_Complet.ows (canvas unique).' -ForegroundColor Green
