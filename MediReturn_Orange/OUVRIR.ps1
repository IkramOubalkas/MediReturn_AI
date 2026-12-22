$ErrorActionPreference = 'Stop'
if (!(Test-Path (Join-Path $PSScriptRoot 'results\export_manifest.json'))) { throw 'Executer PREPARER.ps1 en premier.' }
Invoke-Item (Join-Path $PSScriptRoot 'MediReturn_Orange_Complet.ows')
