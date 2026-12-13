$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    foreach ($stage in "prepare","train_classification","train_regression","evaluate","package") {
        & .\.venv\Scripts\python.exe -m "scripts.$stage"
        if ($LASTEXITCODE -ne 0) { throw "Erreur : $stage" }
    }
} finally {
    Pop-Location
}
