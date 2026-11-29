<#
.SYNOPSIS
Creates/refreshes the local .venv, installs Python dependencies (preferring offline packages\wheels),
and installs the local `src/jlt` package in editable mode.
#>
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$BasePy = "C:\Users\marti\AppData\Local\Programs\Python\Python313\python.exe"
if (-not (Test-Path $BasePy)) {
    $BasePy = "python"
}

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating .venv using $BasePy..."
    & $BasePy -m venv .venv
}

$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$WheelDir = Join-Path $RepoRoot "packages\wheels"

if ((Test-Path $WheelDir) -and (Get-ChildItem $WheelDir -Filter "*.whl" | Measure-Object).Count -gt 0) {
    Write-Host "Installing dependencies offline from packages\wheels..."
    & $VenvPy -m pip install --no-index --find-links="$WheelDir" -r requirements.txt
} else {
    Write-Host "Downloading & installing dependencies from PyPI..."
    New-Item -ItemType Directory -Force -Path $WheelDir | Out-Null
    & $VenvPy -m pip download -r requirements.txt -d "$WheelDir"
    & $VenvPy -m pip install --no-index --find-links="$WheelDir" -r requirements.txt
}

Write-Host "Registering local src/ package in .venv..."
& $VenvPy -c "import pathlib, site; p = pathlib.Path(site.getsitepackages()[-1]) / 'jlt_src.pth'; p.write_text(str(pathlib.Path('src').resolve()) + '\n', encoding='utf-8')"

Write-Host "Setup complete. Run `.\.venv\Scripts\python.exe translate.py doctor` to verify Ollama."
