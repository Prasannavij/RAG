# Windows helper: pulls the recommended models. Pass a profile: minimal, recommended, all.
#   .\scripts\setup_models.ps1 -Profile all
param([ValidateSet("minimal", "recommended", "all")][string]$Profile = "recommended")
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root "venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = Join-Path $root ".venv\Scripts\python.exe" }
if (-not (Test-Path $python)) { $python = "python" }
& $python (Join-Path $root "scripts\setup_models.py") --profile $Profile
