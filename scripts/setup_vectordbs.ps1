# Windows helper: installs and tests the local vector databases in the project's venv.
#   .\scripts\setup_vectordbs.ps1              # all five
#   .\scripts\setup_vectordbs.ps1 faiss qdrant  # only these
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root "venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = Join-Path $root ".venv\Scripts\python.exe" }
if (-not (Test-Path $python)) { $python = "python" }
if ($args.Count -eq 0) { & $python (Join-Path $root "scripts\setup_vectordbs.py") --all }
else { & $python (Join-Path $root "scripts\setup_vectordbs.py") @args }
