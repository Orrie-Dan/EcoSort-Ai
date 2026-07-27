# Helper: run Locust without the local ``locust/`` folder shadowing the package.
# Usage (from project root):
#   powershell -File locust/run_locust.ps1 -Users 20 -RunTime 60s -CsvName locust_1container

param(
    [string]$HostUrl = "http://127.0.0.1:8000",
    [int]$Users = 10,
    [int]$SpawnRate = 2,
    [string]$RunTime = "60s",
    [string]$CsvName = "locust_run"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$LocustExe = Join-Path $ProjectRoot ".venv\Scripts\locust.exe"
$LocustFile = Join-Path $PSScriptRoot "locustfile.py"
$OutDir = Join-Path $ProjectRoot "reports\metrics"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

if (-not (Test-Path $LocustExe)) {
    throw "Locust not found at $LocustExe. Run: pip install locust"
}

# Run from TEMP so `import locust` resolves the installed package, not this folder.
Push-Location $env:TEMP
try {
    & $LocustExe `
        -f $LocustFile `
        --host $HostUrl `
        --users $Users `
        --spawn-rate $SpawnRate `
        --run-time $RunTime `
        --headless `
        --csv (Join-Path $OutDir $CsvName) `
        --html (Join-Path $OutDir "$CsvName.html")
}
finally {
    Pop-Location
}
