# Run from any working directory. OAuth credentials are managed by Kaggle CLI
# in the Windows user profile; project configuration/API-token files stay ignored.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$kaggleCli = Join-Path $projectRoot '.venv\Scripts\kaggle.exe'
if (-not (Test-Path -LiteralPath $kaggleCli)) {
    throw 'Install the local extra in .venv first; see docs/windows.md.'
}
$env:PYTHONUTF8 = '1'
$env:KAGGLE_CONFIG_DIR = Join-Path $projectRoot '.kaggle'
& $kaggleCli @args 2>&1 | Where-Object { "$_" -notmatch 'GET /\?code=' }
exit $LASTEXITCODE
