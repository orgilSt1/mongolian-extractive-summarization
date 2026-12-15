# Windows shortcut for: python run_all.py   (all arguments are passed through, e.g. -- --params fixed)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $MyInvocation.MyCommand.Path)
python run_all.py @args
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
