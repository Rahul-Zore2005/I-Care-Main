# Starts the Flask app using the bundled virtual environment to ensure compatible TensorFlow
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$pyMyEnv = Join-Path $root 'myenv\Scripts\python.exe'
$pyAltVenv = Join-Path $root '.venv\Scripts\python.exe'

if (Test-Path $pyMyEnv) {
	& $pyMyEnv 'app.py'
	exit $LASTEXITCODE
}
elseif (Test-Path $pyAltVenv) {
	& $pyAltVenv 'app.py'
	exit $LASTEXITCODE
}
else {
	Write-Error "No compatible virtual environment found. Expected 'myenv' or '.venv'."
	Write-Host "Create a venv and install requirements, e.g.:" -ForegroundColor Yellow
	Write-Host "python -m venv .venv; .\\.venv\\Scripts\\Activate.ps1; pip install -r requirements.txt" -ForegroundColor Yellow
	exit 1
}

