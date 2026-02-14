@echo off
setlocal enabledelayedexpansion
REM Starts the Flask app using the bundled virtual environment to ensure compatible TensorFlow

set "ROOT=%~dp0"
set "PY_MYENV=%ROOT%myenv\Scripts\python.exe"
set "PY_VENV=%ROOT%.venv\Scripts\python.exe"

if exist "%PY_MYENV%" (
	"%PY_MYENV%" app.py
	exit /b %errorlevel%
) else if exist "%PY_VENV%" (
	"%PY_VENV%" app.py
	exit /b %errorlevel%
) else (
	echo No compatible virtual environment found. Expected "myenv" or ".venv". 1>&2
	echo Create one and install requirements, e.g.: 1>&2
	echo python -m venv .venv 1>&2
	echo .\.venv\Scripts\activate ^&^& pip install -r requirements.txt 1>&2
	exit /b 1
)

