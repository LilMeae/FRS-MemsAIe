@echo off
setlocal
if "%FRS_VENV%"=="" set "FRS_VENV=%USERPROFILE%\.frs-venv"
if not exist "%FRS_VENV%\Scripts\python.exe" (
  echo Not set up yet. Run: powershell -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
  exit /b 1
)
rem Run from this folder so that this copy of the code is the one used.
cd /d "%~dp0"
"%FRS_VENV%\Scripts\python.exe" -m frs_ai %*
