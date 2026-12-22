@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set OPENBLAS_NUM_THREADS=1
if not exist ".venv\Scripts\python.exe" (
  echo Project virtual environment is missing.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -B scripts\desktop_twin.py --port 0 --open-lab
if errorlevel 1 pause
