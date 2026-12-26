@echo off
setlocal
if "%~1"=="" (
  echo Usage: start_recovery.bat ^<stage30-directory^>
  exit /b 2
)
set "LAB_DATA=%~f1"
if not exist "%LAB_DATA%\design.json" exit /b 2
cd /d "%~dp0..\.." || exit /b 1
set PYTHONUTF8=1
set OPENBLAS_NUM_THREADS=1
set PYTHONDONTWRITEBYTECODE=1
echo Open the local address printed below. Press Ctrl+C to stop this server.
".venv\Scripts\python.exe" -B "experiments\patch_recovery\bench30.py" "%LAB_DATA%\."
exit /b %errorlevel%
