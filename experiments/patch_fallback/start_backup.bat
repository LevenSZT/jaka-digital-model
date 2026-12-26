@echo off
setlocal
if "%~1"=="" (
  echo Usage: start_backup.bat ^<stage29-directory^>
  exit /b 2
)
set "LAB_DATA=%~f1"
if not exist "%LAB_DATA%\standby.json" exit /b 2
cd /d "%~dp0..\.." || exit /b 1
set PYTHONUTF8=1
set OPENBLAS_NUM_THREADS=1
set PYTHONDONTWRITEBYTECODE=1
echo Open the local address printed below. Press Ctrl+C to stop this server.
".venv\Scripts\python.exe" -B "experiments\patch_fallback\bench29.py" "%LAB_DATA%\."
exit /b %errorlevel%
