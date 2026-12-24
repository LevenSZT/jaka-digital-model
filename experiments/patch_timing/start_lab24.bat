@echo off
setlocal
if "%~1"=="" (
  echo Usage: start_lab24.bat ^<stage24-output-directory^>
  echo You can also drag a completed experiment directory onto this file.
  exit /b 2
)
set "LAB_DATA=%~f1"
if not exist "%LAB_DATA%\protocol.json" (
  echo Missing protocol.json. Choose a completed stage 24 experiment directory.
  exit /b 2
)
cd /d "%~dp0..\.." || exit /b 1
set PYTHONUTF8=1
set OPENBLAS_NUM_THREADS=1
set PYTHONDONTWRITEBYTECODE=1
echo Open the http://127.0.0.1 address printed below. Press Ctrl+C to stop.
".venv\Scripts\python.exe" -B "experiments\patch_timing\lab24.py" "%LAB_DATA%\."
exit /b %errorlevel%
