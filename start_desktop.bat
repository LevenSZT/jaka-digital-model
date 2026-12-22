@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
 echo Create .venv and install requirements-dev.txt first. See docs.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" scripts\desktop_twin.py
pause
