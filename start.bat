@echo off
rem Installs what is needed the first time (about 1 GB), then starts the services and the dashboard.
cd /d "%~dp0"
title incident cause finder
if not exist .venv\ready (
  py -3.12 -m venv .venv
  if errorlevel 1 (
    echo Python 3.12 was not found. Install it from python.org and try again.
    goto failed
  )
  .venv\Scripts\python -m pip install --upgrade pip
  rem This torch version is pinned because newer Windows builds were blocked by Smart App Control on this computer.
  .venv\Scripts\python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
  if errorlevel 1 goto failed
  .venv\Scripts\python -m pip install "numpy<2.3" scikit-learn aiohttp opentelemetry-sdk pytest
  if errorlevel 1 goto failed
  echo ok> .venv\ready
)
echo Starting. Your browser will open in a few seconds. Close this window to stop.
start "" /min cmd /c "timeout /t 12 /nobreak >nul & start http://localhost:8000"
.venv\Scripts\python -m incident.app
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo Something went wrong. Copy the message above and send it to Claude.
pause
exit /b 1
