@echo off
rem Uploads this project to https://github.com/systembymizushino-tech/incident-cause-finder
rem First create an empty public repository named incident-cause-finder on GitHub (no README, no licence).
cd /d "%~dp0"
title upload incident-cause-finder
where git >nul 2>nul
if errorlevel 1 (
  echo Git is not installed or not on PATH.
  goto failed
)
if not exist .git (
  git init -b main
  if errorlevel 1 goto failed
)
git config user.name >nul || git config user.name "Krishna Prasad Dash"
git config user.email >nul || git config user.email "systembymizushino@gmail.com"
git add -A
if errorlevel 1 goto failed
git diff --cached --quiet
if not errorlevel 1 goto push
set "MSG=Update incident-cause-finder"
git rev-parse --verify -q HEAD >nul 2>nul
if errorlevel 1 set "MSG=Incident cause finder: services, fault lab, models and live dashboard"
git commit -m "%MSG%" -m "Co-Authored-By: Claude <noreply@anthropic.com>"
if errorlevel 1 goto failed

:push
git remote get-url origin >nul 2>nul
if errorlevel 1 git remote add origin https://github.com/systembymizushino-tech/incident-cause-finder.git
git push -u origin main
if errorlevel 1 goto failed
echo.
echo Uploaded: https://github.com/systembymizushino-tech/incident-cause-finder
pause
exit /b 0

:failed
echo.
echo The upload did not finish. Send the message above to Claude.
pause
exit /b 1
