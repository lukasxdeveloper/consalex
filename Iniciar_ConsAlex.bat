@echo off
title ConsAlex Neural Studio
cd /d "%~dp0"
powershell -NoProfile -Command "try { Invoke-WebRequest -Uri http://127.0.0.1:7860/api/health -UseBasicParsing -TimeoutSec 1 | Out-Null; exit 0 } catch { exit 1 }"
if %errorlevel%==0 (
    start "" "http://127.0.0.1:7860"
    exit /b 0
)
start "ConsAlex Neural Studio Server" /min cmd /c "python web_app.py"
powershell -NoProfile -Command "for ($i=0; $i -lt 30; $i++) { try { Invoke-WebRequest -Uri http://127.0.0.1:7860/api/health -UseBasicParsing -TimeoutSec 1 | Out-Null; break } catch { Start-Sleep -Milliseconds 350 } }"
start "" "http://127.0.0.1:7860"
