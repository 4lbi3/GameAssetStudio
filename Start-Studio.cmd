@echo off
cd /d "%~dp0"
docker compose up -d
echo.
echo Studio Dashboard: http://127.0.0.1:8190
echo ComfyUI Engine:   http://127.0.0.1:8188
pause
