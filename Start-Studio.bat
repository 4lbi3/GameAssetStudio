@echo off
setlocal
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0scripts\start_studio.py" %*
) else (
    python "%~dp0scripts\start_studio.py" %*
)
exit /b %errorlevel%
