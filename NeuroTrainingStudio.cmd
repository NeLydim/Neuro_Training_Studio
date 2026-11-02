@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
    py -3.11 -m neuro_trainer
) else (
    python -m neuro_trainer
)
if errorlevel 1 pause
