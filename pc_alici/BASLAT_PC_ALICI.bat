@echo off
chcp 65001 >nul
title Hibrit 3D Yakala — PC Alici Sunucusu
cd /d "%~dp0"
if exist "..\.venv\Scripts\python.exe" (
    "..\.venv\Scripts\python.exe" server.py %*
) else (
    python server.py %*
)
echo.
pause
