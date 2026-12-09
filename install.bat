@echo off
rem cllm installer for Windows (double-click or run from a checkout). Same as install.ps1.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1"
if %ERRORLEVEL% neq 0 (
    echo [ERROR] cllm installation failed.
    pause
    exit /b 1
)
pause
