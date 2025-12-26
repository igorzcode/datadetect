@echo off
title DataDetect
cd /d "%~dp0"

echo Starting DataDetect...
echo.

call venv\Scripts\activate.bat
venv\Scripts\python.exe main.py 2>&1

echo.
echo ----- APP EXITED -----
echo.
pause
exit
