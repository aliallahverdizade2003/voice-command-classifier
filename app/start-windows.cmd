@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
where py >nul 2>nul
if errorlevel 1 goto defaultpython
py -3.12 -m venv .venv
if not errorlevel 1 goto install
py -3.11 -m venv .venv
if not errorlevel 1 goto install
py -3.13 -m venv .venv
if not errorlevel 1 goto install
py -3.10 -m venv .venv
if not errorlevel 1 goto install
:defaultpython
python -m venv .venv
if errorlevel 1 goto failed
:install
".venv\Scripts\python.exe" install_deps.py
if errorlevel 1 goto failed
".venv\Scripts\python.exe" local_app.py %*
if errorlevel 1 goto failed
goto :eof
:failed
echo.
echo Check Python 3.10-3.13, network for the first install, and the error above.
pause
exit /b 1
