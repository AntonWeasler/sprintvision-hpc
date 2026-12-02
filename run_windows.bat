@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo SprintVision HPC - Windows launcher
echo ==========================================

echo Checking available Python 3 installation...
py -3 --version
if errorlevel 1 (
    echo.
    echo Could not find a Python 3 installation through the Python Launcher.
    echo Install Python 3.11 or newer and enable the Python Launcher.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo Creating virtual environment with the default Python 3 installation...
    py -3 -m venv .venv
    if errorlevel 1 (
        echo.
        echo Could not create the virtual environment.
        pause
        exit /b 1
    )
)

set "VENV_PY=.venv\Scripts\python.exe"
"%VENV_PY%" -c "import sys; print('Virtual environment Python:', sys.version); assert sys.version_info >= (3, 11), 'SprintVision requires Python 3.11 or newer.'"
if errorlevel 1 goto :failed

echo.
echo Updating pip...
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 goto :failed

echo.
echo Installing SprintVision dependencies...
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :failed

echo.
echo Starting SprintVision HPC...
"%VENV_PY%" -m streamlit run app.py
if errorlevel 1 goto :failed

goto :eof

:failed
echo.
echo Setup or launch failed. Copy the full error message from this window.
pause
exit /b 1
