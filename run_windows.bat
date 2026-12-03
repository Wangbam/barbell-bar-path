@echo off
cd /d "%~dp0"

echo ==================================================
echo   Barbell (Foam Roller) Bar Path Analysis
echo ==================================================
echo.

REM --- skip Streamlit first-run email prompt ---
if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  > "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
  >>"%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
)

REM ================= [1/4] find a WORKING python =================
echo [1/4] Looking for a working Python...
set "PYEXE="
call :try_py py -3.12
if not defined PYEXE call :try_py py -3.13
if not defined PYEXE call :try_py py -3.14
if not defined PYEXE call :try_py py -3.11
if not defined PYEXE call :try_py py -3
if not defined PYEXE call :try_py python
if not defined PYEXE call :try_exe "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PYEXE call :try_exe "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not defined PYEXE call :try_exe "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not defined PYEXE call :try_exe "%LOCALAPPDATA%\Programs\Python\Python314\python.exe"
if not defined PYEXE call :try_exe "%ProgramFiles%\Python314\python.exe"
if not defined PYEXE call :try_exe "%ProgramFiles%\Python313\python.exe"
if not defined PYEXE call :try_exe "%ProgramFiles%\Python312\python.exe"
if not defined PYEXE call :try_exe "%USERPROFILE%\anaconda3\python.exe"
if not defined PYEXE call :try_exe "%USERPROFILE%\miniconda3\python.exe"
if not defined PYEXE call :try_exe "%ProgramData%\anaconda3\python.exe"

if not defined PYEXE (
  echo.
  echo [ERROR] No working Python found.
  echo Install Python 3.11 or 3.12 from https://www.python.org/downloads/
  echo and check "Add python.exe to PATH" during install.
  echo.
  pause
  exit /b 1
)
echo       Using: %PYEXE%
"%PYEXE%" --version

REM ================= [2/4] virtual environment =================
echo.
echo [2/4] Preparing virtual environment...
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "pass" >nul 2>&1
  if errorlevel 1 (
    echo       Existing .venv is broken - removing it.
    rmdir /s /q ".venv"
  )
)
if not exist ".venv\Scripts\python.exe" "%PYEXE%" -m venv ".venv"

set "VPY=%CD%\.venv\Scripts\python.exe"
set "USEVENV=1"
if not exist "%VPY%" set "USEVENV=0"
if "%USEVENV%"=="1" (
  "%VPY%" -c "pass" >nul 2>&1
  if errorlevel 1 set "USEVENV=0"
)
if "%USEVENV%"=="0" (
  echo       Virtual environment unusable - installing into the base Python instead.
  rmdir /s /q ".venv" 2>nul
  set "VPY=%PYEXE%"
)

REM ================= [3/4] packages =================
echo.
echo [3/4] Installing packages... first run takes a few minutes.
"%VPY%" -m pip install --upgrade pip --quiet
"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 (
  echo       Retrying with --user ...
  "%VPY%" -m pip install --user -r requirements.txt
)
"%VPY%" -c "import streamlit, cv2, plotly, scipy" >nul 2>&1
if errorlevel 1 (
  echo.
  echo [ERROR] Package install failed. Check your internet connection,
  echo         then run this file again.
  echo.
  pause
  exit /b 1
)

REM ================= [4/4] run =================
echo.
echo [4/4] Starting app. Your browser will open at http://localhost:8501
echo       Press Ctrl+C in this window to stop.
echo.
"%VPY%" -m streamlit run app.py

pause
exit /b 0

REM ---------------- helpers ----------------
:try_py
for /f "delims=" %%P in ('%* -c "import sys;print(sys.executable)" 2^>nul') do set "PYEXE=%%P"
if defined PYEXE if not exist "%PYEXE%" set "PYEXE="
exit /b 0

:try_exe
if exist %1 (
  for /f "delims=" %%P in ('%1 -c "import sys;print(sys.executable)" 2^>nul') do set "PYEXE=%%P"
)
if defined PYEXE if not exist "%PYEXE%" set "PYEXE="
exit /b 0
