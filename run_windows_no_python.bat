@echo off
cd /d "%~dp0"
setlocal

echo ==================================================
echo   Barbell Bar Path Analysis - PORTABLE LAUNCHER
echo   (no Python installation required)
echo ==================================================
echo.

set "PYDIR=%CD%\python-portable"
set "PY=%PYDIR%\python.exe"
set "DL=%CD%\_setup_tmp"

REM --- skip Streamlit first-run email prompt ---
if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  > "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
  >>"%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
)

if exist "%PY%" goto have_python

REM ================= [1/5] download portable python =================
echo [1/5] Downloading portable Python (about 11 MB)...
if not exist "%DL%" mkdir "%DL%"
set "PYZIP="
call :fetch_py 3.12.10
if not defined PYZIP call :fetch_py 3.12.9
if not defined PYZIP call :fetch_py 3.12.8
if not defined PYZIP call :fetch_py 3.11.9
if not defined PYZIP (
  echo.
  echo [ERROR] Could not download Python. Check the internet connection
  echo         or a firewall blocking www.python.org
  echo.
  pause
  exit /b 1
)

REM ================= [2/5] unpack =================
echo [2/5] Unpacking...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "Expand-Archive -Force -LiteralPath '%PYZIP%' -DestinationPath '%PYDIR%'"
if not exist "%PY%" (
  echo [ERROR] Unpacking failed.
  pause
  exit /b 1
)

REM embeddable 배포판은 ._pth 가 sys.path 를 전부 결정한다.
REM site-packages 와 프로그램 폴더를 추가하지 않으면 import 가 실패한다.
echo       Configuring import paths...
if not exist "%CD%\_setup_pth.py" (
  echo [ERROR] _setup_pth.py is missing. Re-extract the package.
  pause
  exit /b 1
)
"%PY%" "%CD%\_setup_pth.py"
if errorlevel 1 (
  echo [ERROR] Could not configure import paths.
  pause
  exit /b 1
)

REM ================= [3/5] bootstrap pip =================
echo [3/5] Installing pip...
curl.exe -fsSL -o "%DL%\get-pip.py" https://bootstrap.pypa.io/get-pip.py
if not exist "%DL%\get-pip.py" (
  powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "Invoke-WebRequest -Uri 'https://bootstrap.pypa.io/get-pip.py' -OutFile '%DL%\get-pip.py'"
)
"%PY%" "%DL%\get-pip.py" --no-warn-script-location
"%PY%" -m pip --version >nul 2>&1
if errorlevel 1 (
  echo [ERROR] pip bootstrap failed.
  pause
  exit /b 1
)

:have_python
REM ================= [4/5] packages =================
echo.
echo [4/5] Installing packages... first run takes several minutes (about 400 MB).
"%PY%" -m pip install --upgrade pip --quiet --no-warn-script-location
"%PY%" -m pip install -r requirements.txt --no-warn-script-location
"%PY%" -c "import streamlit, cv2, plotly, scipy, pandas" >nul 2>&1
if errorlevel 1 (
  echo.
  echo [ERROR] Package install failed. Check the internet connection,
  echo         then run this file again.
  echo.
  pause
  exit /b 1
)

REM ================= [5/5] run =================
echo.
echo [5/5] Starting app. Your browser will open at http://localhost:8501
echo       Press Ctrl+C in this window to stop.
echo.
"%PY%" -m streamlit run app.py

pause
exit /b 0

REM ---------------- helper ----------------
:fetch_py
set "U=https://www.python.org/ftp/python/%1/python-%1-embed-amd64.zip"
if exist "%DL%\python-embed.zip" del /q "%DL%\python-embed.zip"
curl.exe -fsSL -o "%DL%\python-embed.zip" "%U%" 2>nul
if not exist "%DL%\python-embed.zip" (
  powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "try { Invoke-WebRequest -Uri '%U%' -OutFile '%DL%\python-embed.zip' } catch { }"
)
if exist "%DL%\python-embed.zip" (
  for %%A in ("%DL%\python-embed.zip") do if %%~zA GTR 1000000 (
    set "PYZIP=%DL%\python-embed.zip"
    echo       got Python %1
  )
)
exit /b 0
