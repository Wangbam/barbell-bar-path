#!/bin/bash
cd "$(dirname "$0")" || exit 1

echo "=================================================="
echo "  Barbell (Foam Roller) Bar Path Analysis"
echo "=================================================="

PY=$(command -v python3 || command -v python)
if [ -z "$PY" ]; then
  echo "[ERROR] Python 3 not found. Install from https://www.python.org/downloads/"
  read -n 1 -s -r -p "Press any key to close..."
  exit 1
fi

echo "[1/3] Creating virtual environment..."
[ -x .venv/bin/python ] || "$PY" -m venv .venv
if [ ! -x .venv/bin/python ]; then
  echo "[ERROR] Failed to create virtual environment."
  read -n 1 -s -r -p "Press any key to close..."
  exit 1
fi

echo "[2/3] Installing packages... first run takes a few minutes."
.venv/bin/python -m pip install --upgrade pip --quiet
.venv/bin/python -m pip install -r requirements.txt || {
  echo "[ERROR] Package install failed."
  read -n 1 -s -r -p "Press any key to close..."
  exit 1
}

echo "[3/3] Starting app at http://localhost:8501  (Ctrl+C to stop)"
.venv/bin/python -m streamlit run app.py
