#!/usr/bin/env bash
# One-step setup for Apple Silicon Mac (M3/M4, 64 GB recommended).
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN=""
for candidate in python3.12 python3.13 python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    PYTHON_BIN="$candidate"
    break
  fi
done

if [[ -z "$PYTHON_BIN" ]]; then
  echo "Error: Python 3.11-3.13 not found. Install via: brew install python@3.12"
  exit 1
fi

echo "Using $($PYTHON_BIN --version)"
"$PYTHON_BIN" -m venv .venv
source .venv/bin/activate

pip install -U pip
pip install -e ".[mlx,dev]"

pytest -q
ocragent template check
echo ""
echo "Setup complete. Activate with: source .venv/bin/activate"
echo "Run health check (downloads MLX models on first run): ocragent doctor"
echo "Run extraction: ocragent extract /path/to/dataset --out outputs --mode max -v"
