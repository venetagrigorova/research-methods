#!/usr/bin/env bash
# Creates the Python environment for dr_benchmark.ipynb and registers it as a Jupyter kernel.
# Usage (from this folder):  bash setup_env.sh
#
# The environment lives in ~/.venvs/dr-benchmark, NOT in this folder: this folder is synced
# by Google Drive, and a virtual environment is thousands of small files that shouldn't be synced.
set -euo pipefail

ENV_DIR="${ENV_DIR:-$HOME/.venvs/dr-benchmark}"
KERNEL_NAME="dr-benchmark"
HERE="$(cd "$(dirname "$0")" && pwd)"

# Find Python 3.13 (the version the benchmark was tested with).
PY=""
for cand in python3.13 /opt/homebrew/bin/python3.13 /usr/local/bin/python3.13; do
    if command -v "$cand" >/dev/null 2>&1; then PY="$(command -v "$cand")"; break; fi
done
if [ -z "$PY" ]; then
    echo "Python 3.13 not found. Install it first, e.g. with Homebrew:  brew install python@3.13"
    echo "or from https://www.python.org/downloads/  — then run this script again."
    exit 1
fi
echo "Using $("$PY" --version) at $PY"

if [ -d "$ENV_DIR" ]; then
    echo "Environment already exists at $ENV_DIR — reinstalling packages into it."
else
    "$PY" -m venv "$ENV_DIR"
fi

"$ENV_DIR/bin/python" -m pip install --upgrade pip --quiet
"$ENV_DIR/bin/python" -m pip install -r "$HERE/requirements.txt"
"$ENV_DIR/bin/python" -m pip check

# Make the environment selectable as a kernel in Jupyter / VS Code.
"$ENV_DIR/bin/python" -m ipykernel install --user --name "$KERNEL_NAME" \
    --display-name "Python 3.13 (dr-benchmark)"

# Download MNIST once now, so the notebook later works offline.
echo "Caching MNIST (~15 MB, one-time)..."
"$ENV_DIR/bin/python" -c "from sklearn.datasets import fetch_openml; fetch_openml('mnist_784', version=1, as_frame=False, parser='auto'); print('MNIST cached.')"

echo
echo "Done. Start Jupyter with:"
echo "  $ENV_DIR/bin/jupyter lab \"$HERE/dr_benchmark.ipynb\""
echo "and pick the kernel \"Python 3.13 (dr-benchmark)\" if it isn't selected."
