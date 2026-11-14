#!/usr/bin/env bash
# Create the DiffusECI Python 3.10 env with the exact pip pins from upstream/env.yaml.
#
# Usage:  bash setup_env.sh [ENV_DIR]        (default ENV_DIR=/content/ie_env)
# Result: $ENV_DIR/bin/python  ->  pass it to run_fold.sh as PYTHON=...
#
# Uses uv (no kernel restart on Colab, ~2-4 min). Packages are installed with --no-deps
# so pip does not pull versions different from the author's frozen env.
set -euo pipefail

ENV_DIR=${1:-/content/ie_env}
HERE=$(cd "$(dirname "$0")" && pwd)
REQ="$HERE/requirements-colab.txt"

if [ -x "$ENV_DIR/bin/python" ] && "$ENV_DIR/bin/python" -c "import torch, transformers, pytorch_lightning, diffusers" 2>/dev/null; then
    echo "[setup_env] $ENV_DIR already OK, skipping install"
else
    python -m pip install -q uv
    uv venv --python 3.10 "$ENV_DIR"
    uv pip install --python "$ENV_DIR/bin/python" --no-deps -r "$REQ"
    # setuptools/wheel are in the conda part of env.yaml, not the pip part
    uv pip install --python "$ENV_DIR/bin/python" "setuptools==67.8.0" "wheel==0.38.4"
fi

"$ENV_DIR/bin/python" - <<'EOF'
import sys, torch, transformers, pytorch_lightning, diffusers, datasets, optuna, bs4, lxml, sklearn
from optuna.integration import PyTorchLightningPruningCallback  # imported by main.py
print("python", sys.version.split()[0])
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("transformers", transformers.__version__, "| lightning", pytorch_lightning.__version__,
      "| diffusers", diffusers.__version__, "| datasets", datasets.__version__)
EOF
echo "[setup_env] done: PYTHON=$ENV_DIR/bin/python"
