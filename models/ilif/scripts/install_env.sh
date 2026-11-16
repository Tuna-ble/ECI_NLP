#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PREFIX="${1:-$ROOT/.ilif-env}"
command -v conda >/dev/null || { echo 'Install conda first; see SETUP.md.' >&2; exit 1; }
if [[ ! -x "$PREFIX/bin/python" ]]; then
  if [[ -n "${ILIF_CONDA_BASE:-}" ]]; then
    "$ILIF_CONDA_BASE/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 7), sys.version'
    conda create -y --offline --clone "$ILIF_CONDA_BASE" -p "$PREFIX"
  else
    conda create -y -p "$PREFIX" python=3.7.16 pip
  fi
fi
PY="$PREFIX/bin/python"
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 7), sys.version'
"$PY" -m pip install pip==23.1.2 setuptools==65.6.3 wheel==0.38.4
"$PY" -m pip install torch==1.13.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
"$PY" -m pip install --no-deps --no-index --only-binary=:all: torch-scatter==2.0.9 torch-sparse==0.6.15 \
  -f 'https://data.pyg.org/whl/torch-1.13.0+cu117.html'
"$PY" -m pip install -r "$ROOT/models/ilif/requirements.txt"
"$PY" -m pip install nvidia-cusparse-cu11==11.7.5.86
CUDA_LIB_DIRS="$("$PY" -c 'import glob, os, sys, sysconfig; site = sysconfig.get_paths()["purelib"]; print(":".join([os.path.join(sys.prefix, "lib"), os.path.join(site, "torch", "lib")] + glob.glob(os.path.join(site, "nvidia", "*", "lib"))))')"
export LD_LIBRARY_PATH="$CUDA_LIB_DIRS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$PY" -m pip check
"$PY" -c 'import torch, torch_geometric, torch_scatter, torch_sparse; print(torch.__version__, torch_geometric.__version__, torch.cuda.is_available()); assert torch.cuda.is_available(), "Enable a GPU runtime"'
