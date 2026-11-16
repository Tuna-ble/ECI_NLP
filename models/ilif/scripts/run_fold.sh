#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then
  echo 'Usage: run_fold.sh FOLD SEED OUTPUT_DIR (ECI_DRIVE_DIR and ILIF_DATA_DIR required)' >&2
  exit 2
fi
: "${ECI_DRIVE_DIR:?Set ECI_DRIVE_DIR to the shared Drive directory}"
: "${ILIF_DATA_DIR:?Run prepare_data.py and set ILIF_DATA_DIR}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export PYTHONHASHSEED="$2"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME="${HF_HOME:-$ECI_DRIVE_DIR/hf_cache}"
"${ILIF_PYTHON:-$ROOT/.ilif-env/bin/python}" -u -m models.ilif.scripts.run_original \
  --fold "$1" --seed "$2" --output-dir "$3" --cache-path "$ILIF_DATA_DIR"
