#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 3 ]]; then
  echo 'Usage: run_reproduce.sh FOLD SEED OUTPUT_DIR [--resume] [--stop-after-epoch N]' >&2
  exit 2
fi
: "${ECI_DRIVE_DIR:?Set ECI_DRIVE_DIR}"
: "${ILIF_DATA_DIR:?Set ILIF_DATA_DIR after prepare_data}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
FOLD="$1"
SEED="$2"
OUTPUT="$3"
shift 3
cd "$ROOT"
export PYTHONHASHSEED="$SEED"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME="${HF_HOME:-$ECI_DRIVE_DIR/hf_cache}"
"${ILIF_PYTHON:-$ROOT/.ilif-env/bin/python}" -u -m models.ilif.scripts.run_reproduce \
  --fold "$FOLD" --seed "$SEED" --output-dir "$OUTPUT" \
  --cache-path "$ILIF_DATA_DIR" --epochs 30 "$@"
