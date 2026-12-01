#!/usr/bin/env bash
# Run upstream DiffusECI on ESC with the author's hyper-parameters from upstream/params.log.
#
# Usage:  bash run_fold.sh <intra_inter|intra|inter> [extra main.py args ...]
#   Extra args are appended last, so they override the defaults (argparse: last wins).
#   Smoke test (1 epoch with diffusion):  bash run_fold.sh intra_inter --num_epochs 1 --encoder_warm_up 0
#
# Required env:
#   ESC_DIR        .../EventStoryLine/annotated_data/v0.9   (or v1.5)
#   ECI_DRIVE_DIR  persistent root (Google Drive), e.g. /content/drive/MyDrive/ECI_NLP
# Optional env:
#   PYTHON         python of the env from setup_env.sh   (default: python)
#   N_FOLD         folds to run, 1..5                    (default: 1 = fold 0 only)
#   MODEL          backbone                              (default: roberta-base for manifest or baseline; roberta-large for reproduce)
#   RUN_TAG        suffix of the run folder              (default: date-time)
#   CACHE_ROOT     tokenized-data cache (local is faster)(default: /content/cache)
#   DIFFUSECI_SKIP_TRANKIT  1 = skip trankit POS/dep (unused fields; see CHANGES.md P1)  (default: 1)
#   HF_CACHE       HuggingFace model cache, local disk  (default: /content/hf_cache)
#   DIFFUSECI_TIME_BUDGET_MIN  stop at an epoch boundary before this many minutes, exit 3
#                  (rerun with the same RUN_TAG continues from last.ckpt)    (default: no limit)
# Exit status: 0 finished, 3 PAUSED by the time budget (resume), 4 early stop dev F1 < 0.1 (patch P5,
#   not resumable; usable only if a checkpoint before the stop has dev F1 >= 0.1, then predict_fold.sh uses it,
#   TV4 2026-11-26), 5 run dir exists with other hyper-parameters (not resumed), other = crash.
#   LOAD_CKPT      test only: evaluate this .ckpt on the test topics, no training (default: unset)
#   MANIFEST_DIR   setting "manifest": read documents/pairs/splits from this folder through
#                  adapters/from_manifest.py instead of ESC (ESC_DIR not needed)       (default: unset)
#   MANIFEST_FOLD  manifest fold 1..5, with MANIFEST_DIR; one fold per run (N_FOLD forced to 1)
#   BASELINE       roberta = RoBERTa baseline without diffusion (models/baselines/roberta_pair/no_diffusion.py);
#                  same data, hyper-parameters and run layout, run folder prefixed roberta_;
#                  backbone roberta-base (TV4 decision 2026-11-16, NOTES.md 11.1)            (default: unset)
set -euo pipefail

MODE=${1:?"mode: intra_inter | intra | inter"}; shift
HERE=$(cd "$(dirname "$0")" && pwd)
UPSTREAM=$(cd "$HERE/../upstream" && pwd)
if [ -n "${MANIFEST_DIR:-}" ]; then
  : "${MANIFEST_FOLD:?set MANIFEST_FOLD (1..5)}"
  MANIFEST_DIR=$(cd "$MANIFEST_DIR" && pwd)
  N_FOLD=1
  DEFAULT_MODEL=roberta-base
  ENTRY=("$HERE/../adapters/from_manifest.py" --manifest "$MANIFEST_DIR" --fold "$MANIFEST_FOLD" --run --)
else
  : "${ESC_DIR:?set ESC_DIR}"
  DEFAULT_MODEL=roberta-large
  ENTRY=("$UPSTREAM/main.py")
fi
case "${BASELINE:-}" in
  '') RUN_PREFIX= ;;
  roberta) ENTRY=("$HERE/../../baselines/roberta_pair/no_diffusion.py" "${ENTRY[@]}"); RUN_PREFIX=roberta_
           DEFAULT_MODEL=roberta-base ;;
  *) echo "unknown BASELINE: $BASELINE"; exit 1 ;;
esac
: "${ECI_DRIVE_DIR:?set ECI_DRIVE_DIR}"
PYTHON=${PYTHON:-python}
N_FOLD=${N_FOLD:-1}
MODEL=${MODEL:-$DEFAULT_MODEL}
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
CACHE_ROOT=${CACHE_ROOT:-/content/cache}
export DIFFUSECI_SKIP_TRANKIT=${DIFFUSECI_SKIP_TRANKIT:-1}
export ESC_DIR=${ESC_DIR:-}
# HF hub cache uses symlinks, which Google Drive does not support -> keep it on local disk
HF_CACHE=${HF_CACHE:-/content/hf_cache}
export TRANKIT_CACHE=${TRANKIT_CACHE:-$ECI_DRIVE_DIR/trankit_cache}

# Hyper-parameters: params.log blocks (line numbers in upstream/params.log).
# num_labels: config.ini says 2; only the Inter block (params.log:13) records 3.
case "$MODE" in
  intra_inter)  # params.log:28-35, F1 0.6357
    FLAGS="--intra --inter"; NUM_LABELS=2
    HP="--num_epochs 30 --encoder_warm_up 5 --block_type in-context --diff_depth 2
        --diff_lr 5e-5 --encoder_lr 3e-6 --head_lr 5e-5
        --diffusion_train_step 1000 --diffusion_inference_step 100" ;;
  intra)        # params.log:19-26, F1 0.7141
    FLAGS="--intra"; NUM_LABELS=2
    HP="--num_epochs 50 --encoder_warm_up 1 --block_type adaLN-Zero --diff_depth 4
        --diff_lr 8e-5 --encoder_lr 8e-6 --head_lr 1e-4
        --diffusion_train_step 1000 --diffusion_inference_step 200" ;;
  inter)        # params.log:10-17, F1 0.6079
    FLAGS="--inter"; NUM_LABELS=3
    HP="--num_epochs 20 --encoder_warm_up 5 --block_type in-context --diff_depth 6
        --diff_lr 8e-5 --encoder_lr 3e-6 --head_lr 1e-5
        --diffusion_train_step 1000 --diffusion_inference_step 100" ;;
  *) echo "unknown mode: $MODE"; exit 1 ;;
esac
# roberta-base uses the same params.log values, encoder_lr 3e-6 included (TV4 decision 2026-11-23, NOTES.md 12):
# the 2026-11-19 choice encoder_lr 5e-5 (paper) made fold 1 of manifest v1.0 predict only NoRel after epoch 0
# (dev F1 0.0028). Extra args are appended after HP (argparse: last wins), so they can still override it.

if [ -n "${MANIFEST_DIR:-}" ]; then                 # e.g. manifest1.0_fold3
  DATA_TAG="manifest$(cat "$MANIFEST_DIR/VERSION" 2>/dev/null | tr -d '[:space:]' || true)_fold$MANIFEST_FOLD"
else
  DATA_TAG=$(basename "$ESC_DIR")                   # v0.9 / v1.5
fi
RUN_DIR="$ECI_DRIVE_DIR/diffusECI/runs/${RUN_PREFIX}${DATA_TAG}_${MODE}_${RUN_TAG}"
# upstream cache key is only "<data>_intra_<b>_inter_<b>_fold_<k>": keep versions/models apart
CACHE="$CACHE_ROOT/diffusECI/${DATA_TAG}_${MODEL}_splitP3"   # new name: P3 changed the split
mkdir -p "$RUN_DIR" "$CACHE"

# A rerun of the same run dir resumes from last.ckpt: refuse it when the last session stopped early (exit 4,
# patch P5) or when the hyper-parameters / extra args differ from the session that wrote last.ckpt.
# Test only (LOAD_CKPT) does not resume training, so neither check applies (TV4 review of PR #29).
if [ -f "$RUN_DIR/run_meta.txt" ] && [ -z "${LOAD_CKPT:-}" ]; then
  PREV_STATUS=$(grep '^exit_status:' "$RUN_DIR/run_meta.txt" | tail -1 | awk '{print $2}')
  PREV_HP=$(grep '^hp:' "$RUN_DIR/run_meta.txt" | tail -1)
  PREV_EXTRA=$(grep '^extra_args:' "$RUN_DIR/run_meta.txt" | tail -1)
  if [ "$PREV_STATUS" = 4 ]; then
    echo "[run_fold] $RUN_DIR stopped early (dev F1 < 0.1, exit 4): not resuming. Use a new RUN_TAG or delete the run dir."
    exit 4
  fi
  if [ -n "$PREV_HP" ] && { [ "$PREV_HP" != "hp: $(echo $HP)" ] || [ "$PREV_EXTRA" != "extra_args: $*" ]; }; then
    echo "[run_fold] $RUN_DIR was trained with other settings:"
    echo "  before: $PREV_HP | $PREV_EXTRA"
    echo "  now:    hp: $(echo $HP) | extra_args: $*"
    echo "  not resuming. Use a new RUN_TAG or delete the run dir."
    exit 5
  fi
fi

# Own config.ini (config values override CLI in main.py:62-71)
cat > "$RUN_DIR/config.ini" <<EOF
[ESL]
datasets = ESL
seed = 1741
n_fold = $N_FOLD
num_labels = $NUM_LABELS
EOF

# Run metadata for the run card. Rerunning the same RUN_TAG resumes training (patch P4):
# every session appends its own block to run_meta.txt / train.log and has its own memory logs.
SESSION=$(( $(grep -c '^=== session' "$RUN_DIR/run_meta.txt" 2>/dev/null || true) + 1 ))
# Two runs in parallel on a 2-GPU machine: pin each with CUDA_VISIBLE_DEVICES=0 / =1 (inside the process the GPU is
# index 0, so --devices 0 below stays right). nvidia-smi ignores CUDA_VISIBLE_DEVICES, so query only that GPU.
GPU_SEL=()
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then GPU_SEL=(-i "$CUDA_VISIBLE_DEVICES"); fi
{
  echo "=== session $SESSION ==="
  echo "mode: $MODE"; echo "data: $DATA_TAG (${MANIFEST_DIR:-$ESC_DIR})"; echo "model: $MODEL"; echo "n_fold: $N_FOLD"
  echo "repo_commit: $(git -C "$HERE" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "start: $(date -Is)"
  echo "hp: $(echo $HP)"
  echo "extra_args: $*"
  echo "cuda_visible_devices: ${CUDA_VISIBLE_DEVICES:-all}"
  nvidia-smi "${GPU_SEL[@]}" --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true
  echo "time_budget_min: ${DIFFUSECI_TIME_BUDGET_MIN:-none}"
} >> "$RUN_DIR/run_meta.txt"
{ uv pip freeze --python "$PYTHON" 2>/dev/null || "$PYTHON" -m pip freeze 2>/dev/null || true; } > "$RUN_DIR/pip_freeze.txt"

# Peak-VRAM log (every 10 s) for the run card
GPU_LOG="$RUN_DIR/gpu_mem_s$SESSION.csv"
( nvidia-smi "${GPU_SEL[@]}" --query-gpu=timestamp,memory.used --format=csv,noheader -l 10 > "$GPU_LOG" 2>/dev/null ) &
GPU_PID=$!
# host RAM used (MiB) every 10 s: Colab kills at ~12.7 GB (exit 137). Whole machine: with two parallel runs it
# counts both.
RAM_LOG="$RUN_DIR/ram_mem_s$SESSION.csv"
( while true; do echo "$(date +%T), $(free -m | awk 'NR==2 {print $3}')"; sleep 10; done > "$RAM_LOG" ) &
RAM_PID=$!
trap 'kill $GPU_PID $RAM_PID 2>/dev/null || true' EXIT

if [ -n "${LOAD_CKPT:-}" ]; then
  RUN_FLAGS="--testing --load_checkpoint $LOAD_CKPT"; echo "load_ckpt: $LOAD_CKPT" >> "$RUN_DIR/run_meta.txt"
else
  RUN_FLAGS="--training --testing"
fi

cd "$RUN_DIR"   # main.py writes result_*.log into the current directory
START=$(date +%s)
set +e   # keep going on failure so run_meta.txt still gets exit status / VRAM
# shellcheck disable=SC2086
"$PYTHON" "${ENTRY[@]}" --data_name ESL $FLAGS $RUN_FLAGS \
  --model_name "$MODEL" --batch_size 16 --label_max_len 16 --devices 0 \
  $HP \
  --config_file "$RUN_DIR/config.ini" \
  --output_dir "$RUN_DIR/experiments" \
  --hf_cache "$HF_CACHE" \
  --cache "$CACHE" \
  "$@" 2>&1 | tee -a "$RUN_DIR/train.log"
STATUS=${PIPESTATUS[0]}
set -e

{
  echo "end: $(date -Is)"
  echo "exit_status: $STATUS"
  echo "wall_time_min: $(( ($(date +%s) - START) / 60 ))"
  echo "peak_vram_mib: $(awk -F', ' '{gsub(/ MiB/,"",$2); if ($2+0>m) m=$2+0} END {print m+0}' "$GPU_LOG")"
  echo "peak_ram_mib: $(awk -F', ' '{if ($2+0>m) m=$2+0} END {print m+0}' "$RAM_LOG")"
  echo "checkpoints:"; find "$RUN_DIR/experiments" -name '*.ckpt' -printf '  %p %s bytes\n' 2>/dev/null || true
  echo "disk_free: $(df -h "$ECI_DRIVE_DIR" 2>/dev/null | awk 'NR==2 {print $4 " of " $2}')"
} >> "$RUN_DIR/run_meta.txt"
sync   # flush Drive writes before the cell (or the VM) ends
echo "[run_fold] run dir: $RUN_DIR"
if [ "$STATUS" = 3 ]; then
  echo "[run_fold] PAUSED by time budget: run again with the same RUN_TAG to continue"
elif [ "$STATUS" = 4 ]; then
  echo "[run_fold] EARLY STOP, dev F1 < 0.1 (upstream rule), not resumable. Usable only if the best checkpoint has dev F1 >= 0.1; see [early_stop] in train.log"
fi
exit "$STATUS"
