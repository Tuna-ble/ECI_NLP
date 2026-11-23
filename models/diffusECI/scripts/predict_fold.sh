#!/usr/bin/env bash
# After training: per-pair predictions of the best checkpoint of a run, contract file, P/R/F1.
#
# Usage:  bash predict_fold.sh <run_dir>          (the folder run_fold.sh printed: "[run_fold] run dir: ...")
#
# Same env as run_fold.sh. The setting follows the env:
#   original (reproduce, ESC_DIR=.../annotated_data/v0.9):
#     predict_pairs.py on the upstream test topics 37/41 (+ the KFold dev docs of fold 0 when SPLITS has dev)
#     -> to_predictions.py onto data/checks/manifest_v0.9 with the repo labels (--gold input)
#   manifest (MANIFEST_DIR + MANIFEST_FOLD, as for training):
#     predict_pairs.py --manifest on the fold's test_docs -> predictions/<model_id>/fold<k>.jsonl (manifest gold)
#     -> python -m eval.validate_predictions -> python -m eval.eval (shared scorer, P/R/F1 intra / inter / all)
# The original setting is scored with scripts/score_contract.py, an interim tool kept only for the reproduce:
# eval.py takes gold from the manifest and scores the test_docs of a manifest fold, while the reproduce is scored on
# topics 37/41 (or the KFold dev docs) against the repo labels. On a manifest file score_contract.py gives the same
# P/R/F1 as eval.py (no smoothing, one unit = one unordered manifest pair).
# predict_pairs.py also writes <file>.summary.json with P/R/F1 per upstream example.
#
# Optional env:
#   PYTHON      python of the DiffusECI env (predict_pairs.py)        (default: python)
#   HOST_PYTHON any Python 3.7+ for the CPU steps                      (default: $PYTHON)
#   BASELINE    roberta = checkpoint of the RoBERTa baseline (predict without diffusion, model roberta_base)
#   CKPT        checkpoint to use                       (default: the only non-last .ckpt under <run_dir>/experiments)
#   SPLITS      "test" or "test dev"                    (default: "test dev" original, "test" manifest)
#   QUICK       1 = only the first 2 documents of each split, to check the pipeline in a few minutes
#   BATCH_SIZE  inference batch                                         (default: 8)
# Output: <run_dir>/predictions/ (pairs_<split>.jsonl, contract files, <model_id>/fold<k>.eval.json for manifest, *.score.json for reproduce)
# QUICK output: <run_dir>/predictions/quick/
set -euo pipefail

RUN_DIR=$(cd "${1:?run dir}" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
PYTHON=${PYTHON:-python}
HOST_PYTHON=${HOST_PYTHON:-$PYTHON}
export DIFFUSECI_SKIP_TRANKIT=${DIFFUSECI_SKIP_TRANKIT:-1}
OUT="$RUN_DIR/predictions"

case "${BASELINE:-}" in
  '') MODEL_ID=diffusECI; NO_DIFF=() ;;
  roberta) MODEL_ID=roberta_base; NO_DIFF=(--no-diffusion) ;;
  *) echo "unknown BASELINE: $BASELINE"; exit 1 ;;
esac

if [ -z "${CKPT:-}" ]; then
  mapfile -t CKPTS < <(find "$RUN_DIR/experiments" -name '*.ckpt' ! -name 'last.ckpt' | sort)
  if [ "${#CKPTS[@]}" != 1 ]; then
    echo "expected one best checkpoint under $RUN_DIR/experiments, found ${#CKPTS[@]}: ${CKPTS[*]:-none}; set CKPT"
    exit 1
  fi
  CKPT=${CKPTS[0]}
fi
echo "[predict_fold] checkpoint: $CKPT  model: $MODEL_ID"

QUICK_ARGS=(); COVER_TEST=
if [ "${QUICK:-0}" = 1 ]; then
  QUICK_ARGS=(--limit-docs 2)
  COVER_TEST=input
  OUT="$OUT/quick"
  echo "[predict_fold] QUICK: 2 docs per split"
fi
SCORE_FILES=()

if [ -n "${MANIFEST_DIR:-}" ]; then
  : "${MANIFEST_FOLD:?set MANIFEST_FOLD (1..5)}"
  MANIFEST_DIR=$(cd "$MANIFEST_DIR" && pwd)
  read -r -a PREDICT_SPLITS <<< "${SPLITS:-test}"
  if [[ ! " ${PREDICT_SPLITS[*]} " =~ ' test ' ]]; then
    echo "manifest predictions require test in SPLITS" >&2
    exit 1
  fi
  mkdir -p "$OUT"
  for s in "${PREDICT_SPLITS[@]}"; do
    "$PYTHON" "$HERE/predict_pairs.py" "${NO_DIFF[@]}" --manifest "$MANIFEST_DIR" --fold "$MANIFEST_FOLD" \
      --split "$s" --ckpt "$CKPT" --batch-size "${BATCH_SIZE:-8}" --out "$OUT/pairs_$s.jsonl" "${QUICK_ARGS[@]}"
  done
  # contract file of the fold (test_docs only; dev = dev_topics is not part of the contract)
  CONTRACT="$OUT/$MODEL_ID/fold$MANIFEST_FOLD.jsonl"
  mkdir -p "$OUT/$MODEL_ID"
  "$HOST_PYTHON" "$HERE/../adapters/to_predictions.py" --manifest "$MANIFEST_DIR" --fold "$MANIFEST_FOLD" \
    --model-id "$MODEL_ID" --cover "${COVER_TEST:-fold_test}" --input "$OUT/pairs_test.jsonl" --out "$CONTRACT"
  (cd "$REPO" && "$HOST_PYTHON" -m eval.validate_predictions "$CONTRACT" --manifest "$MANIFEST_DIR")
  # QUICK covers 2 docs only: eval.py warns about the missing pairs (pred = 0), so its numbers mean nothing there
  (cd "$REPO" && "$HOST_PYTHON" -m eval.eval --pred "$OUT/$MODEL_ID" --manifest "$MANIFEST_DIR"     --folds "$MANIFEST_FOLD" --out "${CONTRACT%.jsonl}.eval.json")
else
  : "${ESC_DIR:?set ESC_DIR (original setting) or MANIFEST_DIR + MANIFEST_FOLD (manifest setting)}"
  VERSION=$(basename "$ESC_DIR")
  case "$VERSION" in
    v0.9) MAN="$REPO/data/checks/manifest_v0.9" ;;
    v1.5) MAN="$REPO/data/manifest" ;;
    *) echo "ESC_DIR must end in v0.9 or v1.5, got $VERSION"; exit 1 ;;
  esac
  mkdir -p "$OUT"
  for s in ${SPLITS:-test dev}; do
    "$PYTHON" "$HERE/predict_pairs.py" "${NO_DIFF[@]}" --split "$s" --fold 0 --ckpt "$CKPT" \
      --batch-size "${BATCH_SIZE:-8}" --out "$OUT/pairs_$s.jsonl" "${QUICK_ARGS[@]}"
    # repo labels (--gold input): the reproduce is scored against the labels the model was trained on.
    # test = topics 37/41 = the manifest's dev_topics; dev = KFold docs of upstream fold 0 (any topic).
    cover=input; [ "$s" = test ] && cover=${COVER_TEST:-dev_topics}
    "$HOST_PYTHON" "$HERE/../adapters/to_predictions.py" --manifest "$MAN" --fold 1 --gold input \
      --model-id "$MODEL_ID" --cover "$cover" --input "$OUT/pairs_$s.jsonl" --out "$OUT/${MODEL_ID}_repro_$s.jsonl"
    SCORE_FILES+=("$OUT/${MODEL_ID}_repro_$s.jsonl")
  done
fi

for f in ${SCORE_FILES[@]+"${SCORE_FILES[@]}"}; do  # original setting only
  "$HOST_PYTHON" "$HERE/score_contract.py" "$f" --json "${f%.jsonl}.score.json"
done
echo "[predict_fold] outputs in $OUT"
