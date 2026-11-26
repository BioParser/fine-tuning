#!/usr/bin/env bash
# One fold of a DPO run (dpo.py): the pairs from the held-out outputs of other folds, the DPO of the
# SFT adapter of the fold, then the predictions of the test blocks of the fold.
#
#   NEGATIVES="b4_s3407 b4_s3408 b9_s3407 b9_s3408" scripts/dpo_fold.sh RUN SFT_RUN DATA FOLD [bioparser-dpo options]
#   CUDA_VISIBLE_DEVICES=0 NEGATIVES="b4_s3407 b9_s3407" scripts/dpo_fold.sh b4_dpo b4_s3407 base 0 --learning-rate 1e-5
#
# The SFT adapter is outputs/cv5/<SFT_RUN>_f<FOLD>/lora_adapter (scripts/cv_fold.sh). The negatives are
# the outputs of the NEGATIVES runs on the training blocks of the fold (their other folds). Outputs:
# data/dpo/<RUN>_f<FOLD>.jsonl (the pairs), outputs/cv5/<RUN>_f<FOLD>/ (lora_adapter, dpo_log.jsonl,
# preds_test.jsonl), the log outputs/cv5/<RUN>_f<FOLD>.log, and lines in outputs/cv5/progress.txt.
set -u
cd "$(dirname "$0")/.." || exit 1
run=$1 sft=$2 data=$3 fold=$4
shift 4
d=data/cv5/${data}_f$fold
out=outputs/cv5/${run}_f$fold
log=outputs/cv5/${run}_f$fold.log
pairs=data/dpo/${run}_f$fold.jsonl
note() { echo "$(date -Is) $* (GPU ${CUDA_VISIBLE_DEVICES:-all})" >> outputs/cv5/progress.txt; }
note "start $run f$fold"
if [ ! -s "$pairs" ]; then
  # shellcheck disable=SC2086 # NEGATIVES is a list of words
  if ! uv run --offline bioparser-dpo-pairs --dataset-dir "$d" --negatives ${NEGATIVES:?} --out "$pairs" > "$log" 2>&1; then
    note "FAILED pairs $run f$fold"
    exit 1
  fi
fi
if [ ! -f "$out/lora_adapter/adapter_model.safetensors" ]; then
  if ! HF_HUB_OFFLINE=1 uv run --offline bioparser-dpo --adapter "outputs/cv5/${sft}_f$fold/lora_adapter" \
      --pairs "$pairs" --output-dir "$out" "$@" >> "$log" 2>&1; then
    note "FAILED dpo $run f$fold"
    exit 1
  fi
fi
# The decision threshold of the DPO adapter (bioparser-calibrate on its training blocks), as in cv_fold.sh: DPO
# changes P("no"), so the threshold of the SFT adapter does not apply (CALIBRATE=0 skips this step)
if [ "${CALIBRATE:-1}" = 1 ] && ! grep -q '"method": "platt"' "$out/lora_adapter/bioparser_ft.json"; then
  if ! HF_HUB_OFFLINE=1 uv run --offline bioparser-calibrate --adapter "$out/lora_adapter" --dataset-dir "$d" \
      >> "$log" 2>&1; then
    note "FAILED calibrate $run f$fold"
    exit 1
  fi
fi
if [ ! -s "$out/preds_test.jsonl" ] || [ "$(wc -l < "$out/preds_test.jsonl")" -lt "$(wc -l < "$d/test.jsonl")" ]; then
  if ! HF_HUB_OFFLINE=1 uv run --offline bioparser-predict --model "$out/lora_adapter" --dataset "$d/test.jsonl" \
      --max-new-tokens 20000 --out "$out/preds_test.jsonl" >> "$log" 2>&1; then
    note "FAILED predict $run f$fold"
    exit 1
  fi
fi
note "done $run f$fold"
