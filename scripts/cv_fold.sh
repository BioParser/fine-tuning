#!/usr/bin/env bash
# One fold of a cross-validation run of the block model: train an adapter on
# data/cv5/<DATA>_f<FOLD>, then predict the test blocks of the fold. A fold with an adapter is not
# trained again, and a fold with all its predictions is not predicted again.
#
#   scripts/cv_fold.sh RUN DATA FOLD [options of bioparser-train]
#   CUDA_VISIBLE_DEVICES=1 scripts/cv_fold.sh b9_s3407 base 0 --model-name Qwen/Qwen3.5-9B --load-in-4bit --seed 3407
#
# The datasets come from bioparser-build-dataset --folds 5 --fold K --val-fraction 0
# --exclude-articles gold (the gold articles are in no split). The recipe is configs/rtx3090x2.toml
# on one GPU with 3 epochs; the options change it (the last value of an option counts).
# After the training, bioparser-calibrate writes the decision threshold into the adapter (CALIBRATE=0
# skips it). Outputs: outputs/cv5/<RUN>_f<FOLD>/ (lora_adapter, preds_test.jsonl), the log
# outputs/cv5/<RUN>_f<FOLD>.log, and a line in outputs/cv5/progress.txt. PREDICT=0 skips the
# predictions (for the runs that get their outputs from the vLLM server: scripts/vllm_predict.py
# --calibrate-on, which also calibrates, so use it with CALIBRATE=0).
set -euo pipefail
cd -- "$(dirname "$0")/.."
run=$1 data=$2 fold=$3
shift 3
d=data/cv5/${data}_f$fold
out=outputs/cv5/${run}_f$fold
log=outputs/cv5/${run}_f$fold.log
mkdir -p outputs/cv5
note() { echo "$(date -Is) $* (GPU ${CUDA_VISIBLE_DEVICES:-all})" >> outputs/cv5/progress.txt; }
note "start $run f$fold"
if [ ! -f "$out/lora_adapter/adapter_model.safetensors" ]; then
  if ! HF_HUB_OFFLINE=1 uv run --offline bioparser-train --config configs/rtx3090x2.toml --dataset-dir "$d" \
      --output-dir "$out" --num-gpus 1 --epochs 3 --no-eval "$@" > "$log" 2>&1; then
    note "FAILED train $run f$fold"
    exit 1
  fi
fi
# The decision threshold of the adapter (bioparser-calibrate, from its training blocks); bioparser-predict
# uses it. CALIBRATE=0 skips this step (the most probable first token, as before 2026-11-25).
if [ "${CALIBRATE:-1}" = 1 ] && ! grep -q '"method": "platt"' "$out/lora_adapter/bioparser_ft.json"; then
  if ! HF_HUB_OFFLINE=1 uv run --offline bioparser-calibrate --adapter "$out/lora_adapter" --dataset-dir "$d" \
      >> "$log" 2>&1; then
    note "FAILED calibrate $run f$fold"
    exit 1
  fi
fi
if [ "${PREDICT:-1}" = 1 ]; then
  if [ ! -f "$d/test.jsonl" ]; then
    note "FAILED predict $run f$fold (missing $d/test.jsonl)"
    exit 1
  fi
  if [ ! -s "$out/preds_test.jsonl" ] ||
      [ "$(wc -l < "$out/preds_test.jsonl")" -lt "$(wc -l < "$d/test.jsonl")" ]; then
    if ! HF_HUB_OFFLINE=1 uv run --offline bioparser-predict --model "$out/lora_adapter" --dataset "$d/test.jsonl" \
        --max-new-tokens 20000 --out "$out/preds_test.jsonl" >> "$log" 2>&1; then
      note "FAILED predict $run f$fold"
      exit 1
    fi
  fi
fi
note "done $run f$fold"
