#!/usr/bin/env bash
# The calibrated decision for the folds of an existing cross-validation run: the run c<RUN> uses the
# adapters of <RUN> (a link), bioparser-calibrate writes the decision threshold into each adapter, and
# bioparser-predict writes the test predictions with it. With the threshold at the floor (0.5) the
# greedy output does not change (except when "no" is the most probable token with P("no") under 0.5),
# so the predictions of <RUN> are copied. An adapter without the current calibration ("method":
# "platt") is calibrated again; c<RUN>_f<K>/threshold.txt keeps the threshold of the predictions, and
# the predictions are made again when the threshold changes.
#
#   CUDA_VISIBLE_DEVICES=0 scripts/calibrate_cv.sh RUN [DATA] [FOLDS]
#   CUDA_VISIBLE_DEVICES=1 scripts/calibrate_cv.sh b9_s3407 base "3 4"
#
# Outputs: outputs/cv5/c<RUN>_f<K>/ (lora_adapter -> ../<RUN>_f<K>/lora_adapter, preds_test.jsonl),
# the log outputs/cv5/c<RUN>_f<K>.log and lines in outputs/cv5/progress.txt.
set -u
cd "$(dirname "$0")/.." || exit 1
run=$1 data=${2:-base} folds=${3:-0 1 2 3 4}
for k in $folds; do
  [ -f "data/cv5/${data}_f$k/test.jsonl" ] || { echo "no data/cv5/${data}_f$k/test.jsonl (DATA is the second argument)" >&2; exit 2; }
done
note() { echo "$(date -Is) $* (GPU ${CUDA_VISIBLE_DEVICES:-all})" >> outputs/cv5/progress.txt; }
for k in $folds; do
  src=outputs/cv5/${run}_f$k
  out=outputs/cv5/c${run}_f$k
  d=data/cv5/${data}_f$k
  log=outputs/cv5/c${run}_f$k.log
  note "start c$run f$k"
  mkdir -p "$out"
  [ -e "$out/lora_adapter" ] || ln -s "../${run}_f$k/lora_adapter" "$out/lora_adapter"
  if ! grep -q '"method": "platt"' "$src/lora_adapter/bioparser_ft.json"; then
    if ! HF_HUB_OFFLINE=1 uv run --offline bioparser-calibrate --adapter "$src/lora_adapter" --dataset-dir "$d" \
        > "$log" 2>&1; then
      note "FAILED calibrate c$run f$k"
      exit 1
    fi
  fi
  threshold=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['decision']['threshold'])" \
    "$src/lora_adapter/bioparser_ft.json")
  if [ "$(cat "$out/threshold.txt" 2>/dev/null)" != "$threshold" ]; then
    rm -f "$out/preds_test.jsonl"
  fi
  if [ "$threshold" = "0.5" ] && [ -s "$src/preds_test.jsonl" ] \
      && [ "$(wc -l < "$src/preds_test.jsonl")" -ge "$(wc -l < "$d/test.jsonl")" ]; then
    cp "$src/preds_test.jsonl" "$out/preds_test.jsonl"
    echo "$threshold" > "$out/threshold.txt"
    note "done c$run f$k (threshold 0.5: the predictions of $run)"
    continue
  fi
  if [ ! -s "$out/preds_test.jsonl" ] || [ "$(wc -l < "$out/preds_test.jsonl")" -lt "$(wc -l < "$d/test.jsonl")" ]; then
    if ! HF_HUB_OFFLINE=1 uv run --offline bioparser-predict --model "$out/lora_adapter" --dataset "$d/test.jsonl" \
        --max-new-tokens 20000 --out "$out/preds_test.jsonl" >> "$log" 2>&1; then
      note "FAILED predict c$run f$k"
      exit 1
    fi
  fi
  echo "$threshold" > "$out/threshold.txt"
  note "done c$run f$k (threshold $threshold)"
done
