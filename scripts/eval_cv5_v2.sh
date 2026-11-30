#!/usr/bin/env bash
# Evaluate a 5-fold CV5 run (both greedy and 1+8 samples) across BOTH GPUs in parallel using
# vLLM with native Qwen3.5 MTP speculative decoding (VLLM_MTP_TOKENS=2, ~2.0x faster greedy).
#
# Usage:
#   scripts/eval_cv5_v2.sh b4v2_s3407 [lora_adapter_swa] [etsaug]
#
# Outputs per fold k=0..4 under outputs/cv5/<OUT_PREFIX>_f<k>/:
#   preds_test.jsonl    (greedy, calibrated on data/cv5/<CAL_DATA>_f<k>)
#   samples_test.jsonl  (1 greedy + 8 samples at T=1.0, min_p=0.2)
# Evaluated on data/cv5/base_f<k>/test.jsonl (exact 89 non-gold CV5 articles for apples-to-apples comparisons).

set -euo pipefail

RUN="${1:?usage: $0 RUN_PREFIX [ADAPTER_SUBDIR=lora_adapter] [CAL_DATA=etsaug] [OUT_PREFIX=RUN_PREFIX]}"
ADAPTER_SUBDIR="${2:-lora_adapter}"
CAL_DATA="${3:-etsaug}"
OUT_PREFIX="${4:-$RUN}"
MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
TEMPERATURE="${TEMPERATURE:-1.0}"
MIN_P="${MIN_P:-0.2}"
# vLLM MTP speculative decoding does not yet support min_p > 0; auto-enable MTP=2 only when MIN_P == 0
if [ "${MIN_P}" = "0" ] || [ "${MIN_P}" = "0.0" ]; then
  MTP_TOKENS="${VLLM_MTP_TOKENS:-2}"
else
  MTP_TOKENS=0
fi

GPU_ID="${GPU_ID:-}"
FOLDS="${FOLDS:-}"

if [ -n "$GPU_ID" ]; then
  PORT="${PORT:-$((8000 + GPU_ID))}"
  CTR="bioparser-vllm-${GPU_ID}"
  cleanup() {
    docker stop "$CTR" >/dev/null 2>&1 || true
  }
  trap cleanup EXIT
  docker stop "$CTR" >/dev/null 2>&1 || true
  echo "=== Starting vLLM server on GPU ${GPU_ID} (port ${PORT}, MTP=${MTP_TOKENS}, T=${TEMPERATURE}, min_p=${MIN_P}) ==="
  VLLM_MTP_TOKENS="$MTP_TOKENS" scripts/vllm_server.sh "$GPU_ID" "$PORT" "$MODEL" "" --language-model-only
else
  cleanup() {
    docker stop bioparser-vllm-0 bioparser-vllm-1 >/dev/null 2>&1 || true
  }
  trap cleanup EXIT
  docker stop bioparser-vllm-0 bioparser-vllm-1 >/dev/null 2>&1 || true
  echo "=== Starting 2x vLLM servers (MTP=${MTP_TOKENS}, T=${TEMPERATURE}, min_p=${MIN_P}) on GPU 0 (8000) & GPU 1 (8001) ==="
  VLLM_MTP_TOKENS="$MTP_TOKENS" scripts/vllm_server.sh 0 8000 "$MODEL" "" --language-model-only
  VLLM_MTP_TOKENS="$MTP_TOKENS" scripts/vllm_server.sh 1 8001 "$MODEL" "" --language-model-only
fi

run_gpu() {
  local port="$1"
  shift
  for k in "$@"; do
    local ad="outputs/cv5/${RUN}_f${k}/${ADAPTER_SUBDIR}"
    local out_dir="outputs/cv5/${OUT_PREFIX}_f${k}"
    echo "=== [port $port] Predicting ${OUT_PREFIX}_f${k} from ${ad} ==="
    uv run --offline python scripts/vllm_predict.py \
      --server "http://127.0.0.1:${port}" \
      --adapter "$ad" \
      --name "${OUT_PREFIX}_f${k}" \
      --dataset "data/cv5/base_f${k}/test.jsonl" \
      --calibrate-on "data/cv5/${CAL_DATA}_f${k}" \
      --out "${out_dir}/preds_test.jsonl" \
      --samples 8 --temperature "$TEMPERATURE" --min-p "$MIN_P" \
      --samples-out "${out_dir}/samples_test.jsonl"
  done
}

if [ -n "$GPU_ID" ]; then
  # shellcheck disable=SC2086
  run_gpu "$PORT" ${FOLDS:-0 1 2 3 4}
  echo "=== Folds (${FOLDS:-0 1 2 3 4}) predicted for ${OUT_PREFIX} on GPU ${GPU_ID} ==="
else
  run_gpu 8000 0 2 4 > "outputs/cv5/${OUT_PREFIX}_eval_gpu0.log" 2>&1 &
  pid0=$!
  run_gpu 8001 1 3 > "outputs/cv5/${OUT_PREFIX}_eval_gpu1.log" 2>&1 &
  pid1=$!

  wait "$pid0" "$pid1"
  echo "=== All 5 folds predicted for ${OUT_PREFIX} ==="
  cat "outputs/cv5/${OUT_PREFIX}_eval_gpu0.log"
  cat "outputs/cv5/${OUT_PREFIX}_eval_gpu1.log"
fi
