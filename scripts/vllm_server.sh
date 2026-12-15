#!/usr/bin/env bash
# A vLLM server on one GPU for block-model inference and sampling (scripts/vllm_predict.py,
# scripts/vllm_extract.py): the image of the BioParser service (vllm/vllm-openai:v0.33.0, the same
# digest), with optional runtime LoRA loading and MTP speculative decoding. The server reads the
# project folder as /project (read-only) and the Hugging Face cache (offline).
#
#   scripts/vllm_server.sh GPU PORT [MODEL] [REVISION] [VLLM OPTIONS]  # start (container bioparser-vllm-<GPU>)
#   docker stop bioparser-vllm-GPU                                        # stop
#
# The options after REVISION go to vLLM after the fixed ones (a later option wins). The 9B (19.3 GB of
# bf16 weights) on a 24 GB GPU: Qwen/Qwen3.5-9B c202236235762e1c871ad0ccb60c8ee5ba337b9a
# --language-model-only --gpu-memory-utilization 0.95, or with --quantization fp8 (weights only on
# Ampere). The image has no bitsandbytes, so the NF4 base of the QLoRA training is not possible.
set -eu
gpu=$1 port=$2
model=${3:-Qwen/Qwen3.5-4B}
default_rev=""
case "$model" in
  Qwen/Qwen3.5-4B) default_rev=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a ;;
  Qwen/Qwen3.5-9B) default_rev=c202236235762e1c871ad0ccb60c8ee5ba337b9a ;;
esac
revision=${4:-$default_rev}
extra=("${@:5}")
rev_args=()
if [ -n "$revision" ]; then
  rev_args=(--revision "$revision")
fi
mtp_args=()
if [ "${VLLM_MTP_TOKENS:-0}" -gt 0 ] 2>/dev/null; then
  mtp_args=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${VLLM_MTP_TOKENS}}")
fi
lora_args=(--enable-lora --max-lora-rank 32 --max-loras 2)
lora_env=(-e VLLM_ALLOW_RUNTIME_LORA_UPDATING=True)
if [ "${VLLM_NO_LORA:-0}" = "1" ]; then
  lora_args=()
  lora_env=()
fi
auth_env=()
if [ -n "${VLLM_API_KEY:-}" ]; then
  auth_env=(-e VLLM_API_KEY)
fi
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$HOME/.cache/huggingface/hub" "$root/outputs"
docker run --rm -d --name "bioparser-vllm-$gpu" --device "nvidia.com/gpu=$gpu" \
  --shm-size="${VLLM_SHM_SIZE:-8g}" \
  -p "127.0.0.1:$port:8000" \
  -v "$HOME/.cache/huggingface/hub:/root/.cache/huggingface/hub:ro" \
  -v "$root/outputs:/project/outputs:ro" \
  -e HF_HUB_OFFLINE=1 "${lora_env[@]}" "${auth_env[@]}" \
  vllm/vllm-openai:v0.33.0@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e \
  "$model" "${rev_args[@]}" --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.90 \
  "${lora_args[@]}" --enable-prefix-caching \
  --limit-mm-per-prompt '{"image": 0, "video": 0}' "${mtp_args[@]}" "${extra[@]}"
