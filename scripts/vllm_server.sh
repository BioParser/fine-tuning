#!/usr/bin/env bash
# A vLLM server on one GPU, for the samples of GRPO (bioparser-grpo-vllm): the image of the BioParser
# service (vllm/vllm-openai:v0.33.0, the same digest), with runtime LoRA loading. The server reads the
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
revision=${4:-851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a}
extra=("${@:5}")
root=$(cd "$(dirname "$0")/.." && pwd)
docker run --rm -d --name "bioparser-vllm-$gpu" --device "nvidia.com/gpu=$gpu" --ipc=host \
  -p "127.0.0.1:$port:8000" -v "$HOME/.cache/huggingface:/root/.cache/huggingface" -v "$root:/project:ro" \
  -e HF_HUB_OFFLINE=1 -e VLLM_ALLOW_RUNTIME_LORA_UPDATING=True \
  vllm/vllm-openai:v0.33.0@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e \
  "$model" --revision "$revision" --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.90 \
  --enable-lora --max-lora-rank 16 --max-loras 2 --enable-prefix-caching \
  --limit-mm-per-prompt '{"image": 0, "video": 0}' "${extra[@]}"
