#!/bin/bash
# Launch OpenAI-compatible vLLM API server for Inkling-2-Mini (Base) or Inkling-CED-MLA
# Default: FULL_DECODE_ONLY CUDA Graph + DFlash 2 Speculative Decoding (FlashAttention)
# Usage:
#   ./run_serve.sh <exported_model_dir> [port] [max_model_len] [dflash_dir]
# Set ENABLE_DFLASH=0 to run FULL CUDA Graph autoregressive decode without speculative decoding.
set -euo pipefail

MODEL_DIR="${1:?Usage: $0 <exported_model_dir> [port] [max_model_len] [dflash_dir]}"
PORT="${2:-8000}"
MAX_LEN="${3:-135168}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DFLASH_DIR="${4:-${REPO_ROOT}/models/Inkling-2-Mini-DFlash2}"
ENABLE_DFLASH="${ENABLE_DFLASH:-1}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"
export VLLM_BATCH_INVARIANT=0
export VLLM_USE_FLASHINFER_SAMPLER=0

EXTRA_ARGS=()
if [ "${ENABLE_DFLASH}" = "1" ] && [ -d "${DFLASH_DIR}" ]; then
  EXTRA_ARGS+=(
    --speculative-config "{\"method\":\"dflash\",\"model\":\"${DFLASH_DIR}\",\"num_speculative_tokens\":7}"
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[8,16,32,64]}'
  )
else
  EXTRA_ARGS+=(
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,24,32]}'
  )
fi

exec vllm serve "${MODEL_DIR}" \
  --dtype bfloat16 \
  --max-model-len "${MAX_LEN}" \
  --max-num-batched-tokens "${MAX_LEN}" \
  --max-num-seqs 32 \
  --gpu-memory-utilization 0.80 \
  --no-enable-prefix-caching \
  "${EXTRA_ARGS[@]}" \
  --port "${PORT}"
