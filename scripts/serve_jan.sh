#!/usr/bin/env bash
set -euo pipefail

# Launch Jan's bundled CUDA llama-server directly on 127.0.0.1:1337 without GUI.
JAN_DATA="${JAN_DATA:-$HOME/.var/app/ai.jan.Jan/data/Jan/data/llamacpp}"
BIN_DIR="$JAN_DATA/backends/b9967/linux-cuda-13-common_cpus-x64/build/bin"
MODEL_NAME="${1:-Qwen3.5-9B}"
PORT="${PORT:-1337}"
HOST="${HOST:-127.0.0.1}"
WITH_VISION="${WITH_VISION:-0}"

if [[ "$MODEL_NAME" == "Jan-v3.5-4B" ]]; then
  MODEL_PATH="$JAN_DATA/models/Jan-v3_5-4B-Q4_K_M/model.gguf"
  MMPROJ_ARGS=()
else
  MODEL_PATH="$JAN_DATA/models/Qwen3_5-9B-IQ4_XS/model.gguf"
  MMPROJ_PATH="$JAN_DATA/models/Qwen3_5-9B-IQ4_XS/mmproj.gguf"
  if [[ "$WITH_VISION" == "1" ]]; then
    MMPROJ_ARGS=(--mmproj "$MMPROJ_PATH")
  else
    MMPROJ_ARGS=()
  fi
fi

export LD_LIBRARY_PATH="$BIN_DIR:${LD_LIBRARY_PATH:-}"
exec "$BIN_DIR/llama-server" \
  --model "$MODEL_PATH" \
  "${MMPROJ_ARGS[@]}" \
  --alias "$MODEL_NAME" \
  --host "$HOST" \
  --port "$PORT" \
  --parallel "${PARALLEL:-1}" \
  --ctx-size "${CTX_SIZE:-4096}" \
  --fit on \
  --fit-ctx "${FIT_CTX:-4096}" \
  -ctk q8_0 -ctv q8_0 \
  --reasoning-budget "${REASONING_BUDGET:-450}" \
  --jinja
