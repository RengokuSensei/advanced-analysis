#!/usr/bin/env sh
set -eu

# Launch llama-server on Android Termux without hardcoded /tmp or /bin/bash paths.
PREFIX="${PREFIX:-/data/data/com.termux/files/usr}"
export TMPDIR="${TMPDIR:-$PREFIX/tmp}"

BIN="${LLAMA_SERVER_BIN:-}"
if [ -z "$BIN" ]; then
  if command -v llama-server >/dev/null 2>&1; then
    BIN="$(command -v llama-server)"
  elif [ -x "$PREFIX/bin/llama-server" ]; then
    BIN="$PREFIX/bin/llama-server"
  else
    echo "llama-server binary not found in PATH or $PREFIX/bin" >&2
    exit 1
  fi
fi

MODEL_PATH="${1:-${AA_GGUF_PATH:-$HOME/models/Jan-v3_5-4B-Q4_K_M.gguf}}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
THREADS="${THREADS:-4}"

exec "$BIN" \
  --model "$MODEL_PATH" \
  --alias "${MODEL_ALIAS:-Jan-v3.5-4B}" \
  --host "$HOST" \
  --port "$PORT" \
  --threads "$THREADS" \
  --parallel "${PARALLEL:-1}" \
  --ctx-size "${CTX_SIZE:-4096}" \
  --jinja
