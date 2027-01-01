#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/Agnes3.1}"
PACK_DIR="${PACK_DIR:-$ROOT/models/Agnes3.1-pack}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
PROFILE="${PROFILE:-$ROOT/profiles/expert_profile.json}"
NGRAM_CACHE_MB="${NGRAM_CACHE_MB:-1024}"
MAX_CTX="${MAX_CTX:-8192}"
SERVER_BIN="$ROOT/build/agnes-server"

# Pass --help/-h straight through so it works even if the port is busy.
for arg in "$@"; do
  if [ "$arg" = "--help" ] || [ "$arg" = "-h" ]; then
    exec "$SERVER_BIN" "$@"
  fi
done

if [ ! -x "$SERVER_BIN" ]; then
  echo "ERROR: $SERVER_BIN not found or not executable. Run ./build.sh first." >&2
  exit 1
fi

if [ ! -d "$MODEL_DIR" ]; then
  echo "ERROR: model directory not found: $MODEL_DIR" >&2
  echo "Put the Agnes-3.1-Flash files there, or set MODEL_DIR=/path/to/model." >&2
  exit 1
fi

if [ ! -d "$PACK_DIR" ]; then
  echo "ERROR: pack directory not found: $PACK_DIR" >&2
  echo "Run ./pack.sh first, or set PACK_DIR=/path/to/pack." >&2
  exit 1
fi

if [ -z "${NGRAM_PATH:-}" ]; then
  if [ -f "$PACK_DIR/ngram.bin" ]; then
    NGRAM_PATH="$PACK_DIR/ngram.bin"
  elif [ -f "${HOME:-}/.cache/agnes/ngram.bin" ]; then
    NGRAM_PATH="$HOME/.cache/agnes/ngram.bin"
  else
    echo "ERROR: ngram.bin not found in $PACK_DIR or ~/.cache/agnes." >&2
    echo "Run ./pack.sh first, or set NGRAM_PATH=/path/to/ngram.bin." >&2
    exit 1
  fi
fi

if [ ! -f "$NGRAM_PATH" ]; then
  echo "ERROR: ngram file not found: $NGRAM_PATH" >&2
  exit 1
fi

CHECK_HOST="$HOST"
if [ "$CHECK_HOST" = "0.0.0.0" ]; then CHECK_HOST="127.0.0.1"; fi

port_in_use() {
  if command -v ss >/dev/null 2>&1; then
    ss -ltn 2>/dev/null | awk '{print $4}' | grep -Eq "[:.]${PORT}$" && return 0
    return 1
  fi
  timeout 1 bash -c "exec 3<>/dev/tcp/${CHECK_HOST}/${PORT}" 2>/dev/null
}

# Do not start a second server on the same port: it will abort with a CUDA
# out-of-memory error because the old instance still holds the GPU memory.
if port_in_use; then
  echo "ERROR: port $PORT on $HOST is already in use." >&2
  echo "An older agnes-server may still be running. Stop it or set PORT to another value." >&2
  exit 1
fi

SERVER_PID=""
OPEN_PID=""

cleanup() {
  if [ -n "$OPEN_PID" ]; then
    kill "$OPEN_PID" 2>/dev/null || true
  fi
  if [ -n "$SERVER_PID" ]; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup INT TERM
trap 'if [ -n "$OPEN_PID" ]; then kill "$OPEN_PID" 2>/dev/null || true; fi' EXIT

"$SERVER_BIN" \
  --model-dir "$MODEL_DIR" \
  --pack-dir "$PACK_DIR" \
  --ngram-path "$NGRAM_PATH" \
  --host "$HOST" \
  --port "$PORT" \
  --profile "$PROFILE" \
  --ngram-cache-mb "$NGRAM_CACHE_MB" \
  --max-ctx "$MAX_CTX" \
  "$@" &
SERVER_PID=$!

if [ "${OPEN_UI:-1}" != "0" ] && command -v xdg-open >/dev/null 2>&1 && \
   { [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; }; then
  UI_HOST="$CHECK_HOST"
  UI_URL="http://$UI_HOST:$PORT/"
  (
    for _ in $(seq 1 360); do
      # A zombie (exited but not reaped yet) still answers kill -0; check /proc state.
      if ! kill -0 "$SERVER_PID" 2>/dev/null; then exit 0; fi
      if [ -r "/proc/$SERVER_PID/stat" ] && awk '{exit ($3 == "Z") ? 0 : 1}' "/proc/$SERVER_PID/stat" 2>/dev/null; then
        exit 0
      fi
      if curl -fsS -o /dev/null "$UI_URL" 2>/dev/null; then
        echo "Opening UI at $UI_URL"
        xdg-open "$UI_URL" >/dev/null 2>&1 || true
        exit 0
      fi
      sleep 0.5
    done
  ) &
  OPEN_PID=$!
fi

set +e
wait "$SERVER_PID"
STATUS=$?
set -e

if [ -n "$OPEN_PID" ]; then
  kill "$OPEN_PID" 2>/dev/null || true
  wait "$OPEN_PID" 2>/dev/null || true
  OPEN_PID=""
fi
if [ "$STATUS" -ne 0 ]; then
  echo "agnes-server exited with status $STATUS" >&2
fi
exit "$STATUS"
