#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/Agnes3.1}"
PACK_DIR="${PACK_DIR:-$ROOT/models/Agnes3.1-pack}"
THREADS="${THREADS:-$(nproc 2>/dev/null || echo 8)}"

if [[ ! -d "$MODEL_DIR" ]]; then
  echo "ERROR: model directory not found: $MODEL_DIR" >&2
  echo "Put the Agnes-3.1-Flash files there, or set MODEL_DIR=/path/to/model." >&2
  exit 1
fi

if [[ ! -x "$ROOT/build/agnes-pack" ]]; then
  mkdir -p "$ROOT/build"
  g++ -O3 -std=c++20 -march=native -pthread -I"$ROOT/src" "$ROOT/src/packer.cpp" -o "$ROOT/build/agnes-pack"
fi

exec "$ROOT/build/agnes-pack" --model-dir "$MODEL_DIR" --out-dir "$PACK_DIR" --threads "$THREADS" "$@"
