#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="${MODEL_DIR:-/mnt/Daten/Agnes3.1}"
PACK_DIR="${PACK_DIR:-/mnt/Daten/Agnes3.1-pack}"
THREADS="${THREADS:-12}"

if [[ ! -x "$ROOT/build/agnes-pack" ]]; then
  mkdir -p "$ROOT/build"
  g++ -O3 -std=c++20 -march=native -pthread -I"$ROOT/src" "$ROOT/src/packer.cpp" -o "$ROOT/build/agnes-pack"
fi

exec "$ROOT/build/agnes-pack" --model-dir "$MODEL_DIR" --out-dir "$PACK_DIR" --threads "$THREADS" "$@"
