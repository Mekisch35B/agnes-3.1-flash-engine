#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD="$ROOT/build"
mkdir -p "$BUILD" "$ROOT/profiles"

# Compile packer directly first for instant availability, or full CMake build
g++ -O3 -std=c++20 -march=native -pthread -I"$ROOT/src" "$ROOT/src/packer.cpp" -o "$BUILD/agnes-pack"

if [[ -f "$ROOT/src/main.cpp" ]]; then
  cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$BUILD" -j"$(nproc)"
fi
echo "Build complete: $BUILD"
