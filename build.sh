#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD="$ROOT/build"

if ! command -v cmake >/dev/null 2>&1; then
  echo "ERROR: cmake is not installed. Install CMake 3.18 or newer." >&2
  exit 1
fi

mkdir -p "$BUILD" "$ROOT/profiles"

# Extra arguments are passed to CMake, e.g.:
#   ./build.sh -DCMAKE_CUDA_ARCHITECTURES="86;89" -DAGNES_NATIVE=OFF
cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build "$BUILD" -j"$(nproc 2>/dev/null || echo 4)"
echo "Build complete: $BUILD"
