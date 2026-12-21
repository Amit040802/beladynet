#!/usr/bin/env bash
# Runs a command inside the BeladyNet development container, with the repository mounted.
# Handy on hosts without a C++/PyTorch toolchain (e.g. Windows):
#
#   scripts/docker_dev.sh make all
#   scripts/docker_dev.sh make test
#   BELADYNET_PORT=8501 scripts/docker_dev.sh make demo
#
# Build artefacts and generated traces live in named Docker volumes for fast I/O; results,
# models and figures are written straight into the repository.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST_ROOT="$(cd "$ROOT" && (pwd -W 2>/dev/null || pwd))"  # Windows path under Git Bash
IMAGE="${BELADYNET_IMAGE:-beladynet-dev}"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build --target base -t "$IMAGE" "$HOST_ROOT"
fi

# BELADYNET_VOLUMES=name gives fresh build/data volumes (e.g. to time `make all` from scratch).
VOL="${BELADYNET_VOLUMES:-beladynet}"
args=(--rm -v "$HOST_ROOT:/work" -v "$VOL-build:/work/build" -v "$VOL-data:/work/data" -w /work)
if [ -t 0 ] && [ -t 1 ]; then args+=(-it); elif [ ! -t 0 ]; then args+=(-i); fi
[ -n "${BELADYNET_PORT:-}" ] && args+=(-p "${BELADYNET_PORT}:8501")
[ -n "${ANTHROPIC_API_KEY:-}" ] && args+=(-e ANTHROPIC_API_KEY -e BELADYNET_LLM_EXPLAIN)

MSYS_NO_PATHCONV=1 exec docker run "${args[@]}" "$IMAGE" "$@"
