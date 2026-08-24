#!/usr/bin/env bash
set -euo pipefail

# Source this file from every project entry point.  It changes only the
# current process environment and never modifies the host toolchain.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
export PROJECT_ROOT
WORKSPACE_ROOT="${PROJECT_ROOT}/.workspace"
WORKSPACE_TOOLCHAIN="${WORKSPACE_ROOT}/toolchain"

if [[ ! -d "${WORKSPACE_ROOT}" ]]; then
  printf 'workspace environment missing: %s\n' "${WORKSPACE_ROOT}" >&2
  exit 1
fi

export PATH="${WORKSPACE_TOOLCHAIN}/usr/lib/llvm-20/bin:${WORKSPACE_TOOLCHAIN}/usr/bin:${PATH}"
# Keep analyzer subprocesses independent from the host or CUDA installation.
export LD_LIBRARY_PATH="${WORKSPACE_TOOLCHAIN}/usr/lib/x86_64-linux-gnu:${WORKSPACE_TOOLCHAIN}/usr/lib/llvm-20/lib"
export CUDA_HOME="${WORKSPACE_ROOT}/toolchain/cuda-13.0"
export CUDA_PATH="${CUDA_HOME}"
export PADDLE_PHI_PYTHON="${WORKSPACE_ROOT}/venv/bin/python"
export PADDLE_PHI_UV="${WORKSPACE_ROOT}/uv/uv"
export PADDLE_PHI_CLANG="${WORKSPACE_TOOLCHAIN}/usr/lib/llvm-20/bin/clang++"
export PADDLE_PHI_PROTOC="${WORKSPACE_TOOLCHAIN}/usr/bin/protoc"
