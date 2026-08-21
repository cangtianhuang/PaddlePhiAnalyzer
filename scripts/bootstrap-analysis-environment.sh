#!/usr/bin/env bash
set -euo pipefail

readonly SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
readonly ENVIRONMENT_LOCK="${PROJECT_ROOT}/configs/workspace-environment.json"
readonly WORKSPACE_ROOT="${PROJECT_ROOT}/.workspace"
readonly BOOTSTRAP_PYTHON="${PADDLE_PHI_BOOTSTRAP_PYTHON:-/usr/local/bin/python}"

usage() {
  printf 'Usage: %s [--check|--install]\n' "${0##*/}"
}

fail() {
  printf 'environment error: %s\n' "$*" >&2
  exit 1
}

require_lock() {
  [[ -f "${ENVIRONMENT_LOCK}" ]] ||
    fail "workspace environment lock is missing: ${ENVIRONMENT_LOCK}"
  [[ -d "${WORKSPACE_ROOT}" ]] ||
    fail "workspace directory is missing: ${WORKSPACE_ROOT}"
}

workspace_tool() {
  case "$1" in
    clang)
      printf '%s\n' "${WORKSPACE_ROOT}/toolchain/usr/lib/llvm-20/bin/clang++"
      ;;
    protoc)
      printf '%s\n' "${WORKSPACE_ROOT}/toolchain/usr/bin/protoc"
      ;;
    python)
      printf '%s\n' "${WORKSPACE_ROOT}/venv/bin/python"
      ;;
    *)
      fail "unknown workspace tool: $1"
      ;;
  esac
}

check_toolchain() {
  local clang_bin protoc_bin python_bin
  clang_bin="$(workspace_tool clang)"
  protoc_bin="$(workspace_tool protoc)"
  python_bin="$(workspace_tool python)"
  [[ -x "${clang_bin}" ]] || fail "workspace Clang is missing: ${clang_bin}"
  [[ -x "${protoc_bin}" ]] || fail "workspace protoc is missing: ${protoc_bin}"
  [[ -x "${python_bin}" ]] || fail "workspace Python is missing: ${python_bin}"
  "${clang_bin}" --version | /usr/bin/head -n 1 |
    /usr/bin/grep -F 'Ubuntu clang version 20.1.2' >/dev/null ||
    fail 'workspace Clang did not report version 20.1.2'
  [[ "$("${protoc_bin}" --version)" == 'libprotoc 3.21.12' ]] ||
    fail 'workspace protoc did not report version 3.21.12'
  [[ -f "${WORKSPACE_ROOT}/toolchain/cuda-13.0/include/cuda_runtime.h" ]] ||
    fail 'workspace CUDA headers are missing'
  "${python_bin}" - <<'PY'
from importlib.metadata import version

expected = {
    'pytest': '9.1.1',
    'ruff': '0.16.1',
    'z3-solver': '4.15.4.0',
    'jsonschema': '4.26.0',
    'PyYAML': '6.0.2',
}
for name, wanted in expected.items():
    actual = version(name)
    if actual != wanted:
        raise SystemExit(f'{name} must be {wanted}, got {actual}')
PY
}

install_python() {
  [[ -x "${BOOTSTRAP_PYTHON}" ]] ||
    fail "bootstrap Python is missing: ${BOOTSTRAP_PYTHON}"
  mkdir -p "${WORKSPACE_ROOT}"
  if [[ ! -x "$(workspace_tool python)" ]]; then
    "${BOOTSTRAP_PYTHON}" -m venv "${WORKSPACE_ROOT}/venv"
  fi
  "$(workspace_tool python)" -m pip install \
    --disable-pip-version-check \
    --no-deps \
    -r "${PROJECT_ROOT}/requirements-dev.txt"
}

main() {
  local action='--check'
  while [[ "$#" -gt 0 ]]; do
    case "$1" in
      --check|--install) action="$1" ;;
      --help|-h) usage; exit 0 ;;
      *) usage >&2; exit 2 ;;
    esac
    shift
  done

  require_lock
  if [[ "${action}" == '--install' ]]; then
    install_python
  fi
  check_toolchain
  printf 'workspace analysis environment verified\n'
}

main "$@"
