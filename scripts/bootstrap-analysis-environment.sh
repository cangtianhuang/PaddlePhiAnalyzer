#!/usr/bin/env bash
set -euo pipefail

readonly CLANG_PACKAGE='clang-20'
readonly CLANG_PACKAGE_VERSION='1:20.1.2-0ubuntu1~24.04.3'
readonly PROTOC_PACKAGE='protobuf-compiler'
readonly PROTOC_PACKAGE_VERSION='3.21.12-8.2ubuntu0.3'
readonly PYTHON_VERSION='3.12.13'
readonly PYTHON_BIN='/usr/local/bin/python'

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
readonly SCRIPT_DIR PROJECT_ROOT

# Development runs may use the self-contained toolchain downloaded under the
# repository.  No system package database or global compiler path is changed.
if [[ -x "${PROJECT_ROOT}/.workspace/toolchain/usr/lib/llvm-20/bin/clang++" ]]; then
  export PATH="${PROJECT_ROOT}/.workspace/toolchain/usr/lib/llvm-20/bin:${PROJECT_ROOT}/.workspace/toolchain/usr/bin:${PATH}"
  export LD_LIBRARY_PATH="${PROJECT_ROOT}/.workspace/toolchain/usr/lib/x86_64-linux-gnu:${PROJECT_ROOT}/.workspace/toolchain/usr/lib/llvm-20/lib:${LD_LIBRARY_PATH:-}"
fi

usage() {
  printf 'Usage: %s [--check|--install] [--mode development|verified]\n' "${0##*/}"
}

fail() {
  printf 'environment error: %s\n' "$*" >&2
  exit 1
}

require_ubuntu_release() {
  [[ -r /etc/os-release ]] || fail '/etc/os-release is missing'
  # shellcheck disable=SC1091
  source /etc/os-release
  [[ "${ID:-}" == 'ubuntu' && "${VERSION_ID:-}" == '24.04' ]] ||
    fail 'this environment lock only supports Ubuntu 24.04'
}

package_version() {
  /usr/bin/dpkg-query -W -f='${Version}' "$1" 2>/dev/null || true
}

cuda_link() {
  /usr/bin/readlink -f /usr/local/cuda 2>/dev/null || true
}

driver_version() {
  if [[ ! -x /usr/bin/nvidia-smi ]]; then
    return
  fi
  /usr/bin/nvidia-smi --query-gpu=driver_version \
    --format=csv,noheader 2>/dev/null | /usr/bin/head -n 1 || true
}

verify_system_tools() {
  [[ "$(package_version "${CLANG_PACKAGE}")" == "${CLANG_PACKAGE_VERSION}" ]] ||
    fail "${CLANG_PACKAGE} must be ${CLANG_PACKAGE_VERSION}"
  [[ "$(package_version "${PROTOC_PACKAGE}")" == "${PROTOC_PACKAGE_VERSION}" ]] ||
    fail "${PROTOC_PACKAGE} must be ${PROTOC_PACKAGE_VERSION}"
  [[ -x /usr/bin/clang++-20 ]] || fail '/usr/bin/clang++-20 is missing'
  /usr/bin/clang++-20 --version | /usr/bin/head -n 1 |
    /usr/bin/grep -F 'clang version 20.1.2' >/dev/null ||
    fail 'clang++-20 did not report version 20.1.2'
  [[ "$(/usr/bin/protoc --version)" == 'libprotoc 3.21.12' ]] ||
    fail 'protoc did not report version 3.21.12'
}

verify_development_tools() {
  command -v clang++ >/dev/null || command -v clang++-20 >/dev/null ||
    fail 'development mode requires clang++ or clang++-20'
  local clang_bin
  clang_bin="$(command -v clang++ || command -v clang++-20)"
  printf 'development clang: %s\n' "$($clang_bin --version | head -n 1)"
  local cuda_root="${CUDA_HOME:-${CUDA_PATH:-${PROJECT_ROOT}/.workspace/toolchain/cuda-13.0}}"
  [[ -f "$cuda_root/include/cuda_runtime.h" ]] ||
    fail "development CUDA headers missing: $cuda_root/include/cuda_runtime.h"
  printf 'development CUDA headers: %s\n' "$cuda_root/include"
}

verify_python_environment() {
  if [[ "${environment_mode:-verified}" == 'development' ]]; then
    local python_bin="${PADDLE_PHI_PYTHON:-${PROJECT_ROOT}/.venv/bin/python}"
    [[ -x "$python_bin" ]] || python_bin="$(command -v python3 || true)"
    [[ -n "$python_bin" && -x "$python_bin" ]] || fail 'python3 is missing'
    "$python_bin" - <<'PY'
import importlib.util
missing = [name for name in ('z3',) if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit('missing Python packages: ' + ', '.join(missing))
PY
    printf 'development Python: %s\n' "$($python_bin --version)"
    return
  fi
  [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]] ||
    fail '.venv is missing; run with --install'
  "${PROJECT_ROOT}/.venv/bin/python" - <<PY
from importlib.metadata import version
import sys

expected_python = '${PYTHON_VERSION}'
expected_packages = {
    'pytest': '9.1.1',
    'ruff': '0.16.1',
    'z3-solver': '4.15.4.0',
    'jsonschema': '4.26.0',
}
actual_python = '.'.join(str(item) for item in sys.version_info[:3])
if actual_python != expected_python:
    raise SystemExit(
        f'environment error: Python must be {expected_python}, got {actual_python}'
    )
for name, expected in expected_packages.items():
    actual = version(name)
    if actual != expected:
        raise SystemExit(
            f'environment error: {name} must be {expected}, got {actual}'
        )
PY
  (
    cd -- "${PROJECT_ROOT}"
    PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}" \
      "${PROJECT_ROOT}/.venv/bin/python" - <<'PY'
from paddle_phi_analyzer.frontend.profile import load_locked_header_profile
from pathlib import Path

load_locked_header_profile(Path('configs/header-profile.lock.json'))
PY
  )
}

install_system_tools() {
  [[ "${EUID}" -eq 0 ]] || fail '--install must run as root'
  local before_cuda before_driver simulation
  before_cuda="$(cuda_link)"
  before_driver="$(driver_version)"

  DEBIAN_FRONTEND=noninteractive /usr/bin/apt-get update
  simulation="$(
    LC_ALL=C /usr/bin/apt-get install --simulate --no-install-recommends \
      "${CLANG_PACKAGE}=${CLANG_PACKAGE_VERSION}" \
      "${PROTOC_PACKAGE}=${PROTOC_PACKAGE_VERSION}"
  )"
  if printf '%s\n' "${simulation}" |
    /usr/bin/grep -E '^(Inst|Remv) .*([Nn][Vv][Ii][Dd][Ii][Aa]|[Cc][Uu][Dd][Aa])' >/dev/null; then
    fail 'APT simulation would change an NVIDIA or CUDA package'
  fi
  DEBIAN_FRONTEND=noninteractive /usr/bin/apt-get install -y \
    --no-install-recommends \
    "${CLANG_PACKAGE}=${CLANG_PACKAGE_VERSION}" \
    "${PROTOC_PACKAGE}=${PROTOC_PACKAGE_VERSION}"

  [[ "$(cuda_link)" == "${before_cuda}" ]] ||
    fail '/usr/local/cuda changed during installation'
  [[ "$(driver_version)" == "${before_driver}" ]] ||
    fail 'NVIDIA driver version changed during installation'
}

install_python_environment() {
  local actual_python
  [[ -x "${PYTHON_BIN}" ]] || fail "${PYTHON_BIN} is missing"
  actual_python="$("${PYTHON_BIN}" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))')"
  [[ "${actual_python}" == "${PYTHON_VERSION}" ]] ||
    fail "python must be ${PYTHON_VERSION}, got ${actual_python}"
  "${PYTHON_BIN}" -m venv "${PROJECT_ROOT}/.venv"
  "${PROJECT_ROOT}/.venv/bin/python" -m pip install \
    --disable-pip-version-check \
    --no-deps \
    -r "${PROJECT_ROOT}/requirements-dev.txt"
}

main() {
  local action='--check' environment_mode='verified'
  while [[ "$#" -gt 0 ]]; do
    case "$1" in
      --check|--install) action="$1" ;;
      --mode) shift; [[ "$#" -gt 0 ]] || { usage >&2; exit 2; }; environment_mode="$1" ;;
      --help|-h) usage; exit 0 ;;
      *) usage >&2; exit 2 ;;
    esac
    shift
  done
  [[ "$environment_mode" == 'development' || "$environment_mode" == 'verified' ]] || {
    usage >&2
    exit 2
  }
  case "${action}" in
    --check)
      ;;
    --install)
      [[ "$environment_mode" == 'verified' ]] ||
        fail '--install is only supported for verified mode'
      require_ubuntu_release
      install_system_tools
      install_python_environment
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      usage >&2
      exit 2
      ;;
  esac

  if [[ "$environment_mode" == 'verified' ]]; then
    require_ubuntu_release
  fi
  if [[ "$environment_mode" == 'development' ]]; then
    verify_development_tools
    export PADDLE_PHI_ENV_MODE=development
  else
    verify_system_tools
  fi
  verify_python_environment
  printf 'analysis environment verified\n'
}

main "$@"
