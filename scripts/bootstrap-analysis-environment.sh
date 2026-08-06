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

usage() {
  printf 'Usage: %s [--check|--install]\n' "${0##*/}"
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

verify_python_environment() {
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
    "${PROJECT_ROOT}/.venv/bin/python" - <<'PY'
from tools.phi_boundary_analyzer.profile import load_locked_header_profile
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
  local mode="${1:---check}"
  [[ "$#" -le 1 ]] || {
    usage >&2
    exit 2
  }
  case "${mode}" in
    --check)
      ;;
    --install)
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

  require_ubuntu_release
  verify_system_tools
  verify_python_environment
  printf 'analysis environment verified\n'
}

main "$@"
