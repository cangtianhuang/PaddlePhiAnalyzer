#!/usr/bin/env bash
set -euo pipefail

readonly SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
readonly LOCK_PATH="${PROJECT_ROOT}/configs/workspace-environment.json"
readonly WORKSPACE_ROOT="${PROJECT_ROOT}/.workspace"
readonly UV_PATH="${WORKSPACE_ROOT}/uv/uv"
readonly VENV_PATH="${WORKSPACE_ROOT}/venv"
readonly CACHE_PATH="${WORKSPACE_ROOT}/uv-cache"
readonly ENVIRONMENT_LOCK_PATH="${WORKSPACE_ROOT}/.environment.lock"
readonly BOOTSTRAP_PYTHON="${PADDLE_PHI_BOOTSTRAP_PYTHON:-/usr/local/bin/python}"
readonly UV_VERSION="0.12.5"
readonly UV_RELEASE_URL="https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz"

MODE=check
JSON_OUTPUT=0
CONFIRM=0
OLD_VENV_PATH=''
RECREATE_MODE=0

acquire_environment_lock() {
  local mode="${1:-exclusive}"
  command -v flock >/dev/null || fail 'flock is required for environment locking' flock-missing 10
  exec {ENVIRONMENT_LOCK_FD}>"${ENVIRONMENT_LOCK_PATH}"
  if [[ "${mode}" == shared ]]; then
    flock -s "${ENVIRONMENT_LOCK_FD}"
  else
    flock -x "${ENVIRONMENT_LOCK_FD}"
  fi || fail 'cannot lock workspace environment' environment-lock-failed 10
}

restore_recreated_venv() {
  local status="$?"
  if [[ -z "${OLD_VENV_PATH}" || ! -d "${OLD_VENV_PATH}" ]]; then
    return "${status}"
  fi
  if [[ "${status}" -ne 0 ]]; then
    rm -rf "${VENV_PATH}"
    mv "${OLD_VENV_PATH}" "${VENV_PATH}"
  else
    rm -rf "${OLD_VENV_PATH}"
  fi
  return "${status}"
}

json_escape() {
  "${BOOTSTRAP_PYTHON}" - "$1" <<'PY'
import json
import sys
print(json.dumps(sys.argv[1], ensure_ascii=False))
PY
}

report() {
  local status="$1" message="$2" code="${3:-}"
  if [[ "${JSON_OUTPUT}" == 1 ]]; then
    printf '{"tool":"bootstrap-agent-environment","status":"%s","data":{"message":%s},"diagnostics":%s}\n' \
      "${status}" "$(json_escape "${message}")" \
      "$(if [[ -n "${code}" ]]; then printf '[{"code":%s}]' "$(json_escape "${code}")"; else printf '[]'; fi)"
  else
    printf '%s: %s\n' "${status}" "${message}"
  fi
}

fail() {
  report blocked "$1" "${2:-environment-error}"
  exit "${3:-10}"
}

require_lock() {
  [[ -f "${LOCK_PATH}" ]] || fail "workspace environment lock is missing: ${LOCK_PATH}" lock-missing 11
  if [[ ! -d "${WORKSPACE_ROOT}" ]]; then
    if [[ "${MODE}" == install ]]; then
      mkdir -p "${WORKSPACE_ROOT}"
    else
      fail "workspace directory is missing: ${WORKSPACE_ROOT}" workspace-missing 10
    fi
  fi
}

lock_value() {
  "${BOOTSTRAP_PYTHON}" - "${LOCK_PATH}" "$1" <<'PY'
import json
import sys
from pathlib import Path
value = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
for field in sys.argv[2].split('.'):
    value = value[field]
print(value)
PY
}

sha256() { sha256sum "$1" | awk '{print $1}'; }

check_python() {
  [[ -x "${VENV_PATH}/bin/python" ]] || fail "workspace Python missing: ${VENV_PATH}/bin/python" python-missing 10
  "${VENV_PATH}/bin/python" - "${VENV_PATH}" "$(lock_value python.version)" <<'PY' || fail 'workspace Python identity does not match lock' python-mismatch 11
import sys
from pathlib import Path
if '.'.join(str(x) for x in sys.version_info[:3]) != sys.argv[2]:
    raise SystemExit(1)
if Path(sys.prefix).resolve() != Path(sys.argv[1]).resolve() or sys.prefix == sys.base_prefix:
    raise SystemExit(1)
PY
}

check_uv() {
  [[ -x "${UV_PATH}" ]] || fail "workspace uv missing: ${UV_PATH}" uv-missing 10
  [[ "$(sha256 "${UV_PATH}")" == "$(lock_value uv.sha256)" ]] || fail 'workspace uv SHA256 does not match lock' uv-hash-mismatch 11
  [[ "$("${UV_PATH}" --version | awk '{print $2}')" == "$(lock_value uv.version)" ]] || fail 'workspace uv version does not match lock' uv-version-mismatch 11
}

check_lock_hash() {
  [[ -f "${PROJECT_ROOT}/uv.lock" ]] || fail 'uv.lock is missing' uv-lock-missing 11
  [[ "$(sha256 "${PROJECT_ROOT}/uv.lock")" == "$(lock_value uv_lock_sha256)" ]] || fail 'uv.lock SHA256 does not match environment lock' uv-lock-hash-mismatch 12
}

check_toolchain() {
  local clang="${WORKSPACE_ROOT}/toolchain/usr/lib/llvm-20/bin/clang++"
  local protoc="${WORKSPACE_ROOT}/toolchain/usr/bin/protoc"
  [[ -x "${clang}" ]] || fail 'workspace Clang is missing' clang-missing 10
  [[ -x "${protoc}" ]] || fail 'workspace protoc is missing' protoc-missing 10
  "${clang}" --version | head -n 1 | grep -F 'Ubuntu clang version 20.1.2' >/dev/null || fail 'workspace Clang version mismatch' clang-version-mismatch 11
  [[ "$("${protoc}" --version)" == 'libprotoc 3.21.12' ]] || fail 'workspace protoc version mismatch' protoc-version-mismatch 11
  [[ -f "${WORKSPACE_ROOT}/toolchain/cuda-13.0/include/cuda_runtime.h" ]] || fail 'workspace CUDA headers are missing' cuda-missing 10
}

check_packages() {
  "${UV_PATH}" sync --locked --group dev --dry-run --offline --directory "${PROJECT_ROOT}" >/dev/null 2>&1 || fail 'locked Python dependencies are not satisfied' dependency-mismatch 11
  UV_PROJECT_ENVIRONMENT="${VENV_PATH}" "${UV_PATH}" pip check --python "${VENV_PATH}/bin/python" >/dev/null 2>&1 || fail 'installed Python dependencies are not satisfied' dependency-mismatch 11
}

active_sessions() {
  "${BOOTSTRAP_PYTHON}" - "${WORKSPACE_ROOT}/sessions" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
for graph in root.glob('*/graph.json'):
    try:
        payload = json.loads(graph.read_text(encoding='utf-8'))
        session = payload.get('session')
        if not isinstance(session, dict):
            raise SystemExit(1)
        if session.get('status') == 'OPEN':
            raise SystemExit(1)
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise SystemExit(1)
PY
}

install_uv() {
  if [[ -x "${UV_PATH}" ]]; then check_uv; return; fi
  command -v curl >/dev/null || fail 'curl is required to install uv' curl-missing 10
  command -v tar >/dev/null || fail 'tar is required to install uv' tar-missing 10
  mkdir -p "${WORKSPACE_ROOT}/uv"
  local tmp="$(mktemp -d "${WORKSPACE_ROOT}/.uv-install.XXXXXX")"
  curl --fail --location --silent --show-error "${PADDLE_PHI_UV_URL:-${UV_RELEASE_URL}}" --output "${tmp}/uv.tar.gz" || fail 'uv download failed' uv-download-failed 10
  [[ "$(sha256 "${tmp}/uv.tar.gz")" == "$(lock_value uv.archive_sha256)" ]] || fail 'downloaded uv archive SHA256 does not match lock' uv-archive-hash-mismatch 12
  mkdir "${tmp}/extract"
  tar -xzf "${tmp}/uv.tar.gz" -C "${tmp}/extract" || fail 'uv archive extraction failed' uv-extract-failed 10
  local candidate="${tmp}/extract/uv-x86_64-unknown-linux-gnu/uv"
  [[ -f "${candidate}" ]] || fail 'uv archive layout is invalid' uv-layout-invalid 12
  [[ "$(sha256 "${candidate}")" == "$(lock_value uv.sha256)" ]] || fail 'downloaded uv SHA256 does not match lock' uv-hash-mismatch 12
  chmod 0755 "${candidate}"
  mv "${candidate}" "${UV_PATH}"
  check_uv
}

sync_dependencies() {
  mkdir -p "${CACHE_PATH}"
  UV_PROJECT_ENVIRONMENT="${VENV_PATH}" UV_CACHE_DIR="${CACHE_PATH}" \
    "${UV_PATH}" sync --locked --group dev --directory "${PROJECT_ROOT}" || fail 'uv dependency sync failed' dependency-sync-failed 10
}

print_env() {
  printf 'PROJECT_ROOT=%s\nPADDLE_PHI_PYTHON=%s\nPADDLE_PHI_UV=%s\nPADDLE_PHI_CLANG=%s\nPADDLE_PHI_PROTOC=%s\nCUDA_HOME=%s\nVIRTUAL_ENV=%s\n' \
    "${PROJECT_ROOT}" "${VENV_PATH}/bin/python" "${UV_PATH}" \
    "${WORKSPACE_ROOT}/toolchain/usr/lib/llvm-20/bin/clang++" \
    "${WORKSPACE_ROOT}/toolchain/usr/bin/protoc" \
    "${WORKSPACE_ROOT}/toolchain/cuda-13.0" "${VENV_PATH}"
}

main() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --check) MODE=check ;;
      --install) MODE=install ;;
      --recreate) MODE=recreate ;;
      --confirm) CONFIRM=1 ;;
      --print-env) MODE=print-env ;;
      --json) JSON_OUTPUT=1 ;;
      --help|-h) printf 'Usage: %s [--check|--install|--recreate --confirm|--print-env] [--json]\n' "${0##*/}"; return 0 ;;
      *) report invalid "unknown argument: $1" argument-invalid; return 2 ;;
    esac
    shift
  done
  require_lock
  if [[ "${MODE}" == print-env ]]; then print_env; return 0; fi
  if [[ "${MODE}" == recreate ]]; then
    [[ "${CONFIRM}" == 1 ]] || fail '--recreate requires --confirm' confirmation-required 13
    RECREATE_MODE=1
    acquire_environment_lock
    active_sessions || fail 'cannot recreate while an analysis session is open' active-session 12
    if [[ -d "${VENV_PATH}" ]]; then
      OLD_VENV_PATH="${VENV_PATH}.old.$$"
      mv "${VENV_PATH}" "${OLD_VENV_PATH}"
      trap restore_recreated_venv EXIT
    fi
    "${BOOTSTRAP_PYTHON}" -m venv "${VENV_PATH}" || fail 'venv creation failed' venv-create-failed 10
    MODE=install
  fi
  if [[ "${MODE}" == install ]]; then
    if [[ "${RECREATE_MODE}" == 0 ]]; then
      acquire_environment_lock
      active_sessions || fail 'cannot install while an analysis session is open' active-session 12
    fi
    install_uv
    check_lock_hash
    if [[ -x "${VENV_PATH}/bin/python" ]]; then
      check_python
    else
      "${BOOTSTRAP_PYTHON}" -m venv "${VENV_PATH}" || fail 'venv creation failed' venv-create-failed 10
    fi
    sync_dependencies
  else
    acquire_environment_lock shared
    check_uv
    check_lock_hash
    check_python
  fi
  check_toolchain
  check_packages
  report ok 'agent environment verified'
}

main "$@"
