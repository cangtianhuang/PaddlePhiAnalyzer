#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${PROJECT_ROOT}/scripts/workspace-env.sh"
if [[ -n "${PYTHON:-}" ]]; then
  PYTHON_BIN="${PYTHON}"
elif [[ -x "${PROJECT_ROOT}/.workspace/venv/bin/python" ]]; then
  PYTHON_BIN="${PROJECT_ROOT}/.workspace/venv/bin/python"
else
  printf 'workspace Python missing: %s\n' \
    "${PROJECT_ROOT}/.workspace/venv/bin/python" >&2
  exit 1
fi
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON_BIN}" -m paddle_phi_analyzer.agent_workflow "$@"
