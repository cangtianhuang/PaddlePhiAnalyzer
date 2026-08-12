#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" == "prepare" ]]; then
  shift
  exec python3 "$ROOT/scripts/run-agent-acceptance-loop.py" prepare --project-root "$ROOT" "$@"
fi

exec python3 "$ROOT/scripts/run-agent-acceptance-loop.py" "$@"
