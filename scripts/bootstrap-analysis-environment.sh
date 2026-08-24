#!/usr/bin/env bash
set -euo pipefail

# Compatibility entry point. Agent environment setup owns Python and uv;
# native toolchain validation is part of the same locked check.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/bootstrap-agent-environment.sh" "$@"
