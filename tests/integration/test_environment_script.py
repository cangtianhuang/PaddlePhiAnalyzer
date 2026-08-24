# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import subprocess
from pathlib import Path

SCRIPT = Path('scripts/bootstrap-agent-environment.sh')


def test_environment_script_has_valid_shell_syntax():
    result = subprocess.run(
        ['bash', '-n', str(SCRIPT)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_environment_script_pins_analysis_tool_versions():
    source = SCRIPT.read_text(encoding='utf-8')

    assert 'WORKSPACE_ROOT="${PROJECT_ROOT}/.workspace"' in source
    assert 'UV_PROJECT_ENVIRONMENT' in source
    assert '--locked' in source
    assert '--group dev' in source
    assert 'uv.sha256' in source
    assert 'archive_sha256' in source
    assert 'uv_lock_sha256' in source
    assert 'apt-get' not in source
    assert '--offline' in source
    lock = Path('configs/workspace-environment.json').read_text(
        encoding='utf-8'
    )
    assert '20.1.2' in lock
    assert '3.21.12' in lock
    assert '13.0' in lock
    assert '0.12.5' in lock


def test_plugin_prefers_project_virtual_environment():
    wrapper = Path('plugins/paddle-phi-analyzer/scripts/phi-tool').read_text(
        encoding='utf-8'
    )

    assert '${PROJECT_ROOT}/.workspace/venv/bin/python' in wrapper
    assert 'workspace-env.sh' in wrapper
    assert 'PYTHON:-' not in wrapper


def test_plugin_ignores_external_python_override():
    result = subprocess.run(
        ['plugins/paddle-phi-analyzer/scripts/phi-tool', '--help'],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, 'PYTHON': '/definitely/missing/python'},
    )

    assert result.returncode == 0, result.stderr
    assert 'PHI' in result.stdout


def test_agent_environment_check_returns_machine_readable_success():
    result = subprocess.run(
        [str(SCRIPT), '--check', '--json'],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload['status'] == 'ok'
    assert payload['diagnostics'] == []


def test_recreate_requires_explicit_confirmation():
    result = subprocess.run(
        [str(SCRIPT), '--recreate', '--json'],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 13
    payload = json.loads(result.stdout)
    assert payload['status'] == 'blocked'
    assert payload['diagnostics'][0]['code'] == 'confirmation-required'


def test_recreate_blocks_open_sessions():
    result = subprocess.run(
        [str(SCRIPT), '--recreate', '--confirm', '--json'],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 12
    payload = json.loads(result.stdout)
    assert payload['status'] == 'blocked'
    assert payload['diagnostics'][0]['code'] == 'active-session'


def test_workspace_env_resolves_project_root_without_caller_variable():
    result = subprocess.run(
        [
            'bash',
            '-c',
            'unset PROJECT_ROOT; source scripts/workspace-env.sh; '
            'printf "%s\\n%s\\n" "$PROJECT_ROOT" "$PADDLE_PHI_UV"',
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    project_root, uv = result.stdout.splitlines()
    assert Path(project_root).resolve() == Path('.').resolve()
    assert Path(uv).resolve() == Path('.workspace/uv/uv').resolve()
