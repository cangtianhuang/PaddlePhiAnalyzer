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

import subprocess
from pathlib import Path

SCRIPT = Path('scripts/bootstrap-analysis-environment.sh')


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
    assert 'workspace_tool clang' in source
    assert 'workspace_tool protoc' in source
    assert 'workspace_tool python' in source
    assert 'apt-get' not in source
    assert '--no-deps' in source
    assert '${LD_LIBRARY_PATH' not in source
    lock = Path('configs/workspace-environment.json').read_text(
        encoding='utf-8'
    )
    assert '20.1.2' in lock
    assert '3.21.12' in lock
    assert '13.0' in lock


def test_plugin_prefers_project_virtual_environment():
    wrapper = Path('plugins/paddle-phi-analyzer/scripts/phi-tool').read_text(
        encoding='utf-8'
    )

    assert '${PROJECT_ROOT}/.workspace/venv/bin/python' in wrapper
    assert 'workspace-env.sh' in wrapper
