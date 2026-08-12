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
import subprocess
import sys
from pathlib import Path


def run_cli(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            '-m',
            'tools.phi_boundary_analyzer.cli',
            *arguments,
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def test_help_lists_current_commands_in_chinese():
    result = run_cli('--help')

    assert result.returncode == 0
    assert 'PHI 边界静态分析器' in result.stdout
    assert 'inventory' in result.stdout
    assert '检查一个明确的 Kernel 注册' in result.stdout
    assert 'parse' not in result.stdout
    assert 'target-check' in result.stdout
    assert '检查固定版本和单 Kernel 目标' in result.stdout
    assert 'run-create' in result.stdout
    assert '为外部 Agent 创建单 Kernel 分析运行' in result.stdout
    assert 'run-revise' in result.stdout
    assert 'run-list' in result.stdout
    assert '列出可恢复的单 Kernel 分析运行' in result.stdout
    assert 'run-status' in result.stdout
    assert 'run-target-check' in result.stdout
    assert 'run-source-read' in result.stdout
    assert 'run-input-describe' in result.stdout
    assert 'run-dependency-list' in result.stdout
    assert 'run-dependency-select' in result.stdout
    assert 'run-dependency-source-read' in result.stdout
    assert 'run-report-build' in result.stdout
    assert 'run-dependency-model' in result.stdout
    assert 'run-model-call-list' in result.stdout
    assert 'run-model-call-select' in result.stdout
    assert 'run-model-call-source-read' in result.stdout
    assert 'run-model-call-model' in result.stdout
    assert 'run-boundary-compose' in result.stdout
    assert 'run-boundary-condition-build' in result.stdout
    assert 'run-path-check' in result.stdout
    assert 'run-classify' in result.stdout


def test_removed_parse_command_returns_nonzero():
    result = run_cli('parse')

    assert result.returncode != 0
    assert 'invalid choice' in result.stderr


def test_unknown_command_returns_nonzero():
    result = run_cli('unknown-command')

    assert result.returncode != 0
    assert 'invalid choice' in result.stderr


def test_inventory_command_outputs_deterministic_json():
    fixture = Path('test/tools/phi_boundary_analyzer/fixtures/registrations.cu')
    result = run_cli(
        'inventory',
        '--source',
        str(fixture),
        '--kernel',
        'relu',
        '--backend',
        'GPU',
        '--layout',
        'ALL_LAYOUT',
        '--dtype',
        'float',
        '--format',
        'json',
    )

    assert result.returncode == 0
    payload = json.loads(result.stdout)
    ids = [item['inventory_id'] for item in payload['kernels']]
    assert ids == sorted(ids)
    assert len(payload['kernels']) == 1
    assert {item['kernel_name'] for item in payload['kernels']} == {'relu'}
    assert payload['kernels'][0]['dtype'] == 'float'
    assert payload['diagnostics'] == []


def test_inventory_command_rejects_missing_kernel_target():
    fixture = Path('test/tools/phi_boundary_analyzer/fixtures/registrations.cu')

    result = run_cli('inventory', '--source', str(fixture))

    assert result.returncode != 0
    assert '--kernel' in result.stderr


def test_inventory_command_rejects_unknown_kernel():
    fixture = Path('test/tools/phi_boundary_analyzer/fixtures/registrations.cu')

    result = run_cli(
        'inventory',
        '--source',
        str(fixture),
        '--kernel',
        'missing',
        '--backend',
        'GPU',
        '--layout',
        'ALL_LAYOUT',
        '--dtype',
        'float',
    )

    assert result.returncode == 2
    assert '目标 Kernel 注册匹配数为 0，期望 1' in result.stderr
    assert 'missing/GPU/ALL_LAYOUT/float' in result.stderr
