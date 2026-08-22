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
from pathlib import Path

import pytest

from paddle_phi_analyzer.frontend.workspace import (
    WorkspaceConfigError,
    load_analysis_target,
    load_source_lock,
    verify_analysis_target,
)


def _git(directory: Path, *arguments: str) -> str:
    result = subprocess.run(
        ['git', '-C', str(directory), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _prepare_workspace(tmp_path: Path) -> tuple[Path, Path, Path, str]:
    paddle = tmp_path / '.workspace' / 'paddle'
    source = paddle / 'paddle/phi/kernels/gpu/load_kernel.cu'
    source.parent.mkdir(parents=True)
    source.write_text(
        'PD_REGISTER_KERNEL('
        'load, GPU, ALL_LAYOUT, phi::LoadKernel, float) {}\n',
        encoding='utf-8',
    )
    _git(paddle, 'init', '-b', 'develop')
    _git(paddle, 'add', '.')
    _git(
        paddle,
        '-c',
        'user.name=Test',
        '-c',
        'user.email=test@example.com',
        'commit',
        '-m',
        'fixture',
    )
    commit = _git(paddle, 'rev-parse', 'HEAD')
    _git(
        paddle,
        'remote',
        'add',
        'origin',
        'https://github.com/PaddlePaddle/Paddle.git',
    )

    configs = tmp_path / 'configs'
    configs.mkdir()
    lock_path = configs / 'paddle-source.lock.json'
    lock_path.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'repository': 'https://github.com/PaddlePaddle/Paddle.git',
                'branch': 'develop',
                'commit': commit,
                'workspace': '.workspace/paddle',
                'shallow': False,
            }
        ),
        encoding='utf-8',
    )
    target_path = configs / 'analysis-target.json'
    target_path.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'target_id': 'load-gpu-float',
                'paddle_commit': commit,
                'kernel_name': 'load',
                'backend': 'GPU',
                'layout': 'ALL_LAYOUT',
                'dtype': 'float',
                'source': 'paddle/phi/kernels/gpu/load_kernel.cu',
                'entry': 'phi::LoadKernel',
                'entry_type': 'void ()',
            }
        ),
        encoding='utf-8',
    )
    return paddle, lock_path, target_path, commit


def test_verify_analysis_target_accepts_locked_single_kernel(tmp_path):
    _, lock_path, target_path, commit = _prepare_workspace(tmp_path)

    lock = load_source_lock(lock_path)
    target = load_analysis_target(target_path)
    result = verify_analysis_target(lock, target, project_root=tmp_path)

    assert result.commit == commit
    assert result.kernel_name == 'load'
    assert result.entry == 'phi::LoadKernel'
    assert result.entry_type == 'void ()'
    assert result.inventory_id.startswith('load/GPU/ALL_LAYOUT/float/')


def test_verify_analysis_target_rejects_commit_mismatch(tmp_path):
    _, lock_path, target_path, _ = _prepare_workspace(tmp_path)
    payload = json.loads(target_path.read_text(encoding='utf-8'))
    payload['paddle_commit'] = '0' * 40
    target_path.write_text(json.dumps(payload), encoding='utf-8')

    with pytest.raises(WorkspaceConfigError, match='目标与 Paddle 版本不一致'):
        verify_analysis_target(
            load_source_lock(lock_path),
            load_analysis_target(target_path),
            project_root=tmp_path,
        )


def test_verify_analysis_target_rejects_dirty_source(tmp_path):
    paddle, lock_path, target_path, _ = _prepare_workspace(tmp_path)
    (paddle / 'paddle/phi/kernels/gpu/load_kernel.cu').write_text(
        '// changed\n',
        encoding='utf-8',
    )

    with pytest.raises(WorkspaceConfigError, match='Paddle 工作区存在修改'):
        verify_analysis_target(
            load_source_lock(lock_path),
            load_analysis_target(target_path),
            project_root=tmp_path,
        )
