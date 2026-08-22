import json
from pathlib import Path

import pytest

from paddle_phi_analyzer.runtime.environment import (
    EnvironmentError,
    WorkspaceEnvironment,
    load_environment_lock,
    resolve_workspace_environment,
)


def _write_lock(tmp_path: Path) -> Path:
    (tmp_path / '.workspace/toolchain').mkdir(parents=True)
    lock = tmp_path / 'configs/workspace-environment.json'
    lock.parent.mkdir()
    lock.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'environment_id': 'test-workspace-v1',
                'workspace': '.workspace',
                'python': '.workspace/venv/bin/python',
                'clang': '.workspace/toolchain/bin/clang++',
                'protoc': '.workspace/toolchain/bin/protoc',
                'cuda_root': '.workspace/toolchain/cuda',
                'versions': {'clang': '20.1.2', 'cuda': '13.0'},
            }
        ),
        encoding='utf-8',
    )
    return lock


def test_environment_lock_keeps_paths_inside_workspace(tmp_path):
    lock_path = _write_lock(tmp_path)

    lock = load_environment_lock(tmp_path, lock_path)

    assert lock.environment_id == 'test-workspace-v1'
    assert lock.clang == (tmp_path / '.workspace/toolchain/bin/clang++')


def test_environment_lock_rejects_path_escape(tmp_path):
    lock_path = _write_lock(tmp_path)
    payload = json.loads(lock_path.read_text(encoding='utf-8'))
    payload['clang'] = '../outside/clang++'
    lock_path.write_text(json.dumps(payload), encoding='utf-8')

    with pytest.raises(EnvironmentError, match='项目内相对路径'):
        load_environment_lock(tmp_path, lock_path)


def test_environment_validation_requires_workspace_tools(tmp_path):
    lock_path = _write_lock(tmp_path)

    with pytest.raises(EnvironmentError, match='缺少文件'):
        resolve_workspace_environment(tmp_path, path=lock_path)


def test_subprocess_environment_drops_host_library_paths(tmp_path, monkeypatch):
    lock_path = _write_lock(tmp_path)
    lock = load_environment_lock(tmp_path, lock_path)
    monkeypatch.setenv(
        'LD_LIBRARY_PATH',
        '/usr/local/cuda/lib64:'
        f'{tmp_path}/.workspace/toolchain/usr/lib/llvm-20/lib',
    )

    environment = WorkspaceEnvironment(lock=lock, project_root=tmp_path)
    result = environment.subprocess_environment()

    assert '/usr/local/cuda/lib64' not in result['LD_LIBRARY_PATH']
    assert str(tmp_path / '.workspace/toolchain') in result['LD_LIBRARY_PATH']
