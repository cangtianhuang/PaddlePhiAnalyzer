import json
from pathlib import Path

import pytest

from paddle_phi_analyzer.canonical_io import canonical_json, sha256_bytes
from paddle_phi_analyzer.frontend.environment import (
    EnvironmentError,
    load_environment_lock,
    resolve_workspace_environment,
)

PROJECT_ROOT = Path(__file__).parents[3]
LOCK_PATH = PROJECT_ROOT / 'configs' / 'workspace-environment.json'


def test_workspace_environment_validates_python_uv_lock_and_toolchain():
    environment = resolve_workspace_environment(
        PROJECT_ROOT,
        require_python=True,
        require_uv=True,
        verify_lock=True,
    )

    assert (
        environment.lock.python == PROJECT_ROOT / '.workspace/venv/bin/python'
    )
    assert environment.lock.python_version == '3.12.13'
    assert environment.lock.uv == PROJECT_ROOT / '.workspace/uv/uv'
    assert environment.lock.uv_version == '0.12.5'


def test_workspace_environment_rejects_uv_lock_drift(tmp_path):
    payload = json.loads(LOCK_PATH.read_text(encoding='utf-8'))
    payload['uv_lock_sha256'] = '0' * 64
    lock = tmp_path / 'workspace-environment.json'
    lock.write_text(json.dumps(payload), encoding='utf-8')

    with pytest.raises(EnvironmentError, match='uv.lock SHA256'):
        resolve_workspace_environment(
            PROJECT_ROOT,
            path=lock,
            require_uv=True,
            verify_lock=True,
        )


def test_workspace_environment_rejects_python_outside_workspace(tmp_path):
    payload = json.loads(LOCK_PATH.read_text(encoding='utf-8'))
    payload['python']['path'] = '/usr/local/bin/python'
    lock = tmp_path / 'workspace-environment.json'
    lock.write_text(json.dumps(payload), encoding='utf-8')

    with pytest.raises(EnvironmentError, match='项目内相对路径'):
        load_environment_lock(PROJECT_ROOT, lock)


def test_workspace_environment_fingerprint_uses_loaded_lock(tmp_path):
    payload = json.loads(LOCK_PATH.read_text(encoding='utf-8'))
    lock = tmp_path / 'workspace-environment.json'
    lock.write_text(json.dumps(payload), encoding='utf-8')

    environment = resolve_workspace_environment(PROJECT_ROOT, path=lock)

    assert environment.fingerprint == sha256_bytes(canonical_json(payload))
