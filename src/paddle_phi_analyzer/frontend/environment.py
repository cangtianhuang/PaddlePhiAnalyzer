"""Resolve the self-contained user-space analysis environment.

The host still provides the kernel, libc and (when applicable) the NVIDIA
driver. All tools used by the analyzer are resolved from the project
workspace so a shell's ambient PATH cannot silently change an analysis.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ENVIRONMENT_SCHEMA_VERSION = 1


class EnvironmentError(ValueError):
    """Raised when the workspace environment is missing or inconsistent."""


@dataclass(frozen=True)
class WorkspaceEnvironmentLock:
    environment_id: str
    workspace: Path
    python: Path
    clang: Path
    protoc: Path
    cuda_root: Path
    versions: dict[str, str]


@dataclass(frozen=True)
class WorkspaceEnvironment:
    lock: WorkspaceEnvironmentLock
    project_root: Path

    @property
    def workspace_root(self) -> Path:
        return self.lock.workspace

    @property
    def toolchain_root(self) -> Path:
        return self.workspace_root / 'toolchain'

    def validate(self, *, require_python: bool = False) -> None:
        required = {
            'clang': self.lock.clang,
            'protoc': self.lock.protoc,
            'cuda_root': self.lock.cuda_root,
        }
        if require_python:
            required['python'] = self.lock.python
        missing = [
            f'{name}={path}'
            for name, path in required.items()
            if not path.exists()
        ]
        if missing:
            raise EnvironmentError(
                'workspace 环境缺少文件：' + ', '.join(missing)
            )
        if not self.lock.clang.is_file() or not os.access(
            self.lock.clang, os.X_OK
        ):
            raise EnvironmentError(
                f'workspace Clang 不可执行：{self.lock.clang}'
            )
        if not self.lock.protoc.is_file() or not os.access(
            self.lock.protoc, os.X_OK
        ):
            raise EnvironmentError(
                f'workspace protoc 不可执行：{self.lock.protoc}'
            )
        if not (self.lock.cuda_root / 'include' / 'cuda_runtime.h').is_file():
            raise EnvironmentError(
                'workspace CUDA headers 不完整：'
                f'{self.lock.cuda_root / "include"}'
            )

    def subprocess_environment(
        self, base: dict[str, str] | None = None
    ) -> dict[str, str]:
        """Return a deterministic environment for analyzer subprocesses."""
        environment = dict(os.environ if base is None else base)
        bin_paths = (
            self.toolchain_root / 'usr' / 'lib' / 'llvm-20' / 'bin',
            self.toolchain_root / 'usr' / 'bin',
        )
        path_entries = [str(path) for path in bin_paths if path.is_dir()]
        path_entries.extend(
            item
            for item in environment.get('PATH', '').split(os.pathsep)
            if item
        )
        environment['PATH'] = os.pathsep.join(path_entries)
        lib_paths = (
            self.toolchain_root / 'usr' / 'lib' / 'x86_64-linux-gnu',
            self.toolchain_root / 'usr' / 'lib' / 'llvm-20' / 'lib',
        )
        workspace_root = self.toolchain_root.resolve()
        ld_entries = [str(path) for path in lib_paths if path.is_dir()]
        ld_entries.extend(
            item
            for item in environment.get('LD_LIBRARY_PATH', '').split(os.pathsep)
            if item
            and Path(item).expanduser().resolve().is_relative_to(workspace_root)
        )
        if ld_entries:
            environment['LD_LIBRARY_PATH'] = os.pathsep.join(ld_entries)
        environment['PADDLE_PHI_CLANG'] = str(self.lock.clang)
        environment['PADDLE_PHI_PROTOC'] = str(self.lock.protoc)
        environment['CUDA_HOME'] = str(self.lock.cuda_root)
        environment['CUDA_PATH'] = str(self.lock.cuda_root)
        return environment


def _read_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError as error:
        raise EnvironmentError(f'workspace 环境锁不存在：{path}') from error
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise EnvironmentError(f'workspace 环境锁无法读取：{path}') from error
    if not isinstance(payload, dict):
        raise EnvironmentError('workspace 环境锁根节点必须是对象')
    return payload


def _text(payload: dict[str, Any], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value:
        raise EnvironmentError(f'workspace 环境锁字段无效：{field}')
    return value


def _relative_path(
    payload: dict[str, Any], field: str, *, project_root: Path, workspace: Path
) -> Path:
    value = Path(_text(payload, field))
    if value.is_absolute() or '..' in value.parts:
        raise EnvironmentError(
            f'workspace 环境路径必须是项目内相对路径：{field}'
        )
    # Check lexically: a workspace virtualenv may symlink its interpreter to
    # the host bootstrap Python. Existence and executability are checked later.
    absolute = (project_root / value).absolute()
    if not absolute.is_relative_to(workspace):
        raise EnvironmentError(
            f'workspace 环境路径必须位于 .workspace：{field}'
        )
    return absolute


def load_environment_lock(
    project_root: Path,
    path: Path | None = None,
) -> WorkspaceEnvironmentLock:
    """Load and validate the checked-in workspace environment contract."""
    root = project_root.resolve()
    lock_path = path or root / 'configs' / 'workspace-environment.json'
    payload = _read_object(lock_path)
    if payload.get('schema_version') != ENVIRONMENT_SCHEMA_VERSION:
        raise EnvironmentError('仅支持 workspace 环境锁 schema_version=1')
    workspace_value = Path(_text(payload, 'workspace'))
    if workspace_value.is_absolute() or '..' in workspace_value.parts:
        raise EnvironmentError('workspace 必须是项目内相对路径')
    workspace = (root / workspace_value).resolve()
    if workspace.parent != root or workspace.name != '.workspace':
        raise EnvironmentError('workspace 环境根目录必须是项目内的 .workspace')
    versions = payload.get('versions')
    if not isinstance(versions, dict) or not versions:
        raise EnvironmentError('workspace 环境锁缺少 versions')
    normalized_versions = {}
    for key, value in versions.items():
        if not isinstance(key, str) or not isinstance(value, str) or not value:
            raise EnvironmentError('workspace 环境 versions 字段无效')
        normalized_versions[key] = value
    return WorkspaceEnvironmentLock(
        environment_id=_text(payload, 'environment_id'),
        workspace=workspace,
        python=_relative_path(
            payload, 'python', project_root=root, workspace=workspace
        ),
        clang=_relative_path(
            payload, 'clang', project_root=root, workspace=workspace
        ),
        protoc=_relative_path(
            payload, 'protoc', project_root=root, workspace=workspace
        ),
        cuda_root=_relative_path(
            payload, 'cuda_root', project_root=root, workspace=workspace
        ),
        versions=normalized_versions,
    )


def resolve_workspace_environment(
    project_root: Path,
    *,
    require_python: bool = False,
    path: Path | None = None,
) -> WorkspaceEnvironment:
    environment = WorkspaceEnvironment(
        lock=load_environment_lock(project_root, path),
        project_root=project_root.resolve(),
    )
    environment.validate(require_python=require_python)
    return environment
