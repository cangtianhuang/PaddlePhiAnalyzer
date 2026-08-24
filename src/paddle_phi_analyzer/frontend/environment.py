"""Resolve the self-contained user-space analysis environment.

The host still provides the kernel, libc and (when applicable) the NVIDIA
driver. All tools used by the analyzer are resolved from the project
workspace so a shell's ambient PATH cannot silently change an analysis.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..canonical_io import canonical_json, sha256_bytes

ENVIRONMENT_SCHEMA_VERSION = 1
_ENVIRONMENT_FIELDS = {
    'schema_version',
    'environment_id',
    'workspace',
    'python',
    'uv',
    'uv_lock_sha256',
    'clang',
    'protoc',
    'cuda_root',
    'versions',
}
_VERSION_FIELDS = {'python', 'clang', 'protoc', 'cuda'}


class EnvironmentError(ValueError):
    """Raised when the workspace environment is missing or inconsistent."""


@dataclass(frozen=True)
class WorkspaceEnvironmentLock:
    environment_id: str
    workspace: Path
    python: Path
    python_version: str
    uv: Path
    uv_version: str
    uv_sha256: str
    uv_archive_sha256: str
    uv_lock_sha256: str
    clang: Path
    protoc: Path
    cuda_root: Path
    versions: dict[str, str]


@dataclass(frozen=True)
class WorkspaceEnvironment:
    lock: WorkspaceEnvironmentLock
    project_root: Path
    lock_path: Path

    @property
    def workspace_root(self) -> Path:
        return self.lock.workspace

    @property
    def toolchain_root(self) -> Path:
        return self.workspace_root / 'toolchain'

    @property
    def uv_lock_path(self) -> Path:
        return self.project_root / 'uv.lock'

    @property
    def fingerprint(self) -> str:
        return sha256_bytes(canonical_json(_read_object(self.lock_path)))

    def validate(
        self,
        *,
        require_python: bool = False,
        require_uv: bool = False,
        verify_lock: bool = False,
    ) -> None:
        required = {
            'clang': self.lock.clang,
            'protoc': self.lock.protoc,
            'cuda_root': self.lock.cuda_root,
        }
        if require_python:
            required['python'] = self.lock.python
        if require_uv:
            required['uv'] = self.lock.uv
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
        self._validate_tool_versions()
        if require_python:
            self._validate_python()
        if require_uv:
            self._validate_uv(verify_lock=verify_lock)

    def _validate_python(self) -> None:
        expected_root = self.workspace_root / 'venv'
        if self.lock.python.parent.parent != expected_root:
            raise EnvironmentError(
                f'workspace Python 必须位于 .workspace/venv：{self.lock.python}'
            )
        try:
            result = subprocess.run(
                [
                    str(self.lock.python),
                    '-c',
                    (
                        'import json,sys; print(json.dumps({"version": '
                        '"%d.%d.%d" % sys.version_info[:3], "prefix": '
                        'sys.prefix, "base_prefix": sys.base_prefix}))'
                    ),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            identity = json.loads(result.stdout)
        except (
            OSError,
            subprocess.SubprocessError,
            json.JSONDecodeError,
        ) as error:
            raise EnvironmentError(
                f'workspace Python 无法执行：{self.lock.python}'
            ) from error
        if identity.get('version') != self.lock.python_version:
            raise EnvironmentError(
                'workspace Python 版本不一致：'
                f'期望 {self.lock.python_version}，实际 {identity.get("version")}'
            )
        if (
            Path(identity.get('prefix', '')).resolve()
            != expected_root.resolve()
        ):
            raise EnvironmentError('workspace Python prefix 不在锁定 venv 内')
        if identity.get('base_prefix') == identity.get('prefix'):
            raise EnvironmentError('workspace Python 不是独立虚拟环境')

    def _validate_uv(self, *, verify_lock: bool) -> None:
        expected_root = self.workspace_root / 'uv'
        if self.lock.uv.parent != expected_root:
            raise EnvironmentError(
                f'workspace uv 必须位于 .workspace/uv：{self.lock.uv}'
            )
        if self.lock.uv.is_symlink():
            raise EnvironmentError('workspace uv 不能是符号链接')
        if self._sha256(self.lock.uv) != self.lock.uv_sha256:
            raise EnvironmentError(
                'workspace uv SHA256 与 environment lock 不一致'
            )
        try:
            result = subprocess.run(
                [str(self.lock.uv), '--version'],
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise EnvironmentError(
                f'workspace uv 无法执行：{self.lock.uv}'
            ) from error
        parts = result.stdout.strip().split()
        actual_version = parts[1] if len(parts) >= 2 else ''
        if actual_version != self.lock.uv_version:
            raise EnvironmentError(
                f'workspace uv 版本不一致：期望 {self.lock.uv_version}，实际 {actual_version}'
            )
        if verify_lock:
            if not self.uv_lock_path.is_file():
                raise EnvironmentError(f'uv.lock 不存在：{self.uv_lock_path}')
            if self._sha256(self.uv_lock_path) != self.lock.uv_lock_sha256:
                raise EnvironmentError(
                    'uv.lock SHA256 与 environment lock 不一致'
                )

    def _validate_tool_versions(self) -> None:
        try:
            clang = subprocess.run(
                [str(self.lock.clang), '--version'],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.splitlines()[0]
            protoc = subprocess.run(
                [str(self.lock.protoc), '--version'],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError, IndexError) as error:
            raise EnvironmentError('workspace 原生工具版本无法读取') from error
        if self.lock.versions['clang'] not in clang:
            raise EnvironmentError(
                'workspace Clang 版本与 environment lock 不一致'
            )
        if protoc != f'libprotoc {self.lock.versions["protoc"]}':
            raise EnvironmentError(
                'workspace protoc 版本与 environment lock 不一致'
            )

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        return digest.hexdigest()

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
    if set(payload) != _ENVIRONMENT_FIELDS:
        raise EnvironmentError('workspace 环境锁字段集合无效')
    workspace_value = Path(_text(payload, 'workspace'))
    if workspace_value.is_absolute() or '..' in workspace_value.parts:
        raise EnvironmentError('workspace 必须是项目内相对路径')
    workspace = (root / workspace_value).resolve()
    if workspace.parent != root or workspace.name != '.workspace':
        raise EnvironmentError('workspace 环境根目录必须是项目内的 .workspace')
    versions = payload.get('versions')
    if not isinstance(versions, dict) or set(versions) != _VERSION_FIELDS:
        raise EnvironmentError('workspace 环境锁缺少 versions')
    normalized_versions = {}
    for key, value in versions.items():
        if not isinstance(key, str) or not isinstance(value, str) or not value:
            raise EnvironmentError('workspace 环境 versions 字段无效')
        normalized_versions[key] = value
    python = payload.get('python')
    if not isinstance(python, dict) or set(python) != {'path', 'version'}:
        raise EnvironmentError('workspace 环境 python 字段无效')
    uv = payload.get('uv')
    if not isinstance(uv, dict) or set(uv) != {
        'path',
        'version',
        'sha256',
        'archive_sha256',
    }:
        raise EnvironmentError('workspace 环境 uv 字段无效')
    uv_sha256 = uv.get('sha256')
    uv_archive_sha256 = uv.get('archive_sha256')
    uv_lock_sha256 = payload.get('uv_lock_sha256')
    if (
        not isinstance(uv_sha256, str)
        or re.fullmatch(r'[0-9a-f]{64}', uv_sha256) is None
        or not isinstance(uv_archive_sha256, str)
        or re.fullmatch(r'[0-9a-f]{64}', uv_archive_sha256) is None
    ):
        raise EnvironmentError('workspace 环境 uv SHA256 无效')
    if (
        not isinstance(uv_lock_sha256, str)
        or re.fullmatch(r'[0-9a-f]{64}', uv_lock_sha256) is None
    ):
        raise EnvironmentError('workspace 环境 uv.lock SHA256 无效')
    return WorkspaceEnvironmentLock(
        environment_id=_text(payload, 'environment_id'),
        workspace=workspace,
        python=_relative_path(
            python, 'path', project_root=root, workspace=workspace
        ),
        python_version=_text(python, 'version'),
        uv=_relative_path(uv, 'path', project_root=root, workspace=workspace),
        uv_version=_text(uv, 'version'),
        uv_sha256=uv_sha256,
        uv_archive_sha256=uv_archive_sha256,
        uv_lock_sha256=uv_lock_sha256,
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
    require_uv: bool = False,
    verify_lock: bool = False,
    path: Path | None = None,
) -> WorkspaceEnvironment:
    environment = WorkspaceEnvironment(
        lock=load_environment_lock(project_root, path),
        project_root=project_root.resolve(),
        lock_path=(
            path or project_root / 'configs' / 'workspace-environment.json'
        ).resolve(),
    )
    environment.validate(
        require_python=require_python,
        require_uv=require_uv,
        verify_lock=verify_lock,
    )
    return environment
