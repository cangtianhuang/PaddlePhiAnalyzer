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

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .inventory import scan_registration_file


class WorkspaceConfigError(ValueError):
    pass


@dataclass(frozen=True)
class PaddleSourceLock:
    commit: str
    workspace: Path


@dataclass(frozen=True)
class KernelTarget:
    target_id: str
    kernel_name: str
    backend: str
    layout: str
    dtype: str
    source: Path
    entry: str
    entry_type: str | None = None


@dataclass(frozen=True)
class ResolvedKernelTarget:
    target_id: str
    workspace: Path
    paddle_commit: str
    kernel_name: str
    backend: str
    layout: str
    dtype: str
    source: Path
    entry: str
    entry_type: str | None


SOURCE_LOCK_SCHEMA_VERSION = 2
TARGET_SCHEMA_VERSION = 2
_SAFE_ID = re.compile(r'^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$')
_SOURCE_LOCK_FIELDS = frozenset({'schema_version', 'commit', 'workspace'})
_TARGET_REQUIRED_FIELDS = frozenset(
    {
        'schema_version',
        'target_id',
        'kernel_name',
        'backend',
        'layout',
        'dtype',
        'source',
        'entry',
    }
)


def _load_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError as error:
        raise WorkspaceConfigError(f'配置文件不存在：{path}') from error
    except json.JSONDecodeError as error:
        raise WorkspaceConfigError(f'配置文件不是有效 JSON：{path}') from error
    if not isinstance(value, dict):
        raise WorkspaceConfigError(f'配置根节点必须是对象：{path}')
    return value


def _required_text(value: dict[str, Any], field: str) -> str:
    result = value.get(field)
    if not isinstance(result, str) or not result:
        raise WorkspaceConfigError(f'配置字段必须是非空字符串：{field}')
    return result


def _commit(value: dict[str, Any], field: str) -> str:
    result = _required_text(value, field).lower()
    if re.fullmatch(r'[0-9a-f]{40}', result) is None:
        raise WorkspaceConfigError(f'配置字段必须是完整 Git commit：{field}')
    return result


def _relative_path(value: dict[str, Any], field: str) -> Path:
    result = Path(_required_text(value, field))
    if result.is_absolute() or '..' in result.parts:
        raise WorkspaceConfigError(f'配置字段必须是安全相对路径：{field}')
    return result


def load_source_lock(path: Path) -> PaddleSourceLock:
    value = _load_object(path)
    if value.get('schema_version') != SOURCE_LOCK_SCHEMA_VERSION:
        raise WorkspaceConfigError(
            f'仅支持 source lock schema_version={SOURCE_LOCK_SCHEMA_VERSION}：{path}'
        )
    if set(value) != _SOURCE_LOCK_FIELDS:
        raise WorkspaceConfigError('source lock 字段集合无效')
    return PaddleSourceLock(
        commit=_commit(value, 'commit'),
        workspace=_relative_path(value, 'workspace'),
    )


def load_kernel_target(path: Path) -> KernelTarget:
    value = _load_object(path)
    if value.get('schema_version') != TARGET_SCHEMA_VERSION:
        raise WorkspaceConfigError(
            f'仅支持 target schema_version={TARGET_SCHEMA_VERSION}：{path}'
        )
    if not set(value) >= _TARGET_REQUIRED_FIELDS or set(value) - (
        _TARGET_REQUIRED_FIELDS | {'entry_type'}
    ):
        raise WorkspaceConfigError('analysis target 字段集合无效')
    target_id = _required_text(value, 'target_id')
    if _SAFE_ID.fullmatch(target_id) is None:
        raise WorkspaceConfigError(f'target_id 不安全：{target_id}')
    entry_type = value.get('entry_type')
    if entry_type is not None and (
        not isinstance(entry_type, str) or not entry_type
    ):
        raise WorkspaceConfigError('配置字段必须是非空字符串：entry_type')
    return KernelTarget(
        target_id=target_id,
        kernel_name=_required_text(value, 'kernel_name'),
        backend=_required_text(value, 'backend'),
        layout=_required_text(value, 'layout'),
        dtype=_required_text(value, 'dtype'),
        source=_relative_path(value, 'source'),
        entry=_required_text(value, 'entry'),
        entry_type=entry_type,
    )


def _git(workspace: Path, *arguments: str) -> str:
    result = subprocess.run(
        ['git', '-C', str(workspace), *arguments],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise WorkspaceConfigError(f'无法检查 Paddle 工作区：{detail}')
    return result.stdout.strip()


def _resolve_workspace(project_root: Path, relative: Path) -> Path:
    root = project_root.resolve()
    workspace = (root / relative).resolve()
    if not workspace.is_relative_to(root):
        raise WorkspaceConfigError('Paddle 工作区必须位于项目目录内')
    if not (workspace / '.git').exists():
        raise WorkspaceConfigError(f'Paddle clone 不存在：{workspace}')
    return workspace


def resolve_kernel_target(
    lock: PaddleSourceLock,
    target: KernelTarget,
    *,
    project_root: Path,
) -> ResolvedKernelTarget:
    workspace = _resolve_workspace(project_root, lock.workspace)
    if _git(workspace, 'rev-parse', 'HEAD').lower() != lock.commit:
        raise WorkspaceConfigError('Paddle commit 不一致')
    if _git(workspace, 'status', '--porcelain'):
        raise WorkspaceConfigError('Paddle 工作区存在修改')

    source = workspace / target.source
    if not source.is_file():
        raise WorkspaceConfigError(f'目标源码不存在：{source}')
    variants, diagnostics = scan_registration_file(source)
    matches = [
        variant
        for variant in variants
        if variant.kernel_name == target.kernel_name
        and variant.backend == target.backend
        and variant.layout == target.layout
        and variant.dtype == target.dtype
        and variant.implementation == target.entry
    ]
    # HIP and CUDA branches can repeat an equivalent registration. The source
    # scanner intentionally does not choose a preprocessor branch, so collapse
    # only exact semantic duplicates while keeping real ambiguities rejected.
    unique_matches = {
        (
            variant.kernel_name,
            variant.backend,
            variant.layout,
            variant.dtype,
            variant.implementation,
        ): variant
        for variant in matches
    }
    if len(unique_matches) != 1:
        reasons = '; '.join(item.reason for item in diagnostics)
        suffix = f'；扫描说明：{reasons}' if reasons else ''
        raise WorkspaceConfigError(
            f'目标 Kernel 注册匹配数为 {len(unique_matches)}，期望 1{suffix}'
        )
    return ResolvedKernelTarget(
        target_id=target.target_id,
        workspace=workspace,
        paddle_commit=lock.commit,
        kernel_name=target.kernel_name,
        backend=target.backend,
        layout=target.layout,
        dtype=target.dtype,
        source=source,
        entry=target.entry,
        entry_type=target.entry_type,
    )
