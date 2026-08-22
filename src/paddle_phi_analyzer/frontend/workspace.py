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
    repository: str
    branch: str
    commit: str
    workspace: Path
    shallow: bool


@dataclass(frozen=True)
class AnalysisTarget:
    target_id: str
    paddle_commit: str
    kernel_name: str
    backend: str
    layout: str
    dtype: str
    source: Path
    entry: str
    entry_type: str | None = None


@dataclass(frozen=True)
class VerifiedAnalysisTarget:
    target_id: str
    workspace: Path
    commit: str
    kernel_name: str
    backend: str
    layout: str
    dtype: str
    source: Path
    entry: str
    entry_type: str | None
    inventory_id: str

    def to_dict(self) -> dict[str, object]:
        return {
            'schema_version': 1,
            'status': 'ready',
            'target_id': self.target_id,
            'paddle': {
                'workspace': str(self.workspace),
                'commit': self.commit,
            },
            'kernel': {
                'name': self.kernel_name,
                'backend': self.backend,
                'layout': self.layout,
                'dtype': self.dtype,
                'source': str(self.source),
                'entry': self.entry,
                'entry_type': self.entry_type,
                'inventory_id': self.inventory_id,
            },
        }


def _load_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError as error:
        raise WorkspaceConfigError(f'配置文件不存在：{path}') from error
    except json.JSONDecodeError as error:
        raise WorkspaceConfigError(f'配置文件不是有效 JSON：{path}') from error
    if not isinstance(value, dict):
        raise WorkspaceConfigError(f'配置根节点必须是对象：{path}')
    if value.get('schema_version') != 1:
        raise WorkspaceConfigError(f'仅支持 schema_version=1：{path}')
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
        raise WorkspaceConfigError(f'配置字段必须是项目内相对路径：{field}')
    return result


def load_source_lock(path: Path) -> PaddleSourceLock:
    value = _load_object(path)
    shallow = value.get('shallow')
    if not isinstance(shallow, bool):
        raise WorkspaceConfigError('配置字段必须是布尔值：shallow')
    return PaddleSourceLock(
        repository=_required_text(value, 'repository'),
        branch=_required_text(value, 'branch'),
        commit=_commit(value, 'commit'),
        workspace=_relative_path(value, 'workspace'),
        shallow=shallow,
    )


def load_analysis_target(path: Path) -> AnalysisTarget:
    value = _load_object(path)
    entry_type = value.get('entry_type')
    if entry_type is not None and (
        not isinstance(entry_type, str) or not entry_type
    ):
        raise WorkspaceConfigError('配置字段必须是非空字符串：entry_type')
    return AnalysisTarget(
        target_id=_required_text(value, 'target_id'),
        paddle_commit=_commit(value, 'paddle_commit'),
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


def verify_analysis_target(
    lock: PaddleSourceLock,
    target: AnalysisTarget,
    *,
    project_root: Path,
) -> VerifiedAnalysisTarget:
    if target.paddle_commit != lock.commit:
        raise WorkspaceConfigError('目标与 Paddle 版本不一致')

    workspace = _resolve_workspace(project_root, lock.workspace)
    checks = (
        (
            'Paddle 仓库地址不一致',
            _git(workspace, 'remote', 'get-url', 'origin'),
            lock.repository,
        ),
        (
            'Paddle 分支不一致',
            _git(workspace, 'branch', '--show-current'),
            lock.branch,
        ),
        (
            'Paddle commit 不一致',
            _git(workspace, 'rev-parse', 'HEAD'),
            lock.commit,
        ),
        (
            'Paddle clone 类型不一致',
            _git(workspace, 'rev-parse', '--is-shallow-repository'),
            str(lock.shallow).lower(),
        ),
    )
    for message, actual, expected in checks:
        if actual != expected:
            raise WorkspaceConfigError(
                f'{message}：期望 {expected}，实际 {actual}'
            )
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
    if len(matches) != 1:
        reasons = '; '.join(item.reason for item in diagnostics)
        suffix = f'；扫描说明：{reasons}' if reasons else ''
        raise WorkspaceConfigError(
            f'目标 Kernel 注册匹配数为 {len(matches)}，期望 1{suffix}'
        )
    match = matches[0]
    inventory_id = (
        f'{target.kernel_name}/{target.backend}/{target.layout}/{target.dtype}/'
        f'{target.source.as_posix()}:{match.line}'
    )
    return VerifiedAnalysisTarget(
        target_id=target.target_id,
        workspace=workspace,
        commit=lock.commit,
        kernel_name=target.kernel_name,
        backend=target.backend,
        layout=target.layout,
        dtype=target.dtype,
        source=target.source,
        entry=target.entry,
        entry_type=target.entry_type,
        inventory_id=inventory_id,
    )
