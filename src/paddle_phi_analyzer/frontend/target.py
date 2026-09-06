"""Path-safe descriptors for files listed inside an analysis task."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

TARGET_SCHEMA_VERSION = 1
_SAFE_ID = re.compile(r'^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$')
_DEFAULT_RULE_SET = 'inventory-path-v1'


class TargetDescriptorError(ValueError):
    pass


@dataclass(frozen=True)
class TargetDescriptor:
    target_id: str
    kind: str
    path: Path
    language: str
    kernel_name: str | None = None
    entry: str | None = None
    backend: str | None = None
    layout: str | None = None
    dtype: str | None = None
    paddle_commit: str | None = None
    rule_set: str = _DEFAULT_RULE_SET

    def to_dict(self, project_root: Path) -> dict[str, object]:
        try:
            relative = self.path.resolve().relative_to(project_root.resolve())
        except ValueError as error:
            raise TargetDescriptorError('目标路径不在项目目录内') from error
        return {
            'schema_version': TARGET_SCHEMA_VERSION,
            'target_id': self.target_id,
            'kind': self.kind,
            'path': relative.as_posix(),
            'language': self.language,
            'kernel_name': self.kernel_name,
            'entry': self.entry,
            'backend': self.backend,
            'layout': self.layout,
            'dtype': self.dtype,
            'paddle_commit': self.paddle_commit,
            'rule_set': self.rule_set,
        }


def _project_path(project_root: Path, value: str, field: str) -> Path:
    relative = Path(value)
    if relative.is_absolute() or '..' in relative.parts:
        raise TargetDescriptorError(f'{field} 必须是项目内相对路径')
    path = (project_root / relative).resolve()
    if not path.is_relative_to(project_root.resolve()):
        raise TargetDescriptorError(f'{field} 必须位于项目目录内')
    return path


def descriptor_from_path(
    path: Path,
    *,
    project_root: Path,
    target_id: str | None = None,
    language: str = 'auto',
) -> TargetDescriptor:
    root = project_root.resolve()
    input_path = path
    if input_path.is_absolute():
        try:
            input_path = input_path.resolve().relative_to(root)
        except ValueError as error:
            raise TargetDescriptorError('path 必须位于项目目录内') from error
    target_path = _project_path(root, input_path.as_posix(), 'path')
    kind = 'directory' if target_path.is_dir() else 'file'
    if not target_path.exists():
        raise TargetDescriptorError(f'目标路径不存在：{target_path}')
    identifier = target_id or target_path.name or 'project'
    if target_id is None and _SAFE_ID.fullmatch(identifier) is None:
        relative = target_path.relative_to(root).as_posix()
        digest = hashlib.sha256(relative.encode('utf-8')).hexdigest()[:16]
        identifier = f'target-{digest}'
    if _SAFE_ID.fullmatch(identifier) is None:
        raise TargetDescriptorError(f'target_id 不安全：{identifier}')
    return TargetDescriptor(
        target_id=identifier,
        kind=kind,
        path=target_path,
        language=language,
        rule_set=_DEFAULT_RULE_SET,
    )
