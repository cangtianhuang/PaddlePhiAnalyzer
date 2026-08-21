"""Generic analysis target descriptors with project-root path safety."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .workspace import AnalysisTarget

TARGET_SCHEMA_VERSION = 1
_SAFE_ID = re.compile(r'^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$')
_KINDS = {'file', 'directory', 'kernel'}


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
    rule_set: str = 'generic-file-v1'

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

    @classmethod
    def from_kernel(
        cls, target: AnalysisTarget, *, project_root: Path
    ) -> TargetDescriptor:
        return cls(
            target_id=target.target_id,
            kind='kernel',
            path=(project_root / '.workspace/paddle' / target.source).resolve(),
            language='cuda',
            kernel_name=target.kernel_name,
            entry=target.entry,
            backend=target.backend,
            layout=target.layout,
            dtype=target.dtype,
            paddle_commit=target.paddle_commit,
            rule_set='generic-kernel-v1',
        )


def _object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError as error:
        raise TargetDescriptorError(f'目标配置不存在：{path}') from error
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise TargetDescriptorError(f'目标配置无法读取：{path}') from error
    if not isinstance(payload, dict):
        raise TargetDescriptorError('目标配置根节点必须是对象')
    if payload.get('schema_version') != TARGET_SCHEMA_VERSION:
        raise TargetDescriptorError('仅支持目标 schema_version=1')
    return payload


def _text(
    payload: dict[str, Any], field: str, *, optional: bool = False
) -> str | None:
    value = payload.get(field)
    if optional and value is None:
        return None
    if not isinstance(value, str) or not value:
        raise TargetDescriptorError(f'目标字段无效：{field}')
    return value


def _project_path(project_root: Path, value: str, field: str) -> Path:
    relative = Path(value)
    if relative.is_absolute() or '..' in relative.parts:
        raise TargetDescriptorError(f'{field} 必须是项目内相对路径')
    path = (project_root / relative).resolve()
    if not path.is_relative_to(project_root.resolve()):
        raise TargetDescriptorError(f'{field} 必须位于项目目录内')
    return path


def load_target_descriptor(
    path: Path, *, project_root: Path
) -> TargetDescriptor:
    payload = _object(path)
    target_id = _text(payload, 'target_id')
    assert target_id is not None
    if _SAFE_ID.fullmatch(target_id) is None:
        raise TargetDescriptorError(f'target_id 不安全：{target_id}')
    kind = _text(payload, 'kind')
    assert kind is not None
    if kind not in _KINDS:
        raise TargetDescriptorError(f'不支持的目标类型：{kind}')
    path_value = _text(payload, 'path')
    assert path_value is not None
    target_path = _project_path(project_root.resolve(), path_value, 'path')
    language = _text(payload, 'language') or 'unknown'
    kernel_name = _text(payload, 'kernel_name', optional=True)
    entry = _text(payload, 'entry', optional=True)
    backend = _text(payload, 'backend', optional=True)
    layout = _text(payload, 'layout', optional=True)
    dtype = _text(payload, 'dtype', optional=True)
    commit = _text(payload, 'paddle_commit', optional=True)
    rule_set = _text(payload, 'rule_set', optional=True) or 'generic-file-v1'
    if kind == 'kernel' and not entry:
        raise TargetDescriptorError('kernel 目标必须指定 entry')
    if kind == 'kernel' and not kernel_name:
        raise TargetDescriptorError('kernel 目标必须指定 kernel_name')
    if kind != 'kernel' and any(
        value is not None for value in (kernel_name, backend, layout, dtype)
    ):
        raise TargetDescriptorError(
            '非 kernel 目标不能指定 backend/layout/dtype'
        )
    return TargetDescriptor(
        target_id=target_id,
        kind=kind,
        path=target_path,
        language=language,
        kernel_name=kernel_name,
        entry=entry,
        backend=backend,
        layout=layout,
        dtype=dtype,
        paddle_commit=commit,
        rule_set=rule_set,
    )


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
        rule_set='generic-file-v1',
    )
