"""Run records, tool envelopes, and their in-memory validation rules."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .. import __version__
from .artifacts import canonical_json
from .state import RunState

RUN_SCHEMA_VERSION = 1
TOOL_SCHEMA_VERSION = 1
MAX_TARGET_ID_LENGTH = 102
RUN_RECORD_KEYS = {
    'schema_version',
    'run_id',
    'state',
    'source_lock',
    'target',
    'paddle_commit',
    'created_at',
    'updated_at',
    'evidence_ids',
}
EVIDENCE_KEYS = {
    'schema_version',
    'tool',
    'tool_version',
    'run_id',
    'target_id',
    'paddle_commit',
    'status',
    'data',
    'diagnostics',
    'next_allowed_tools',
    'evidence_id',
}
EVENT_KEYS = {
    'schema_version',
    'timestamp',
    'tool',
    'from_state',
    'to_state',
    'evidence_id',
}

_SAFE_ID = re.compile(r'^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$')
_COMMIT = re.compile(r'^[0-9a-f]{40}$')
_SHA256 = re.compile(r'^[0-9a-f]{64}$')


class RunStateError(ValueError):
    pass


def project_relative(project_root: Path, path: Path, field: str) -> Path:
    root = project_root.resolve()
    resolved = path.resolve()
    try:
        return resolved.relative_to(root)
    except ValueError as error:
        raise RunStateError(
            f'{field} 必须位于项目目录内：{resolved}'
        ) from error


def validate_id(value: str, field: str) -> str:
    if _SAFE_ID.fullmatch(value) is None:
        raise RunStateError(f'{field} 包含不安全字符：{value}')
    return value


def validate_target_id(value: str) -> str:
    validate_id(value, 'target_id')
    if len(value) > MAX_TARGET_ID_LENGTH:
        raise RunStateError(
            f'target_id 最多 {MAX_TARGET_ID_LENGTH} 个字符：{value}'
        )
    return value


def validate_commit(value: object) -> str:
    if not isinstance(value, str) or _COMMIT.fullmatch(value) is None:
        raise RunStateError('paddle_commit 必须是 40 位小写十六进制字符')
    return value


def validate_sha256(value: object, field: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise RunStateError(f'{field} 必须是 64 位小写十六进制字符')
    return value


def required_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise RunStateError(f'{field} 必须是非空字符串')
    return value


def require_exact_keys(
    payload: dict[str, Any],
    expected: set[str],
    label: str,
) -> None:
    if set(payload) != expected:
        raise RunStateError(f'{label}字段集合无效')


def read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError as error:
        raise RunStateError(f'{label}不存在：{path}') from error
    except json.JSONDecodeError as error:
        raise RunStateError(f'{label}不是有效 JSON：{path}') from error
    except (OSError, UnicodeError) as error:
        raise RunStateError(f'无法读取{label}：{path}') from error
    if not isinstance(payload, dict):
        raise RunStateError(f'{label}根节点必须是对象：{path}')
    return payload


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    state: RunState
    source_lock: Path
    source_lock_sha256: str
    target: Path
    target_sha256: str
    target_id: str
    paddle_commit: str
    created_at: str
    updated_at: str
    evidence_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            'schema_version': RUN_SCHEMA_VERSION,
            'run_id': self.run_id,
            'state': self.state.value,
            'source_lock': {
                'path': self.source_lock.as_posix(),
                'sha256': self.source_lock_sha256,
            },
            'target': {
                'path': self.target.as_posix(),
                'sha256': self.target_sha256,
                'target_id': self.target_id,
            },
            'paddle_commit': self.paddle_commit,
            'created_at': self.created_at,
            'updated_at': self.updated_at,
            'evidence_ids': list(self.evidence_ids),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RunRecord:
        require_exact_keys(payload, RUN_RECORD_KEYS, '运行记录')
        if payload.get('schema_version') != RUN_SCHEMA_VERSION:
            raise RunStateError('不支持的运行记录 schema_version')
        source_lock = payload.get('source_lock')
        target = payload.get('target')
        if not isinstance(source_lock, dict) or not isinstance(target, dict):
            raise RunStateError('运行记录缺少配置来源')
        require_exact_keys(source_lock, {'path', 'sha256'}, 'source_lock')
        require_exact_keys(
            target,
            {'path', 'sha256', 'target_id'},
            'target',
        )
        try:
            evidence = payload['evidence_ids']
            if not isinstance(evidence, list):
                raise RunStateError('evidence_ids 必须是数组')
            evidence_ids = tuple(
                validate_sha256(item, 'evidence_id') for item in evidence
            )
            if len(evidence_ids) != len(set(evidence_ids)):
                raise RunStateError('evidence_ids 不能重复')
            return cls(
                run_id=validate_id(
                    required_string(payload['run_id'], 'run_id'),
                    'run_id',
                ),
                state=RunState(required_string(payload['state'], 'state')),
                source_lock=Path(
                    required_string(source_lock['path'], 'source_lock.path')
                ),
                source_lock_sha256=validate_sha256(
                    source_lock['sha256'],
                    'source_lock.sha256',
                ),
                target=Path(required_string(target['path'], 'target.path')),
                target_sha256=validate_sha256(
                    target['sha256'],
                    'target.sha256',
                ),
                target_id=validate_target_id(
                    required_string(target['target_id'], 'target_id')
                ),
                paddle_commit=validate_commit(payload['paddle_commit']),
                created_at=required_string(payload['created_at'], 'created_at'),
                updated_at=required_string(payload['updated_at'], 'updated_at'),
                evidence_ids=evidence_ids,
            )
        except KeyError as error:
            raise RunStateError('运行记录字段无效') from error
        except ValueError as error:
            if isinstance(error, RunStateError):
                raise
            raise RunStateError('运行记录字段无效') from error


@dataclass(frozen=True)
class ToolResult:
    tool: str
    run_id: str | None
    target_id: str | None
    paddle_commit: str | None
    status: str
    data: dict[str, object]
    diagnostics: tuple[dict[str, object], ...] = ()
    next_allowed_tools: tuple[str, ...] = ()
    evidence_id: str | None = None

    def evidence_payload(self) -> dict[str, object]:
        return {
            'schema_version': TOOL_SCHEMA_VERSION,
            'tool': self.tool,
            'tool_version': __version__,
            'run_id': self.run_id,
            'target_id': self.target_id,
            'paddle_commit': self.paddle_commit,
            'status': self.status,
            'data': self.data,
            'diagnostics': list(self.diagnostics),
            'next_allowed_tools': list(self.next_allowed_tools),
        }

    def with_evidence_id(self) -> ToolResult:
        evidence_id = hashlib.sha256(
            canonical_json(self.evidence_payload())
        ).hexdigest()
        return replace(self, evidence_id=evidence_id)

    def to_dict(self) -> dict[str, object]:
        return {
            **self.evidence_payload(),
            'evidence_id': self.evidence_id,
        }
