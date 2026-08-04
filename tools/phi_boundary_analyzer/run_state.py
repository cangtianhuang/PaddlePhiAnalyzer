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

import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from . import __version__
from .workspace import (
    AnalysisTarget,
    PaddleSourceLock,
    load_analysis_target,
    load_source_lock,
    verify_analysis_target,
)

RUN_SCHEMA_VERSION = 1
TOOL_SCHEMA_VERSION = 1
_SAFE_ID = re.compile(r'^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$')
_COMMIT = re.compile(r'^[0-9a-f]{40}$')
_SHA256 = re.compile(r'^[0-9a-f]{64}$')
_MAX_TARGET_ID_LENGTH = 102


class RunStateError(ValueError):
    pass


class RunState(str, Enum):
    CREATED = 'CREATED'
    TARGET_VERIFIED = 'TARGET_VERIFIED'


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(',', ':'),
        sort_keys=True,
    ).encode()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f'.{path.name}.',
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _project_relative(project_root: Path, path: Path, field: str) -> Path:
    root = project_root.resolve()
    resolved = path.resolve()
    try:
        return resolved.relative_to(root)
    except ValueError as error:
        raise RunStateError(
            f'{field} 必须位于项目目录内：{resolved}'
        ) from error


def _validate_id(value: str, field: str) -> str:
    if _SAFE_ID.fullmatch(value) is None:
        raise RunStateError(f'{field} 包含不安全字符：{value}')
    return value


def _validate_target_id(value: str) -> str:
    _validate_id(value, 'target_id')
    if len(value) > _MAX_TARGET_ID_LENGTH:
        raise RunStateError(
            f'target_id 最多 {_MAX_TARGET_ID_LENGTH} 个字符：{value}'
        )
    return value


def _validate_commit(value: object) -> str:
    if not isinstance(value, str) or _COMMIT.fullmatch(value) is None:
        raise RunStateError('paddle_commit 必须是 40 位小写十六进制字符')
    return value


def _validate_sha256(value: object, field: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise RunStateError(f'{field} 必须是 64 位小写十六进制字符')
    return value


def _required_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise RunStateError(f'{field} 必须是非空字符串')
    return value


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
        if payload.get('schema_version') != RUN_SCHEMA_VERSION:
            raise RunStateError('不支持的运行记录 schema_version')
        source_lock = payload.get('source_lock')
        target = payload.get('target')
        if not isinstance(source_lock, dict) or not isinstance(target, dict):
            raise RunStateError('运行记录缺少配置来源')
        try:
            evidence = payload['evidence_ids']
            if not isinstance(evidence, list):
                raise RunStateError('evidence_ids 必须是数组')
            evidence_ids = tuple(
                _validate_sha256(item, 'evidence_id') for item in evidence
            )
            if len(evidence_ids) != len(set(evidence_ids)):
                raise RunStateError('evidence_ids 不能重复')
            return cls(
                run_id=_validate_id(
                    _required_string(payload['run_id'], 'run_id'),
                    'run_id',
                ),
                state=RunState(_required_string(payload['state'], 'state')),
                source_lock=Path(
                    _required_string(source_lock['path'], 'source_lock.path')
                ),
                source_lock_sha256=_validate_sha256(
                    source_lock['sha256'],
                    'source_lock.sha256',
                ),
                target=Path(_required_string(target['path'], 'target.path')),
                target_sha256=_validate_sha256(
                    target['sha256'],
                    'target.sha256',
                ),
                target_id=_validate_target_id(
                    _required_string(target['target_id'], 'target_id')
                ),
                paddle_commit=_validate_commit(payload['paddle_commit']),
                created_at=_required_string(
                    payload['created_at'], 'created_at'
                ),
                updated_at=_required_string(
                    payload['updated_at'], 'updated_at'
                ),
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
            _canonical_json(self.evidence_payload())
        ).hexdigest()
        return replace(self, evidence_id=evidence_id)

    def to_dict(self) -> dict[str, object]:
        return {
            **self.evidence_payload(),
            'evidence_id': self.evidence_id,
        }


class RunStore:
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.runs_root = self.project_root / '.workspace' / 'runs'

    def _run_directory(self, run_id: str) -> Path:
        return self.runs_root / _validate_id(run_id, 'run_id')

    def _record_path(self, run_id: str) -> Path:
        return self._run_directory(run_id) / 'run.json'

    @contextmanager
    def _runs_lock(self) -> Iterator[None]:
        self.runs_root.mkdir(parents=True, exist_ok=True)
        with (self.runs_root / '.lock').open('a+', encoding='utf-8') as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def _lock(self, run_id: str) -> Iterator[None]:
        run_directory = self._run_directory(run_id)
        if not run_directory.is_dir():
            raise RunStateError(f'运行不存在：{run_id}')
        lock_path = run_directory / '.lock'
        try:
            stream = lock_path.open('a+', encoding='utf-8')
        except FileNotFoundError as error:
            raise RunStateError(f'运行不存在：{run_id}') from error
        with stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _load_unlocked(self, run_id: str) -> RunRecord:
        path = self._record_path(run_id)
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
        except FileNotFoundError as error:
            raise RunStateError(f'运行不存在：{run_id}') from error
        except json.JSONDecodeError as error:
            raise RunStateError(f'运行记录不是有效 JSON：{path}') from error
        if not isinstance(payload, dict):
            raise RunStateError(f'运行记录根节点必须是对象：{path}')
        record = RunRecord.from_dict(payload)
        if record.run_id != run_id:
            raise RunStateError('运行目录与运行记录的 run_id 不一致')
        return record

    def load(self, run_id: str) -> RunRecord:
        with self._lock(run_id):
            return self._load_unlocked(run_id)

    def _write_evidence(self, run_id: str, result: ToolResult) -> ToolResult:
        result = result.with_evidence_id()
        assert result.evidence_id is not None
        path = (
            self._run_directory(run_id)
            / 'evidence'
            / (f'{result.evidence_id}.json')
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        serialized = (
            json.dumps(
                result.to_dict(),
                ensure_ascii=False,
                indent=2,
            )
            + '\n'
        )
        try:
            with path.open('x', encoding='utf-8') as stream:
                stream.write(serialized)
                stream.flush()
                os.fsync(stream.fileno())
        except FileExistsError as error:
            if path.read_text(encoding='utf-8') != serialized:
                raise RunStateError(
                    f'证据编号发生内容冲突：{result.evidence_id}'
                ) from error
        return result

    def _append_event(
        self,
        run_id: str,
        *,
        tool: str,
        from_state: RunState | None,
        to_state: RunState,
        evidence_id: str,
    ) -> None:
        path = self._run_directory(run_id) / 'events.jsonl'
        event = {
            'schema_version': 1,
            'timestamp': _now(),
            'tool': tool,
            'from_state': from_state.value if from_state else None,
            'to_state': to_state.value,
            'evidence_id': evidence_id,
        }
        with path.open('a', encoding='utf-8') as stream:
            stream.write(_canonical_json(event).decode() + '\n')
            stream.flush()
            os.fsync(stream.fileno())

    def create(self, source_lock_path: Path, target_path: Path) -> ToolResult:
        if not source_lock_path.is_absolute():
            source_lock_path = self.project_root / source_lock_path
        if not target_path.is_absolute():
            target_path = self.project_root / target_path
        lock_relative = _project_relative(
            self.project_root,
            source_lock_path,
            'source lock',
        )
        target_relative = _project_relative(
            self.project_root,
            target_path,
            'target',
        )
        lock = load_source_lock(self.project_root / lock_relative)
        target = load_analysis_target(self.project_root / target_relative)
        if target.paddle_commit != lock.commit:
            raise RunStateError('目标与 Paddle 版本不一致')
        _validate_target_id(target.target_id)

        lock_sha256 = _sha256_file(self.project_root / lock_relative)
        target_sha256 = _sha256_file(self.project_root / target_relative)

        with self._runs_lock():
            compatible = self._compatible_run(
                target_id=target.target_id,
                paddle_commit=lock.commit,
                source_lock_sha256=lock_sha256,
                target_sha256=target_sha256,
            )
            if compatible is not None:
                raise RunStateError(
                    '已存在相同配置的运行：'
                    f'{compatible.run_id}；请先执行 run-status'
                )

            return self._create_unlocked(
                lock=lock,
                target=target,
                lock_relative=lock_relative,
                target_relative=target_relative,
                lock_sha256=lock_sha256,
                target_sha256=target_sha256,
            )

    def _create_unlocked(
        self,
        *,
        lock: PaddleSourceLock,
        target: AnalysisTarget,
        lock_relative: Path,
        target_relative: Path,
        lock_sha256: str,
        target_sha256: str,
    ) -> ToolResult:
        run_id = self._new_run_id(target)
        run_directory = self._run_directory(run_id)
        run_directory.mkdir(parents=True, exist_ok=False)
        created_at = _now()
        record = RunRecord(
            run_id=run_id,
            state=RunState.CREATED,
            source_lock=lock_relative,
            source_lock_sha256=lock_sha256,
            target=target_relative,
            target_sha256=target_sha256,
            target_id=target.target_id,
            paddle_commit=lock.commit,
            created_at=created_at,
            updated_at=created_at,
        )
        result = ToolResult(
            tool='run-create',
            run_id=run_id,
            target_id=record.target_id,
            paddle_commit=record.paddle_commit,
            status='ok',
            data={
                'state': record.state.value,
                'run_directory': str(
                    run_directory.relative_to(self.project_root)
                ),
            },
            next_allowed_tools=('run-target-check',),
        )
        try:
            with self._lock(run_id):
                result = self._write_evidence(run_id, result)
                assert result.evidence_id is not None
                record = replace(record, evidence_ids=(result.evidence_id,))
                _atomic_json(self._record_path(run_id), record.to_dict())
                self._append_event(
                    run_id,
                    tool=result.tool,
                    from_state=None,
                    to_state=record.state,
                    evidence_id=result.evidence_id,
                )
        except Exception:
            shutil.rmtree(run_directory, ignore_errors=True)
            raise
        return result

    def _compatible_run(
        self,
        *,
        target_id: str,
        paddle_commit: str,
        source_lock_sha256: str,
        target_sha256: str,
    ) -> RunRecord | None:
        for path in sorted(self.runs_root.iterdir()):
            if not path.is_dir():
                continue
            try:
                record = self.load(path.name)
            except RunStateError as error:
                raise RunStateError(
                    f'发现无法读取的运行目录 {path.name}；请先检查或清理：'
                    f'{error}'
                ) from error
            if (
                record.target_id == target_id
                and record.paddle_commit == paddle_commit
                and record.source_lock_sha256 == source_lock_sha256
                and record.target_sha256 == target_sha256
            ):
                return record
        return None

    def status(self, run_id: str) -> ToolResult:
        record = self.load(run_id)
        return ToolResult(
            tool='run-status',
            run_id=record.run_id,
            target_id=record.target_id,
            paddle_commit=record.paddle_commit,
            status='ok',
            data={
                'state': record.state.value,
                'evidence_ids': list(record.evidence_ids),
            },
            next_allowed_tools=self._next_tools(record.state),
        )

    def list_runs(self) -> ToolResult:
        runs = []
        diagnostics = []
        if self.runs_root.is_dir():
            for path in sorted(self.runs_root.iterdir()):
                if not path.is_dir():
                    continue
                try:
                    record = self.load(path.name)
                except RunStateError as error:
                    diagnostics.append(
                        {
                            'code': type(error).__name__,
                            'message': str(error),
                            'run_id': path.name,
                        }
                    )
                    continue
                runs.append(
                    {
                        'run_id': record.run_id,
                        'target_id': record.target_id,
                        'paddle_commit': record.paddle_commit,
                        'state': record.state.value,
                        'created_at': record.created_at,
                        'updated_at': record.updated_at,
                    }
                )
        runs.sort(
            key=lambda item: (str(item['created_at']), str(item['run_id']))
        )
        return ToolResult(
            tool='run-list',
            run_id=None,
            target_id=None,
            paddle_commit=None,
            status='ok',
            data={'runs': runs},
            diagnostics=tuple(diagnostics),
            next_allowed_tools=('run-status', 'run-create')
            if runs
            else ('run-create',),
        )

    def verify_target(self, run_id: str) -> ToolResult:
        with self._lock(run_id):
            record = self._load_unlocked(run_id)
            if record.state not in {
                RunState.CREATED,
                RunState.TARGET_VERIFIED,
            }:
                raise RunStateError(
                    f'当前状态不能检查目标：{record.state.value}'
                )
            lock_path, target_path = self._verified_config_paths(record)
            lock = load_source_lock(lock_path)
            target = load_analysis_target(target_path)
            verified = verify_analysis_target(
                lock,
                target,
                project_root=self.project_root,
            )
            if verified.target_id != record.target_id:
                raise RunStateError('运行记录与目标配置的 target_id 不一致')
            if verified.commit != record.paddle_commit:
                raise RunStateError('运行记录与目标检查的 commit 不一致')

            data = verified.to_dict()
            paddle = data['paddle']
            assert isinstance(paddle, dict)
            paddle['workspace'] = lock.workspace.as_posix()
            result = ToolResult(
                tool='run-target-check',
                run_id=record.run_id,
                target_id=record.target_id,
                paddle_commit=record.paddle_commit,
                status='ok',
                data=data,
                next_allowed_tools=(),
            )
            result = self._write_evidence(run_id, result)
            assert result.evidence_id is not None
            if result.evidence_id in record.evidence_ids:
                return result

            updated = replace(
                record,
                state=RunState.TARGET_VERIFIED,
                updated_at=_now(),
                evidence_ids=(*record.evidence_ids, result.evidence_id),
            )
            _atomic_json(self._record_path(run_id), updated.to_dict())
            self._append_event(
                run_id,
                tool=result.tool,
                from_state=record.state,
                to_state=updated.state,
                evidence_id=result.evidence_id,
            )
            return result

    def _verified_config_paths(self, record: RunRecord) -> tuple[Path, Path]:
        lock_relative = _project_relative(
            self.project_root,
            self.project_root / record.source_lock,
            '运行记录中的 source lock',
        )
        target_relative = _project_relative(
            self.project_root,
            self.project_root / record.target,
            '运行记录中的 target',
        )
        lock_path = self.project_root / lock_relative
        target_path = self.project_root / target_relative
        checks = (
            (lock_path, record.source_lock_sha256, 'Paddle 版本锁'),
            (target_path, record.target_sha256, '分析目标'),
        )
        for path, expected, label in checks:
            if not path.is_file():
                raise RunStateError(f'{label}不存在：{path}')
            actual = _sha256_file(path)
            if actual != expected:
                raise RunStateError(f'{label}在创建运行后发生变化：{path}')
        return lock_path, target_path

    def _new_run_id(self, target: AnalysisTarget) -> str:
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        suffix = uuid.uuid4().hex[:8]
        return f'{target.target_id}-{timestamp}-{suffix}'

    @staticmethod
    def _next_tools(state: RunState) -> tuple[str, ...]:
        if state == RunState.CREATED:
            return ('run-target-check',)
        return ()


def tool_error_result(
    *,
    tool: str,
    error: Exception,
    run_id: str | None = None,
) -> dict[str, object]:
    return {
        'schema_version': TOOL_SCHEMA_VERSION,
        'tool': tool,
        'tool_version': __version__,
        'run_id': run_id,
        'target_id': None,
        'paddle_commit': None,
        'status': 'error',
        'evidence_id': None,
        'data': {},
        'diagnostics': [
            {
                'code': type(error).__name__,
                'message': str(error),
            }
        ],
        'next_allowed_tools': ['run-list'],
    }
