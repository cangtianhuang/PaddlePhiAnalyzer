"""Persistence for Explorer session identity and graph snapshots."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..frontend.profile import load_header_profile_lock
from ..frontend.workspace import load_analysis_target, load_source_lock
from .artifacts import read_json_object, sha256_file, write_json
from .contracts import (
    CONTRACT_VERSION,
    ContractError,
    Event,
    SessionIdentity,
    SessionPolicy,
    SessionRecord,
    content_id,
    required_string,
    validate_id,
)


class SessionError(ContractError):
    """Raised when a session cannot be created or loaded safely."""


def _now() -> str:
    return datetime.now(UTC).isoformat().replace('+00:00', 'Z')


def _path(project_root: Path, value: Path, field: str) -> Path:
    root = project_root.resolve()
    resolved = value if value.is_absolute() else root / value
    resolved = resolved.resolve()
    if not resolved.is_relative_to(root):
        raise SessionError(f'{field} must be inside project root')
    if not resolved.is_file():
        raise SessionError(f'{field} does not exist: {resolved}')
    return resolved


def _record_from_dict(payload: dict[str, Any]) -> SessionRecord:
    identity = payload.get('identity')
    policy = payload.get('policy')
    if not isinstance(identity, dict) or not isinstance(policy, dict):
        raise SessionError('session identity and policy are required')
    try:
        identity_value = SessionIdentity(
            target_id=required_string(identity['target_id'], 'target_id'),
            target_path=required_string(identity['target_path'], 'target_path'),
            target_sha256=required_string(
                identity['target_sha256'], 'target_sha256'
            ),
            source_lock_path=required_string(
                identity['source_lock_path'], 'source_lock_path'
            ),
            source_lock_sha256=required_string(
                identity['source_lock_sha256'], 'source_lock_sha256'
            ),
            profile_path=required_string(
                identity['profile_path'], 'profile_path'
            ),
            profile_sha256=required_string(
                identity['profile_sha256'], 'profile_sha256'
            ),
            paddle_commit=required_string(
                identity['paddle_commit'], 'paddle_commit'
            ),
            environment_id=required_string(
                identity['environment_id'], 'environment_id'
            ),
        )
        policy_value = SessionPolicy(
            objective_ids=tuple(policy['objective_ids']),
            scope_roots=tuple(policy['scope_roots']),
            allow_scope_expansion=bool(policy['allow_scope_expansion']),
            read_only=bool(policy['read_only']),
            forbidden_effects=tuple(policy['forbidden_effects']),
            max_scope_files=int(policy['max_scope_files']),
            max_artifacts=int(policy['max_artifacts']),
        )
        return SessionRecord(
            session_id=validate_id(payload['session_id'], 'session_id'),
            status=required_string(payload['status'], 'status'),
            identity=identity_value,
            policy=policy_value,
            artifact_heads=tuple(payload.get('artifact_heads', [])),
            claim_ids=tuple(payload.get('claim_ids', [])),
            gap_ids=tuple(payload.get('gap_ids', [])),
            event_ids=tuple(payload.get('event_ids', [])),
            created_at=required_string(payload['created_at'], 'created_at'),
            updated_at=required_string(payload['updated_at'], 'updated_at'),
        )
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, ContractError):
            raise
        raise SessionError('invalid session contract') from error


class SessionStore:
    """Small persistence seam; capability execution is implemented later."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.sessions_root = self.project_root / '.workspace' / 'sessions'

    def _directory(self, session_id: str) -> Path:
        return self.sessions_root / validate_id(session_id, 'session_id')

    def _record_path(self, session_id: str) -> Path:
        return self._directory(session_id) / 'session.json'

    def create(
        self,
        source_lock_path: Path,
        target_path: Path,
        profile_path: Path,
        *,
        objective_ids: tuple[str, ...] = ('boundary-safety-v1',),
    ) -> SessionRecord:
        source_lock_path = _path(
            self.project_root, source_lock_path, 'source lock'
        )
        target_path = _path(self.project_root, target_path, 'target')
        profile_path = _path(self.project_root, profile_path, 'profile lock')
        source_lock = load_source_lock(source_lock_path)
        target = load_analysis_target(target_path)
        profile = load_header_profile_lock(profile_path)
        if target.paddle_commit != source_lock.commit:
            raise SessionError('target and source lock commits differ')
        if profile.paddle_commit != source_lock.commit:
            raise SessionError('profile and source lock commits differ')
        identity = SessionIdentity(
            target_id=target.target_id,
            target_path=target_path.relative_to(self.project_root).as_posix(),
            target_sha256=sha256_file(target_path),
            source_lock_path=source_lock_path.relative_to(
                self.project_root
            ).as_posix(),
            source_lock_sha256=sha256_file(source_lock_path),
            profile_path=profile_path.relative_to(self.project_root).as_posix(),
            profile_sha256=sha256_file(profile_path),
            paddle_commit=source_lock.commit,
            environment_id=profile.profile_id,
        )
        policy = SessionPolicy(
            objective_ids=objective_ids,
            scope_roots=(target.source.as_posix(),),
        )
        stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')
        session_id = f'{target.target_id}-{stamp}-{uuid.uuid4().hex[:8]}'
        record = SessionRecord(
            session_id=session_id,
            status='OPEN',
            identity=identity,
            policy=policy,
            created_at=_now(),
            updated_at=_now(),
        )
        directory = self._directory(session_id)
        directory.mkdir(parents=True, exist_ok=False)
        write_json(self._record_path(session_id), record.to_dict())
        event = Event(
            event_id=content_id(
                'event',
                {
                    'session_id': session_id,
                    'capability_id': 'session.create',
                    'timestamp': record.created_at,
                },
            ),
            session_id=session_id,
            actor_id='system',
            capability_id='session.create',
            status='ok',
            timestamp=record.created_at,
        )
        (directory / 'events.jsonl').write_text(
            json.dumps(event.to_dict(), ensure_ascii=False) + '\n',
            encoding='utf-8',
        )
        updated = SessionRecord(
            **{**record.__dict__, 'event_ids': (event.event_id,)}
        )
        write_json(self._record_path(session_id), updated.to_dict())
        return updated

    def load(self, session_id: str) -> SessionRecord:
        path = self._record_path(session_id)
        payload = read_json_object(path, 'session')
        if payload.get('schema_version') != CONTRACT_VERSION:
            raise SessionError('unsupported session schema version')
        record = _record_from_dict(payload)
        if record.session_id != session_id:
            raise SessionError('session path and id differ')
        return record

    def snapshot(self, session_id: str) -> dict[str, object]:
        record = self.load(session_id)
        return {
            'session': record.to_dict(),
            'artifact_heads': list(record.artifact_heads),
            'claims': list(record.claim_ids),
            'gaps': list(record.gap_ids),
            'events': list(record.event_ids),
        }

    def list_sessions(self) -> tuple[SessionRecord, ...]:
        if not self.sessions_root.is_dir():
            return ()
        result = []
        for path in sorted(self.sessions_root.iterdir()):
            if path.is_dir() and (path / 'session.json').is_file():
                result.append(self.load(path.name))
        return tuple(result)
