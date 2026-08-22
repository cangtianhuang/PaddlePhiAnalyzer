"""Persistence and integrity boundaries for Explorer session graphs."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..frontend.profile import load_header_profile_lock
from ..frontend.workspace import load_analysis_target, load_source_lock
from .artifacts import (
    ArtifactError,
    ArtifactIntegrityError,
    ArtifactStore,
    read_json_object,
    sha256_file,
    write_json,
)
from .contracts import (
    CONTRACT_VERSION,
    ArtifactRef,
    CapabilityResult,
    Claim,
    ContractError,
    Event,
    Gap,
    SessionIdentity,
    SessionPolicy,
    SessionRecord,
    content_id,
    required_string,
    validate_id,
    validate_sha256,
)


class SessionError(ContractError):
    """Raised when a session cannot be created or safely updated."""


_STATUSES = {
    'ok',
    'incomplete',
    'blocked',
    'recoverable',
    'invalidated',
    'integrity_error',
}
_SESSION_STATUSES = {'OPEN', 'FINALIZABLE', 'FINALIZED', 'FROZEN', 'REVIEWED'}


def _now() -> str:
    return datetime.now(UTC).isoformat().replace('+00:00', 'Z')


def _path(project_root: Path, value: Path, field: str) -> Path:
    root = project_root.resolve()
    raw = value if value.is_absolute() else root / value
    if raw.is_symlink():
        raise SessionError(f'{field} must not be a symlink')
    resolved = raw
    resolved = resolved.resolve()
    if not resolved.is_relative_to(root):
        raise SessionError(f'{field} must be inside project root')
    if not resolved.is_file() or resolved.is_symlink():
        raise SessionError(
            f'{field} does not exist as a regular file: {resolved}'
        )
    return resolved


def _strings(payload: object, field: str) -> tuple[str, ...]:
    if not isinstance(payload, list) or not all(
        isinstance(item, str) and item for item in payload
    ):
        raise SessionError(f'{field} must be a string array')
    if len(payload) != len(set(payload)):
        raise SessionError(f'{field} must not contain duplicates')
    return tuple(payload)


def _bool(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise SessionError(f'{field} must be a boolean')
    return value


def _record_from_dict(payload: dict[str, Any]) -> SessionRecord:
    identity = payload.get('identity')
    policy = payload.get('policy')
    if not isinstance(identity, dict) or not isinstance(policy, dict):
        raise SessionError('session identity and policy are required')
    try:
        status = payload.get('status')
        if status not in _SESSION_STATUSES:
            raise SessionError('session status is invalid')
        identity_value = SessionIdentity(
            target_id=required_string(identity['target_id'], 'target_id'),
            target_path=required_string(identity['target_path'], 'target_path'),
            target_sha256=validate_sha256(
                identity['target_sha256'], 'target_sha256'
            ),
            source_lock_path=required_string(
                identity['source_lock_path'], 'source_lock_path'
            ),
            source_lock_sha256=validate_sha256(
                identity['source_lock_sha256'], 'source_lock_sha256'
            ),
            profile_path=required_string(
                identity['profile_path'], 'profile_path'
            ),
            profile_sha256=validate_sha256(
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
            objective_ids=_strings(policy['objective_ids'], 'objective_ids'),
            scope_roots=_strings(policy['scope_roots'], 'scope_roots'),
            allow_scope_expansion=_bool(
                policy['allow_scope_expansion'], 'allow_scope_expansion'
            ),
            read_only=_bool(policy['read_only'], 'read_only'),
            forbidden_effects=_strings(
                policy['forbidden_effects'], 'forbidden_effects'
            ),
            max_scope_files=int(policy['max_scope_files']),
            max_artifacts=int(policy['max_artifacts']),
        )
        return SessionRecord(
            session_id=validate_id(payload['session_id'], 'session_id'),
            status=status,
            identity=identity_value,
            policy=policy_value,
            scope_paths=_strings(payload.get('scope_paths', []), 'scope_paths'),
            artifact_heads=_strings(
                payload.get('artifact_heads', []), 'artifact_heads'
            ),
            claim_ids=_strings(payload.get('claim_ids', []), 'claim_ids'),
            gap_ids=_strings(payload.get('gap_ids', []), 'gap_ids'),
            event_ids=_strings(payload.get('event_ids', []), 'event_ids'),
            created_at=required_string(payload['created_at'], 'created_at'),
            updated_at=required_string(payload['updated_at'], 'updated_at'),
        )
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, (ContractError, SessionError)):
            raise
        raise SessionError('invalid session contract') from error


def _event_identity(event: Event) -> dict[str, object]:
    payload = event.to_dict()
    payload.pop('event_id', None)
    return payload


def _event_id(event: Event) -> str:
    return content_id('event', _event_identity(event))


def _event(
    *,
    session_id: str,
    actor_id: str,
    capability_id: str,
    status: str,
    input_artifacts: tuple[str, ...] = (),
    output_artifacts: tuple[str, ...] = (),
    claims: tuple[str, ...] = (),
    gaps: tuple[str, ...] = (),
    parent_events: tuple[str, ...] = (),
    decision: dict[str, object] | None = None,
) -> Event:
    if status not in _STATUSES:
        raise SessionError(f'unsupported event status: {status}')
    required_string(actor_id, 'actor_id')
    required_string(capability_id, 'capability_id')
    for field, values in (
        ('input_artifacts', input_artifacts),
        ('output_artifacts', output_artifacts),
        ('claims', claims),
        ('gaps', gaps),
        ('parent_events', parent_events),
    ):
        if len(values) != len(set(values)):
            raise SessionError(f'{field} must not contain duplicates')
    candidate = Event(
        event_id='event-pending',
        session_id=session_id,
        actor_id=actor_id,
        capability_id=capability_id,
        status=status,
        input_artifacts=input_artifacts,
        output_artifacts=output_artifacts,
        claims=claims,
        gaps=gaps,
        parent_events=parent_events,
        decision={} if decision is None else dict(decision),
        timestamp=_now(),
    )
    return Event(**{**candidate.__dict__, 'event_id': _event_id(candidate)})


def _append_line(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        stream.write('\n')
        stream.flush()


class SessionStore:
    """Session identity plus append-only evidence graph persistence."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.sessions_root = self.project_root / '.workspace' / 'sessions'
        self.artifacts = ArtifactStore(self.project_root)

    def _directory(self, session_id: str) -> Path:
        return self.sessions_root / validate_id(session_id, 'session_id')

    def _record_path(self, session_id: str) -> Path:
        return self._directory(session_id) / 'session.json'

    def _events_path(self, session_id: str) -> Path:
        return self._directory(session_id) / 'events.jsonl'

    def _claim_path(self, session_id: str, claim_id: str) -> Path:
        return self._directory(session_id) / 'claims' / f'{claim_id}.json'

    def _gap_path(self, session_id: str, gap_id: str) -> Path:
        return self._directory(session_id) / 'gaps' / f'{gap_id}.json'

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
            scope_roots=(target.source.parent.as_posix(),),
        )
        stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')
        session_id = f'{target.target_id}-{stamp}-{uuid.uuid4().hex[:8]}'
        created_at = _now()
        record = SessionRecord(
            session_id=session_id,
            status='OPEN',
            identity=identity,
            policy=policy,
            scope_paths=(target.source.as_posix(),),
            created_at=created_at,
            updated_at=created_at,
        )
        directory = self._directory(session_id)
        directory.mkdir(parents=True, exist_ok=False)
        write_json(self._record_path(session_id), record.to_dict())
        event = _event(
            session_id=session_id,
            actor_id='system',
            capability_id='session.create',
            status='ok',
            decision={'target': identity.target_id},
        )
        _append_line(self._events_path(session_id), event.to_dict())
        updated = SessionRecord(
            **{
                **record.__dict__,
                'event_ids': (event.event_id,),
                'updated_at': event.timestamp,
            }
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

    def _save(self, record: SessionRecord) -> SessionRecord:
        write_json(self._record_path(record.session_id), record.to_dict())
        return record

    def _require_open(self, record: SessionRecord) -> None:
        if record.status in {'FROZEN', 'FINALIZED', 'REVIEWED'}:
            raise SessionError(f'session is not mutable: {record.status}')

    def _write_node(
        self, path: Path, payload: dict[str, object], node_id: str
    ) -> None:
        if path.exists():
            existing = read_json_object(path, 'graph node')
            if existing != payload:
                raise ArtifactIntegrityError(
                    f'graph node identity conflict: {node_id}'
                )
            return
        write_json(path, payload)

    def _append_result_unchecked(
        self,
        session_id: str,
        result: CapabilityResult,
        *,
        input_artifacts: tuple[str, ...] = (),
        actor_id: str = 'explorer',
        decision: dict[str, object] | None = None,
        parent_events: tuple[str, ...] | None = None,
    ) -> SessionRecord:
        """Append one capability result after validating every lineage edge."""
        record = self.load(session_id)
        self._require_open(record)
        if result.status not in _STATUSES:
            raise SessionError(
                f'unsupported capability result status: {result.status}'
            )
        inputs = tuple(input_artifacts)
        if len(inputs) != len(set(inputs)):
            raise SessionError('input_artifacts must not contain duplicates')
        for artifact_id in inputs:
            self.artifacts.load(artifact_id)
        outputs: list[ArtifactRef] = []
        for ref in result.artifacts:
            self.artifacts.verify(ref)
            outputs.append(ref)
            for input_id in ref.inputs:
                self.artifacts.load(input_id)
        output_ids = tuple(ref.artifact_id for ref in outputs)
        if len(output_ids) != len(set(output_ids)):
            raise SessionError('capability result contains duplicate artifacts')
        existing_artifacts = {
            artifact_id
            for event in self._events(session_id)
            for artifact_id in event.output_artifacts
        }
        if (
            len(existing_artifacts | set(output_ids))
            > record.policy.max_artifacts
        ):
            raise SessionError('session artifact budget exceeded')
        claim_ids = tuple(item.claim_id for item in result.claims)
        gap_ids = tuple(item.gap_id for item in result.gaps)
        if len(claim_ids) != len(set(claim_ids)) or len(gap_ids) != len(
            set(gap_ids)
        ):
            raise SessionError(
                'capability result contains duplicate graph nodes'
            )
        for claim_id in claim_ids:
            validate_id(claim_id, 'claim_id')
        for gap_id in gap_ids:
            validate_id(gap_id, 'gap_id')
        for item in result.claims:
            self._write_node(
                self._claim_path(session_id, item.claim_id),
                item.to_dict(),
                item.claim_id,
            )
        for item in result.gaps:
            self._write_node(
                self._gap_path(session_id, item.gap_id),
                item.to_dict(),
                item.gap_id,
            )
        parents = (
            tuple(parent_events)
            if parent_events is not None
            else record.event_ids[-1:]
        )
        if any(parent not in record.event_ids for parent in parents):
            raise SessionError('event parent is not in this session')
        event = _event(
            session_id=session_id,
            actor_id=actor_id,
            capability_id=result.capability_id,
            status=result.status,
            input_artifacts=inputs,
            output_artifacts=output_ids,
            claims=claim_ids,
            gaps=gap_ids,
            parent_events=parents,
            decision=decision,
        )
        _append_line(self._events_path(session_id), event.to_dict())
        heads = [item for item in record.artifact_heads if item not in inputs]
        heads.extend(item for item in output_ids if item not in heads)
        updated = SessionRecord(
            **{
                **record.__dict__,
                'status': 'FROZEN'
                if result.status == 'integrity_error'
                else record.status,
                'artifact_heads': tuple(heads),
                'claim_ids': tuple(
                    dict.fromkeys((*record.claim_ids, *claim_ids))
                ),
                'gap_ids': tuple(dict.fromkeys((*record.gap_ids, *gap_ids))),
                'event_ids': (*record.event_ids, event.event_id),
                'updated_at': event.timestamp,
            }
        )
        return self._save(updated)

    def append_result(
        self,
        session_id: str,
        result: CapabilityResult,
        *,
        input_artifacts: tuple[str, ...] = (),
        actor_id: str = 'explorer',
        decision: dict[str, object] | None = None,
        parent_events: tuple[str, ...] | None = None,
    ) -> SessionRecord:
        """Append a result and freeze the session on an integrity failure."""
        record = self.load(session_id)
        try:
            return self._append_result_unchecked(
                session_id,
                result,
                input_artifacts=input_artifacts,
                actor_id=actor_id,
                decision=decision,
                parent_events=parent_events,
            )
        except ArtifactIntegrityError:
            if record.status != 'FROZEN':
                self._save(
                    SessionRecord(
                        **{
                            **record.__dict__,
                            'status': 'FROZEN',
                            'updated_at': _now(),
                        }
                    )
                )
            raise

    def finalize(
        self, session_id: str, acceptance_artifact: str
    ) -> SessionRecord:
        """Finalize from an explicit acceptance artifact, including UNKNOWN."""
        record = self.load(session_id)
        self._require_open(record)
        audit = self.audit(session_id)
        if audit['status'] != 'ok':
            raise SessionError('session audit must pass before finalization')
        ref = self.artifacts.ref(acceptance_artifact)
        if ref.kind != 'acceptance':
            raise SessionError('finalization requires an acceptance artifact')
        payload = self.artifacts.load(acceptance_artifact)['payload']
        if not isinstance(payload, dict) or payload.get('result') not in {
            'SUPPORTED_STATIC',
            'UNKNOWN',
        }:
            raise SessionError('acceptance artifact result is invalid')
        events = self._events(session_id)
        if not any(
            acceptance_artifact in event.output_artifacts for event in events
        ):
            raise SessionError('acceptance artifact is not in this session')
        status = (
            'ok' if payload['result'] == 'SUPPORTED_STATIC' else 'incomplete'
        )
        event = _event(
            session_id=session_id,
            actor_id='explorer',
            capability_id='session.finalize',
            status=status,
            input_artifacts=(acceptance_artifact,),
            parent_events=record.event_ids[-1:],
            decision={'result': payload['result']},
        )
        _append_line(self._events_path(session_id), event.to_dict())
        updated = SessionRecord(
            **{
                **record.__dict__,
                'status': 'FINALIZED',
                'event_ids': (*record.event_ids, event.event_id),
                'updated_at': event.timestamp,
            }
        )
        return self._save(updated)

    def _scope_root(self, value: str) -> Path:
        root = self.project_root / value
        return root.resolve()

    def _scope_path(self, value: Path) -> tuple[Path, str]:
        raw = value if value.is_absolute() else self.project_root / value
        if raw.is_symlink():
            raise SessionError('scope path must not be a symlink')
        candidate = raw.resolve()
        if not candidate.is_relative_to(self.project_root):
            raise SessionError('scope path must be inside project root')
        if not candidate.is_file():
            raise SessionError('scope path must be a regular file')
        return candidate, candidate.relative_to(self.project_root).as_posix()

    def expand_scope(
        self,
        session_id: str,
        path: Path,
        *,
        reason: str,
        source_artifact: str | None = None,
        source_event: str | None = None,
        budget: int = 1,
        actor_id: str = 'explorer',
    ) -> SessionRecord:
        """Add one verified source file and record why it became necessary."""
        record = self.load(session_id)
        self._require_open(record)
        if not record.policy.allow_scope_expansion:
            raise SessionError('scope expansion is disabled by policy')
        if not isinstance(reason, str) or not reason.strip():
            raise SessionError('scope expansion reason is required')
        if not isinstance(budget, int) or budget <= 0:
            raise SessionError('scope expansion budget must be positive')
        if source_artifact is None and source_event is None:
            raise SessionError(
                'scope expansion needs an artifact or event source'
            )
        if source_artifact is not None:
            self.artifacts.load(source_artifact)
        if source_event is not None and source_event not in record.event_ids:
            raise SessionError(
                'scope expansion source event is not in this session'
            )
        candidate, relative = self._scope_path(path)
        if not any(
            candidate == root or candidate.is_relative_to(root)
            for root in (
                self._scope_root(item) for item in record.policy.scope_roots
            )
        ):
            raise SessionError('scope path is outside policy scope roots')
        if relative in record.scope_paths:
            return record
        if len(record.scope_paths) + 1 > record.policy.max_scope_files:
            raise SessionError('scope file budget exceeded')
        if budget < 1:
            raise SessionError('scope expansion budget is too small')
        input_artifacts = () if source_artifact is None else (source_artifact,)
        event = _event(
            session_id=session_id,
            actor_id=actor_id,
            capability_id='scope.expand',
            status='ok',
            input_artifacts=input_artifacts,
            parent_events=record.event_ids[-1:],
            decision={
                'path': relative,
                'reason': reason.strip(),
                'source_event': source_event,
                'budget': budget,
            },
        )
        _append_line(self._events_path(session_id), event.to_dict())
        updated = SessionRecord(
            **{
                **record.__dict__,
                'scope_paths': (*record.scope_paths, relative),
                'event_ids': (*record.event_ids, event.event_id),
                'updated_at': event.timestamp,
            }
        )
        return self._save(updated)

    def _events(self, session_id: str) -> tuple[Event, ...]:
        path = self._events_path(session_id)
        if not path.is_file():
            raise SessionError('session event log is missing')
        events: list[Event] = []
        for line_number, line in enumerate(
            path.read_text(encoding='utf-8').splitlines(), 1
        ):
            try:
                event = Event.from_dict(json.loads(line))
            except (json.JSONDecodeError, ContractError) as error:
                raise SessionError(
                    f'invalid event at line {line_number}'
                ) from error
            events.append(event)
        return tuple(events)

    def audit(self, session_id: str) -> dict[str, object]:
        """Verify all graph references and freeze the session on integrity errors."""
        record = self.load(session_id)
        errors: list[dict[str, str]] = []
        for field, relative, expected in (
            (
                'target',
                record.identity.target_path,
                record.identity.target_sha256,
            ),
            (
                'source lock',
                record.identity.source_lock_path,
                record.identity.source_lock_sha256,
            ),
            (
                'profile lock',
                record.identity.profile_path,
                record.identity.profile_sha256,
            ),
        ):
            try:
                current = _path(self.project_root, Path(relative), field)
                actual = sha256_file(current)
                if actual != expected:
                    errors.append(
                        {
                            'code': 'session-identity-changed',
                            'message': f'{field} hash differs',
                        }
                    )
            except SessionError as error:
                errors.append(
                    {
                        'code': 'session-identity-unavailable',
                        'message': str(error),
                    }
                )
        try:
            events = self._events(session_id)
        except SessionError as error:
            events = ()
            errors.append({'code': 'event-log-invalid', 'message': str(error)})
        event_ids: list[str] = []
        known_artifacts: set[str] = set()
        known_claims: set[str] = set()
        known_gaps: set[str] = set()
        for event in events:
            if event.session_id != session_id:
                errors.append(
                    {
                        'code': 'event-session-mismatch',
                        'message': event.event_id,
                    }
                )
            if event.event_id != _event_id(event):
                errors.append(
                    {'code': 'event-lineage-invalid', 'message': event.event_id}
                )
            if event.event_id in event_ids:
                errors.append(
                    {'code': 'event-duplicate', 'message': event.event_id}
                )
            if any(parent not in event_ids for parent in event.parent_events):
                errors.append(
                    {'code': 'event-parent-missing', 'message': event.event_id}
                )
            event_ids.append(event.event_id)
            for artifact_id in (
                *event.input_artifacts,
                *event.output_artifacts,
            ):
                try:
                    self.artifacts.load(artifact_id)
                    known_artifacts.add(artifact_id)
                except ArtifactError as error:
                    errors.append(
                        {'code': 'artifact-invalid', 'message': str(error)}
                    )
            known_claims.update(event.claims)
            known_gaps.update(event.gaps)
        all_claim_ids = set(record.claim_ids) | known_claims
        all_gap_ids = set(record.gap_ids) | known_gaps
        for claim_id in sorted(all_claim_ids):
            try:
                validate_id(claim_id, 'claim_id')
            except ContractError as error:
                errors.append(
                    {'code': 'claim-id-invalid', 'message': str(error)}
                )
                continue
            try:
                claim = Claim.from_dict(
                    read_json_object(
                        self._claim_path(session_id, claim_id), 'claim'
                    )
                )
                if claim.claim_id != claim_id:
                    errors.append(
                        {
                            'code': 'claim-id-mismatch',
                            'message': claim_id,
                        }
                    )
                if any(
                    evidence.startswith('artifact-')
                    and evidence not in known_artifacts
                    for evidence in claim.evidence
                ):
                    errors.append(
                        {'code': 'claim-evidence-missing', 'message': claim_id}
                    )
            except (OSError, ContractError, ValueError) as error:
                errors.append(
                    {'code': 'claim-invalid', 'message': f'{claim_id}: {error}'}
                )
        for gap_id in sorted(all_gap_ids):
            try:
                validate_id(gap_id, 'gap_id')
            except ContractError as error:
                errors.append({'code': 'gap-id-invalid', 'message': str(error)})
                continue
            try:
                gap = Gap.from_dict(
                    read_json_object(self._gap_path(session_id, gap_id), 'gap')
                )
                if gap.gap_id != gap_id:
                    errors.append(
                        {'code': 'gap-id-mismatch', 'message': gap_id}
                    )
            except (OSError, ContractError, ValueError) as error:
                errors.append(
                    {'code': 'gap-invalid', 'message': f'{gap_id}: {error}'}
                )
        if tuple(event_ids) != record.event_ids:
            errors.append(
                {
                    'code': 'event-index-mismatch',
                    'message': 'session event_ids differ from log',
                }
            )
        if not set(record.claim_ids).issubset(known_claims):
            errors.append(
                {
                    'code': 'claim-index-mismatch',
                    'message': 'session claim_ids differ from log',
                }
            )
        if not set(record.gap_ids).issubset(known_gaps):
            errors.append(
                {
                    'code': 'gap-index-mismatch',
                    'message': 'session gap_ids differ from log',
                }
            )
        if not set(record.artifact_heads).issubset(known_artifacts):
            errors.append(
                {
                    'code': 'artifact-head-missing',
                    'message': 'session artifact head is absent',
                }
            )
        if errors and record.status != 'FROZEN':
            record = self._save(
                SessionRecord(
                    **{
                        **record.__dict__,
                        'status': 'FROZEN',
                        'updated_at': _now(),
                    }
                )
            )
        return {
            'session_id': session_id,
            'status': 'integrity_error' if errors else 'ok',
            'errors': errors,
            'event_count': len(events),
        }

    def snapshot(self, session_id: str) -> dict[str, object]:
        audit = self.audit(session_id)
        record = self.load(session_id)
        return {
            'session': record.to_dict(),
            'artifact_heads': list(record.artifact_heads),
            'scope_paths': list(record.scope_paths),
            'claims': list(record.claim_ids),
            'gaps': list(record.gap_ids),
            'events': list(record.event_ids),
            'audit': audit,
        }

    def list_sessions(self) -> tuple[SessionRecord, ...]:
        if not self.sessions_root.is_dir():
            return ()
        result = []
        for path in sorted(self.sessions_root.iterdir()):
            if path.is_dir() and (path / 'session.json').is_file():
                result.append(self.load(path.name))
        return tuple(result)
