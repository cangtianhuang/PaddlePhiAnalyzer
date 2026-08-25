"""Persistence and integrity boundaries for Explorer session graphs."""

from __future__ import annotations

import fcntl
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..canonical_io import read_json_object, sha256_file, write_json
from ..frontend.profile import load_header_profile_lock
from ..frontend.workspace import (
    WorkspaceConfigError,
    load_kernel_target,
    load_source_lock,
    resolve_kernel_target,
)
from .artifact_contracts import ArtifactRef
from .artifacts import (
    ArtifactError,
    ArtifactIntegrityError,
    ArtifactStore,
)
from .capability_contracts import CapabilityResult, ScopeExpansion
from .contract_primitives import (
    ContractError,
    content_id,
    required_string,
    validate_id,
    validate_sha256,
)
from .evidence import EvidenceSnapshot
from .evidence_contracts import Claim, Event, Gap
from .objectives import (
    ObjectiveBinding,
    ObjectiveError,
    load_objective_contract,
    objective_binding,
)
from .session_contracts import (
    SESSION_CONTRACT_VERSION,
    SessionIdentity,
    SessionPolicy,
    SessionRecord,
)


class SessionError(ContractError):
    """Raised when a session cannot be created or safely updated."""


class SessionConflictError(SessionError):
    """Raised when an execution was prepared from a stale session tip."""


class LegacySessionError(SessionError):
    """Raised when a pre-objective session is used as a mutable session."""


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
    if payload.get('schema_version') != SESSION_CONTRACT_VERSION:
        raise SessionError('unsupported session record schema version')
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
        bindings_payload = policy.get('objective_bindings')
        if not isinstance(bindings_payload, list):
            raise LegacySessionError(
                'legacy session has no objective bindings and is read-only'
            )
        bindings: list[ObjectiveBinding] = []
        for item in bindings_payload:
            if not isinstance(item, dict):
                raise SessionError('objective_bindings must contain objects')
            if set(item) != {
                'objective_id',
                'version',
                'path',
                'sha256',
                'artifact_id',
                'artifact_sha256',
            }:
                raise SessionError('objective binding fields are invalid')
            try:
                bindings.append(
                    ObjectiveBinding(
                        objective_id=required_string(
                            item['objective_id'], 'objective_id'
                        ),
                        version=required_string(
                            item['version'], 'objective version'
                        ),
                        path=required_string(item['path'], 'objective path'),
                        sha256=validate_sha256(
                            item['sha256'], 'objective sha256'
                        ),
                        artifact_id=validate_id(
                            item['artifact_id'], 'objective artifact_id'
                        ),
                        artifact_sha256=validate_sha256(
                            item['artifact_sha256'], 'objective artifact_sha256'
                        ),
                    )
                )
            except (KeyError, TypeError, ValueError) as error:
                if isinstance(error, (ContractError, SessionError)):
                    raise
                raise SessionError('invalid objective binding') from error
        policy_value = SessionPolicy(
            objective_bindings=tuple(bindings),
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
            revision=_revision(payload.get('revision', 0)),
            tip_event_id=(
                validate_id(payload['tip_event_id'], 'tip_event_id')
                if payload.get('tip_event_id') is not None
                else None
            ),
            created_at=required_string(payload['created_at'], 'created_at'),
            updated_at=required_string(payload['updated_at'], 'updated_at'),
        )
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, (ContractError, SessionError)):
            raise
        raise SessionError('invalid session contract') from error


def _revision(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SessionError('session revision must be a non-negative integer')
    return value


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


class SessionStore:
    """Session identity plus atomically committed evidence graph persistence."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.sessions_root = self.project_root / '.workspace' / 'sessions'
        self.artifacts = ArtifactStore(self.project_root)

    def _directory(self, session_id: str) -> Path:
        return self.sessions_root / validate_id(session_id, 'session_id')

    def _record_path(self, session_id: str) -> Path:
        return self._directory(session_id) / 'graph.json'

    def _lock_path(self, session_id: str) -> Path:
        return self._directory(session_id) / '.lock'

    @contextmanager
    def _environment_shared_lock(self):
        path = self.project_root / '.workspace' / '.environment.lock'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a+', encoding='utf-8') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_SH)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def _locked(self, session_id: str):
        directory = self._directory(session_id)
        if not directory.is_dir():
            raise SessionError(f'session does not exist: {session_id}')
        with self._lock_path(session_id).open('a+', encoding='utf-8') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _graph_payload(
        self,
        record: SessionRecord,
        events: tuple[Event, ...],
        claims: dict[str, Claim],
        gaps: dict[str, Gap],
    ) -> dict[str, object]:
        return {
            'schema_version': SESSION_CONTRACT_VERSION,
            'session': record.to_dict(),
            'events': [item.to_dict() for item in events],
            'claims': [claims[key].to_dict() for key in sorted(claims)],
            'gaps': [gaps[key].to_dict() for key in sorted(gaps)],
        }

    def _read_graph(
        self, session_id: str
    ) -> tuple[
        SessionRecord, tuple[Event, ...], dict[str, Claim], dict[str, Gap]
    ]:
        payload = read_json_object(
            self._record_path(session_id), 'session graph'
        )
        graph_version = payload.get('schema_version')
        if graph_version == 1:
            raise LegacySessionError(
                'legacy session graph is read-only; create a new session'
            )
        if graph_version != SESSION_CONTRACT_VERSION:
            raise SessionError('unsupported session graph schema version')
        session_payload = payload.get('session')
        event_payload = payload.get('events')
        claim_payload = payload.get('claims')
        gap_payload = payload.get('gaps')
        if (
            not isinstance(session_payload, dict)
            or not isinstance(event_payload, list)
            or not isinstance(claim_payload, list)
            or not isinstance(gap_payload, list)
        ):
            raise SessionError('session graph fields are invalid')
        record = _record_from_dict(session_payload)
        if record.session_id != session_id:
            raise SessionError('session path and id differ')
        events = tuple(Event.from_dict(item) for item in event_payload)
        claims = {}
        for item in claim_payload:
            claim = Claim.from_dict(item)
            if claim.claim_id in claims:
                raise SessionError('session graph contains duplicate claim')
            claims[claim.claim_id] = claim
        gaps = {}
        for item in gap_payload:
            gap = Gap.from_dict(item)
            if gap.gap_id in gaps:
                raise SessionError('session graph contains duplicate gap')
            gaps[gap.gap_id] = gap
        return record, events, claims, gaps

    def _write_graph(
        self,
        session_id: str,
        record: SessionRecord,
        events: tuple[Event, ...],
        claims: dict[str, Claim],
        gaps: dict[str, Gap],
    ) -> SessionRecord:
        write_json(
            self._record_path(session_id),
            self._graph_payload(record, events, claims, gaps),
        )
        return record

    def create(
        self,
        source_lock_path: Path,
        target_path: Path,
        profile_path: Path,
        *,
        objective_lock_paths: tuple[Path, ...],
    ) -> SessionRecord:
        with self._environment_shared_lock():
            return self._create(
                source_lock_path,
                target_path,
                profile_path,
                objective_lock_paths=objective_lock_paths,
            )

    def _create(
        self,
        source_lock_path: Path,
        target_path: Path,
        profile_path: Path,
        *,
        objective_lock_paths: tuple[Path, ...],
    ) -> SessionRecord:
        source_lock_path = _path(
            self.project_root, source_lock_path, 'source lock'
        )
        target_path = _path(self.project_root, target_path, 'target')
        profile_path = _path(self.project_root, profile_path, 'profile lock')
        source_lock = load_source_lock(source_lock_path)
        target = load_kernel_target(target_path)
        profile = load_header_profile_lock(profile_path)
        if not objective_lock_paths:
            raise SessionError('at least one objective lock is required')
        objective_contracts: list[tuple[Path, Any]] = []
        for objective_path in objective_lock_paths:
            objective_path = _path(
                self.project_root, objective_path, 'objective lock'
            )
            try:
                contract = load_objective_contract(objective_path)
            except ObjectiveError as error:
                raise SessionError(str(error)) from error
            if not contract.matches_target(target):
                raise SessionError(
                    f'objective does not apply to target: {contract.objective_id}'
                )
            objective_contracts.append((objective_path, contract))
        objective_ids = tuple(
            contract.objective_id for _, contract in objective_contracts
        )
        if len(objective_ids) != len(set(objective_ids)):
            raise SessionError('objective lock IDs must be unique')
        if profile.paddle_commit != source_lock.commit:
            raise SessionError('profile and source lock commits differ')
        try:
            resolved_target = resolve_kernel_target(
                source_lock, target, project_root=self.project_root
            )
        except WorkspaceConfigError as error:
            raise SessionError(str(error)) from error
        objective_bindings: list[ObjectiveBinding] = []
        for objective_path, contract in objective_contracts:
            artifact = self.artifacts.put_json(
                'objective',
                'objective-v1',
                contract.to_dict(),
                tool_id='session.objective',
                tool_version='1',
                environment_fingerprint=profile.fingerprint,
                parameters={
                    'source_path': objective_path.relative_to(
                        self.project_root
                    ).as_posix()
                },
            )
            objective_bindings.append(
                objective_binding(
                    objective_path,
                    contract,
                    artifact,
                    project_root=self.project_root,
                )
            )
        source_relative = (
            resolved_target.source.resolve()
            .relative_to(self.project_root.resolve())
            .as_posix()
        )
        source_path = Path(source_relative)
        scope_root = source_path.parent.as_posix()
        # PHI kernels routinely delegate to shared core/common/backend code.
        # Keep the policy bounded to the PHI tree while allowing explicit
        # scope expansion to those definitions instead of trapping a session
        # inside the target kernel's directory.
        parts = source_path.parts
        for index in range(len(parts) - 1):
            if parts[index : index + 2] == ('paddle', 'phi'):
                scope_root = Path(*parts[: index + 2]).as_posix()
                break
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
            environment_id=profile.fingerprint,
        )
        policy = SessionPolicy(
            objective_bindings=tuple(objective_bindings),
            scope_roots=(scope_root,),
        )
        stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')
        session_id = f'{target.target_id}-{stamp}-{uuid.uuid4().hex[:8]}'
        created_at = _now()
        record = SessionRecord(
            session_id=session_id,
            status='OPEN',
            identity=identity,
            policy=policy,
            scope_paths=(source_relative,),
            created_at=created_at,
            updated_at=created_at,
        )
        directory = self._directory(session_id)
        directory.mkdir(parents=True, exist_ok=False)
        event = _event(
            session_id=session_id,
            actor_id='system',
            capability_id='session.create',
            status='ok',
            decision={'target': identity.target_id},
        )
        updated = SessionRecord(
            **{
                **record.__dict__,
                'event_ids': (event.event_id,),
                'revision': 1,
                'tip_event_id': event.event_id,
                'updated_at': event.timestamp,
            }
        )
        self._write_graph(session_id, updated, (event,), {}, {})
        return updated

    def load(self, session_id: str) -> SessionRecord:
        return self._read_graph(session_id)[0]

    def read_evidence(self, session_id: str) -> EvidenceSnapshot:
        """Read a validated committed-evidence projection without freezing state."""
        with self._locked(session_id):
            record, events, claims, gaps = self._read_graph(session_id)
            audit = self._audit_unlocked(
                session_id, record, events, claims, gaps, freeze=False
            )
            if audit['status'] != 'ok':
                raise SessionError('session evidence integrity check failed')
            artifact_ids: list[str] = []
            artifact_events: dict[str, list[str]] = {}
            for event in events:
                for artifact_id in event.output_artifacts:
                    if artifact_id not in artifact_events:
                        artifact_ids.append(artifact_id)
                        artifact_events[artifact_id] = []
                    artifact_events[artifact_id].append(event.event_id)
            refs = tuple(self.artifacts.ref(item) for item in artifact_ids)
            committed_claims = {
                claim_id for event in events for claim_id in event.claims
            }
            committed_gaps = {
                gap_id for event in events for gap_id in event.gaps
            }
            return EvidenceSnapshot(
                session_id=session_id,
                artifacts=refs,
                claims=tuple(
                    claims[key]
                    for key in sorted(committed_claims)
                    if key in claims
                ),
                gaps=tuple(
                    gaps[key] for key in sorted(committed_gaps) if key in gaps
                ),
                events=events,
                artifact_events=tuple(
                    (key, tuple(artifact_events[key])) for key in artifact_ids
                ),
            )

    def _require_open(self, record: SessionRecord) -> None:
        if record.status in {'FROZEN', 'FINALIZED', 'REVIEWED'}:
            raise SessionError(f'session is not mutable: {record.status}')

    def _check_expected(
        self,
        record: SessionRecord,
        *,
        expected_revision: int | None,
        expected_tip: str | None,
    ) -> None:
        if (
            expected_revision is not None
            and expected_revision != record.revision
        ):
            raise SessionConflictError(
                f'session revision conflict: expected {expected_revision}, '
                f'current {record.revision}'
            )
        if expected_tip is not None and expected_tip != record.tip_event_id:
            raise SessionConflictError(
                f'session tip conflict: expected {expected_tip}, '
                f'current {record.tip_event_id}'
            )

    def _apply_scope_expansion(
        self,
        record: SessionRecord,
        mutation: ScopeExpansion,
        *,
        input_artifacts: tuple[str, ...],
    ) -> SessionRecord:
        self._require_open(record)
        if not record.policy.allow_scope_expansion:
            raise SessionError('scope expansion is disabled by policy')
        if mutation.source_artifact is not None:
            if mutation.source_artifact not in input_artifacts:
                raise SessionError(
                    'scope expansion source artifact must be an input binding'
                )
            self.artifacts.load(mutation.source_artifact)
        if (
            mutation.source_event is not None
            and mutation.source_event not in record.event_ids
        ):
            raise SessionError(
                'scope expansion source event is not in this session'
            )
        candidate, relative = self._scope_path(Path(mutation.path))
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
        return SessionRecord(
            **{
                **record.__dict__,
                'scope_paths': (*record.scope_paths, relative),
            }
        )

    def _append_result_locked(
        self,
        session_id: str,
        result: CapabilityResult,
        *,
        input_artifacts: tuple[str, ...] = (),
        actor_id: str = 'explorer',
        decision: dict[str, object] | None = None,
        parent_events: tuple[str, ...] | None = None,
        expected_revision: int | None = None,
        expected_tip: str | None = None,
        materialize: Callable[[], None] | None = None,
        verify_output: Callable[[ArtifactRef], None] | None = None,
    ) -> SessionRecord:
        """Append one result as one locked, atomically replaced graph state."""
        record, events, claims, gaps = self._read_graph(session_id)
        self._check_expected(
            record,
            expected_revision=expected_revision,
            expected_tip=expected_tip,
        )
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
        if not isinstance(result.mutations, tuple) or not all(
            isinstance(item, ScopeExpansion) for item in result.mutations
        ):
            raise SessionError('capability mutations are invalid')
        mutation_record = record
        for mutation in result.mutations:
            mutation_record = self._apply_scope_expansion(
                mutation_record,
                mutation,
                input_artifacts=inputs,
            )
        outputs: list[ArtifactRef] = []
        verify = (
            self.artifacts.verify if verify_output is None else verify_output
        )
        for ref in result.artifacts:
            verify(ref)
            outputs.append(ref)
            if verify_output is None:
                for input_id in ref.inputs:
                    self.artifacts.load(input_id)
        output_ids = tuple(ref.artifact_id for ref in outputs)
        if len(output_ids) != len(set(output_ids)):
            raise SessionError('capability result contains duplicate artifacts')
        existing_artifacts = {
            artifact_id
            for event in events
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
            existing = claims.get(item.claim_id)
            if existing is not None and existing != item:
                raise ArtifactIntegrityError(
                    f'graph node identity conflict: {item.claim_id}'
                )
            claims[item.claim_id] = item
        for item in result.gaps:
            existing = gaps.get(item.gap_id)
            if existing is not None and existing != item:
                raise ArtifactIntegrityError(
                    f'graph node identity conflict: {item.gap_id}'
                )
            gaps[item.gap_id] = item
        parents = (
            tuple(parent_events)
            if parent_events is not None
            else record.event_ids[-1:]
        )
        if any(parent not in record.event_ids for parent in parents):
            raise SessionError('event parent is not in this session')
        event_decision = {} if decision is None else dict(decision)
        if result.mutations:
            event_decision['mutations'] = [
                item.to_dict() for item in result.mutations
            ]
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
            decision=event_decision,
        )
        heads = [item for item in record.artifact_heads if item not in inputs]
        heads.extend(item for item in output_ids if item not in heads)
        updated = SessionRecord(
            **{
                **mutation_record.__dict__,
                'status': 'FROZEN'
                if result.status == 'integrity_error'
                else mutation_record.status,
                'artifact_heads': tuple(heads),
                'claim_ids': tuple(
                    dict.fromkeys((*record.claim_ids, *claim_ids))
                ),
                'gap_ids': tuple(dict.fromkeys((*record.gap_ids, *gap_ids))),
                'event_ids': (*record.event_ids, event.event_id),
                'revision': record.revision + 1,
                'tip_event_id': event.event_id,
                'updated_at': event.timestamp,
            }
        )
        if materialize is not None:
            materialize()
        return self._write_graph(
            session_id,
            updated,
            (*events, event),
            claims,
            gaps,
        )

    def append_result(
        self,
        session_id: str,
        result: CapabilityResult,
        *,
        input_artifacts: tuple[str, ...] = (),
        actor_id: str = 'explorer',
        decision: dict[str, object] | None = None,
        parent_events: tuple[str, ...] | None = None,
        expected_revision: int | None = None,
        expected_tip: str | None = None,
        materialize: Callable[[], None] | None = None,
        verify_output: Callable[[ArtifactRef], None] | None = None,
    ) -> SessionRecord:
        """Append a result under the session lock and freeze on integrity errors."""
        with self._locked(session_id):
            record = self.load(session_id)
            try:
                return self._append_result_locked(
                    session_id,
                    result,
                    input_artifacts=input_artifacts,
                    actor_id=actor_id,
                    decision=decision,
                    parent_events=parent_events,
                    expected_revision=expected_revision,
                    expected_tip=expected_tip,
                    materialize=materialize,
                    verify_output=verify_output,
                )
            except ArtifactIntegrityError:
                if record.status != 'FROZEN':
                    frozen = SessionRecord(
                        **{
                            **record.__dict__,
                            'status': 'FROZEN',
                            'revision': record.revision + 1,
                            'updated_at': _now(),
                        }
                    )
                    self._write_graph(
                        session_id,
                        frozen,
                        self._read_graph(session_id)[1],
                        self._read_graph(session_id)[2],
                        self._read_graph(session_id)[3],
                    )
                raise

    def finalize(
        self, session_id: str, acceptance_artifact: str
    ) -> SessionRecord:
        """Finalize from an explicit acceptance artifact, including UNKNOWN."""
        with self._locked(session_id):
            record, events, claims, gaps = self._read_graph(session_id)
            self._require_open(record)
            audit = self._audit_unlocked(
                session_id, record, events, claims, gaps, freeze=False
            )
            if audit['status'] != 'ok':
                raise SessionError(
                    'session audit must pass before finalization'
                )
            ref = self.artifacts.ref(acceptance_artifact)
            if ref.kind != 'acceptance':
                raise SessionError(
                    'finalization requires an acceptance artifact'
                )
            payload = self.artifacts.load(acceptance_artifact)['payload']
            if not isinstance(payload, dict) or payload.get('result') not in {
                'BUG',
                'CLEAN_REJECT',
                'SUPPORTED_STATIC',
                'UNKNOWN',
            }:
                raise SessionError('acceptance artifact result is invalid')
            if not any(
                acceptance_artifact in event.output_artifacts
                for event in events
            ):
                raise SessionError('acceptance artifact is not in this session')
            status = 'incomplete' if payload['result'] == 'UNKNOWN' else 'ok'
            event = _event(
                session_id=session_id,
                actor_id='explorer',
                capability_id='session.finalize',
                status=status,
                input_artifacts=(acceptance_artifact,),
                parent_events=record.event_ids[-1:],
                decision={'result': payload['result']},
            )
            updated = SessionRecord(
                **{
                    **record.__dict__,
                    'status': 'FINALIZED',
                    'event_ids': (*record.event_ids, event.event_id),
                    'revision': record.revision + 1,
                    'tip_event_id': event.event_id,
                    'updated_at': event.timestamp,
                }
            )
            return self._write_graph(
                session_id,
                updated,
                (*events, event),
                claims,
                gaps,
            )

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

    def _events(self, session_id: str) -> tuple[Event, ...]:
        return self._read_graph(session_id)[1]

    def _audit_unlocked(
        self,
        session_id: str,
        record: SessionRecord,
        events: tuple[Event, ...],
        claims: dict[str, Claim],
        gaps: dict[str, Gap],
        *,
        freeze: bool,
    ) -> dict[str, object]:
        """Verify graph state; caller holds the session lock when freezing."""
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
        for binding in record.policy.objective_bindings:
            try:
                current = _path(
                    self.project_root, Path(binding.path), 'objective lock'
                )
                if sha256_file(current) != binding.sha256:
                    errors.append(
                        {
                            'code': 'session-objective-changed',
                            'message': (
                                f'objective hash differs: {binding.objective_id}'
                            ),
                        }
                    )
                stored = self.artifacts.load(binding.artifact_id)
                ref = ArtifactRef.from_dict(stored['manifest']['artifact'])
                payload = stored['payload']
                if (
                    ref.kind != 'objective'
                    or ref.schema != 'objective-v1'
                    or ref.content_sha256 != binding.artifact_sha256
                    or not isinstance(payload, dict)
                    or payload.get('objective_id') != binding.objective_id
                    or payload.get('version') != binding.version
                ):
                    errors.append(
                        {
                            'code': 'session-objective-artifact-mismatch',
                            'message': binding.objective_id,
                        }
                    )
            except (ArtifactError, ContractError, SessionError) as error:
                errors.append(
                    {
                        'code': 'session-objective-invalid',
                        'message': str(error),
                    }
                )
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
        all_claim_ids = set(record.claim_ids) | known_claims | set(claims)
        all_gap_ids = set(record.gap_ids) | known_gaps | set(gaps)
        for claim_id in sorted(all_claim_ids):
            try:
                validate_id(claim_id, 'claim_id')
            except ContractError as error:
                errors.append(
                    {'code': 'claim-id-invalid', 'message': str(error)}
                )
                continue
            try:
                claim = claims[claim_id]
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
            except (KeyError, OSError, ContractError, ValueError) as error:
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
                gap = gaps[gap_id]
                if gap.gap_id != gap_id:
                    errors.append(
                        {'code': 'gap-id-mismatch', 'message': gap_id}
                    )
            except (KeyError, OSError, ContractError, ValueError) as error:
                errors.append(
                    {'code': 'gap-invalid', 'message': f'{gap_id}: {error}'}
                )
        if tuple(event_ids) != record.event_ids:
            errors.append(
                {
                    'code': 'event-index-mismatch',
                    'message': 'session event_ids differ from graph',
                }
            )
        if not set(record.claim_ids).issubset(known_claims):
            errors.append(
                {
                    'code': 'claim-index-mismatch',
                    'message': 'session claim_ids differ from graph',
                }
            )
        if not set(record.gap_ids).issubset(known_gaps):
            errors.append(
                {
                    'code': 'gap-index-mismatch',
                    'message': 'session gap_ids differ from graph',
                }
            )
        if not set(record.artifact_heads).issubset(known_artifacts):
            errors.append(
                {
                    'code': 'artifact-head-missing',
                    'message': 'session artifact head is absent',
                }
            )
        if record.tip_event_id != (event_ids[-1] if event_ids else None):
            errors.append(
                {
                    'code': 'tip-index-mismatch',
                    'message': 'session tip differs from graph',
                }
            )
        if record.revision < len(events):
            errors.append(
                {
                    'code': 'revision-index-mismatch',
                    'message': 'session revision is behind graph events',
                }
            )
        if errors and freeze and record.status != 'FROZEN':
            frozen = SessionRecord(
                **{
                    **record.__dict__,
                    'status': 'FROZEN',
                    'revision': record.revision + 1,
                    'updated_at': _now(),
                }
            )
            self._write_graph(session_id, frozen, events, claims, gaps)
        return {
            'session_id': session_id,
            'status': 'integrity_error' if errors else 'ok',
            'errors': errors,
            'event_count': len(events),
        }

    def audit(self, session_id: str) -> dict[str, object]:
        """Verify graph references and freeze the session on integrity errors."""
        with self._locked(session_id):
            record, events, claims, gaps = self._read_graph(session_id)
            return self._audit_unlocked(
                session_id, record, events, claims, gaps, freeze=True
            )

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
            if path.is_dir() and (path / 'graph.json').is_file():
                result.append(self.load(path.name))
        return tuple(result)
