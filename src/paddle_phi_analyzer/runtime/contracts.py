"""Versioned contracts for Explorer sessions and immutable evidence graphs."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from .artifacts import canonical_json

CONTRACT_VERSION = 1
_SAFE_ID = re.compile(r'^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$')
_SHA256 = re.compile(r'^[0-9a-f]{64}$')


class ContractError(ValueError):
    """Raised when a persisted Explorer contract is invalid."""


def validate_id(value: object, field: str) -> str:
    if not isinstance(value, str) or _SAFE_ID.fullmatch(value) is None:
        raise ContractError(f'{field} must be a safe non-empty identifier')
    return value


def validate_sha256(value: object, field: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ContractError(f'{field} must be a lowercase SHA256 digest')
    return value


def required_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ContractError(f'{field} must be a non-empty string')
    return value


def _digest(kind: str, payload: object) -> str:
    return hashlib.sha256(
        canonical_json({'kind': kind, 'payload': payload})
    ).hexdigest()


def _string_tuple(values: object, field: str) -> tuple[str, ...]:
    if not isinstance(values, list) or not all(
        isinstance(item, str) and item for item in values
    ):
        raise ContractError(f'{field} must be a string array')
    if len(values) != len(set(values)):
        raise ContractError(f'{field} must not contain duplicates')
    return tuple(values)


@dataclass(frozen=True)
class ArtifactRef:
    """A content-addressed artifact reference, not an artifact payload."""

    artifact_id: str
    kind: str
    schema: str
    content_sha256: str
    tool_id: str
    tool_version: str
    environment_fingerprint: str
    inputs: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            'artifact_id': self.artifact_id,
            'kind': self.kind,
            'schema': self.schema,
            'content_sha256': self.content_sha256,
            'tool_id': self.tool_id,
            'tool_version': self.tool_version,
            'environment_fingerprint': self.environment_fingerprint,
            'inputs': list(self.inputs),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ArtifactRef:
        return cls(
            artifact_id=validate_id(payload.get('artifact_id'), 'artifact_id'),
            kind=required_string(payload.get('kind'), 'kind'),
            schema=required_string(payload.get('schema'), 'schema'),
            content_sha256=validate_sha256(
                payload.get('content_sha256'), 'content_sha256'
            ),
            tool_id=required_string(payload.get('tool_id'), 'tool_id'),
            tool_version=required_string(
                payload.get('tool_version'), 'tool_version'
            ),
            environment_fingerprint=required_string(
                payload.get('environment_fingerprint'),
                'environment_fingerprint',
            ),
            inputs=_string_tuple(payload.get('inputs', []), 'inputs'),
        )


@dataclass(frozen=True)
class SessionIdentity:
    target_id: str
    target_path: str
    target_sha256: str
    source_lock_path: str
    source_lock_sha256: str
    profile_path: str
    profile_sha256: str
    paddle_commit: str
    environment_id: str

    def to_dict(self) -> dict[str, object]:
        return {
            'target_id': self.target_id,
            'target_path': self.target_path,
            'target_sha256': self.target_sha256,
            'source_lock_path': self.source_lock_path,
            'source_lock_sha256': self.source_lock_sha256,
            'profile_path': self.profile_path,
            'profile_sha256': self.profile_sha256,
            'paddle_commit': self.paddle_commit,
            'environment_id': self.environment_id,
        }


@dataclass(frozen=True)
class SessionPolicy:
    """Immutable safety policy fixed when a session is created."""

    objective_ids: tuple[str, ...]
    scope_roots: tuple[str, ...]
    allow_scope_expansion: bool = True
    read_only: bool = True
    forbidden_effects: tuple[str, ...] = (
        'source-write',
        'compile',
        'link',
        'gpu-execution',
        'nvcc',
    )
    max_scope_files: int = 512
    max_artifacts: int = 4096

    def __post_init__(self) -> None:
        if (
            not self.objective_ids
            or len(self.objective_ids) != len(set(self.objective_ids))
            or not all(
                isinstance(item, str) and item for item in self.objective_ids
            )
        ):
            raise ContractError(
                'policy objective_ids must be unique and non-empty'
            )
        if (
            not self.scope_roots
            or len(self.scope_roots) != len(set(self.scope_roots))
            or not all(
                isinstance(item, str) and item for item in self.scope_roots
            )
        ):
            raise ContractError(
                'policy scope_roots must be unique and non-empty'
            )
        if not self.read_only:
            raise ContractError('policy must remain read-only')
        if self.max_scope_files <= 0 or self.max_artifacts <= 0:
            raise ContractError('policy limits must be positive')

    def to_dict(self) -> dict[str, object]:
        return {
            'objective_ids': list(self.objective_ids),
            'scope_roots': list(self.scope_roots),
            'allow_scope_expansion': self.allow_scope_expansion,
            'read_only': self.read_only,
            'forbidden_effects': list(self.forbidden_effects),
            'max_scope_files': self.max_scope_files,
            'max_artifacts': self.max_artifacts,
        }


@dataclass(frozen=True)
class Claim:
    claim_id: str
    claim_type: str
    disposition: str
    statement: str
    evidence: tuple[str, ...] = ()
    locations: tuple[dict[str, object], ...] = ()
    authority: str = 'observed'

    def to_dict(self) -> dict[str, object]:
        return {
            'claim_id': self.claim_id,
            'claim_type': self.claim_type,
            'disposition': self.disposition,
            'statement': self.statement,
            'evidence': list(self.evidence),
            'locations': list(self.locations),
            'authority': self.authority,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Claim:
        if not isinstance(payload, dict):
            raise ContractError('claim must be an object')
        return cls(
            claim_id=validate_id(payload.get('claim_id'), 'claim_id'),
            claim_type=required_string(payload.get('claim_type'), 'claim_type'),
            disposition=required_string(
                payload.get('disposition'), 'disposition'
            ),
            statement=required_string(payload.get('statement'), 'statement'),
            evidence=_string_tuple(payload.get('evidence', []), 'evidence'),
            locations=_object_tuple(payload.get('locations', []), 'locations'),
            authority=_authority(payload.get('authority', 'observed')),
        )


@dataclass(frozen=True)
class Gap:
    gap_id: str
    code: str
    severity: str
    statement: str
    required_for: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    recovery_obligations: tuple[RecoveryObligation, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.recovery_obligations, tuple) or not all(
            isinstance(item, RecoveryObligation)
            for item in self.recovery_obligations
        ):
            raise ContractError(
                'gap recovery_obligations must be a RecoveryObligation tuple'
            )
        if len(self.recovery_obligations) != len(
            {item.obligation_id for item in self.recovery_obligations}
        ):
            raise ContractError('gap recovery obligation IDs must be unique')

    def to_dict(self) -> dict[str, object]:
        return {
            'gap_id': self.gap_id,
            'code': self.code,
            'severity': self.severity,
            'statement': self.statement,
            'required_for': list(self.required_for),
            'evidence': list(self.evidence),
            'recovery_obligations': [
                item.to_dict() for item in self.recovery_obligations
            ],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Gap:
        if not isinstance(payload, dict):
            raise ContractError('gap must be an object')
        severity = payload.get('severity')
        if severity not in {'info', 'warning', 'blocking', 'critical'}:
            raise ContractError('gap severity is invalid')
        return cls(
            gap_id=validate_id(payload.get('gap_id'), 'gap_id'),
            code=required_string(payload.get('code'), 'code'),
            severity=severity,
            statement=required_string(payload.get('statement'), 'statement'),
            required_for=_string_tuple(
                payload.get('required_for', []), 'required_for'
            ),
            evidence=_string_tuple(payload.get('evidence', []), 'evidence'),
            recovery_obligations=_recovery_obligations(
                payload.get('recovery_obligations')
            ),
        )


@dataclass(frozen=True)
class RecoveryCapability:
    """A declared recovery capability contract, never an execution plan."""

    capability_id: str
    input_evidence: tuple[str, ...] = ()
    output_evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        validate_id(self.capability_id, 'recovery capability_id')
        for name, values in (
            ('input_evidence', self.input_evidence),
            ('output_evidence', self.output_evidence),
        ):
            if not isinstance(values, tuple) or not all(
                isinstance(item, str) and item for item in values
            ):
                raise ContractError(f'recovery {name} must be a string tuple')
            if len(values) != len(set(values)):
                raise ContractError(f'recovery {name} must be unique')

    def to_dict(self) -> dict[str, object]:
        return {
            'capability_id': self.capability_id,
            'input_evidence': list(self.input_evidence),
            'output_evidence': list(self.output_evidence),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RecoveryCapability:
        if not isinstance(payload, dict):
            raise ContractError('recovery capability must be an object')
        allowed = {'capability_id', 'input_evidence', 'output_evidence'}
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ContractError(
                'recovery capability contains unknown fields: '
                + ', '.join(unknown)
            )
        return cls(
            capability_id=validate_id(
                payload.get('capability_id'), 'recovery capability_id'
            ),
            input_evidence=_string_tuple(
                payload.get('input_evidence'), 'input_evidence'
            ),
            output_evidence=_string_tuple(
                payload.get('output_evidence'), 'output_evidence'
            ),
        )


@dataclass(frozen=True)
class RecoveryObligation:
    """Structured gap recovery requirement selected by Explorer."""

    obligation_id: str
    reason: str
    required_evidence: tuple[str, ...]
    capability_contracts: tuple[RecoveryCapability, ...] = ()
    prohibited_assumptions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        validate_id(self.obligation_id, 'recovery obligation_id')
        required_string(self.reason, 'recovery obligation reason')
        for name, values in (
            ('required_evidence', self.required_evidence),
            ('prohibited_assumptions', self.prohibited_assumptions),
        ):
            if (
                not isinstance(values, tuple)
                or not values
                or not all(isinstance(item, str) and item for item in values)
            ):
                raise ContractError(
                    f'recovery {name} must be a non-empty string tuple'
                )
            if len(values) != len(set(values)):
                raise ContractError(f'recovery {name} must be unique')
        if not isinstance(self.capability_contracts, tuple) or not all(
            isinstance(item, RecoveryCapability)
            for item in self.capability_contracts
        ):
            raise ContractError(
                'recovery capability_contracts must be a RecoveryCapability tuple'
            )
        capability_ids = tuple(
            item.capability_id for item in self.capability_contracts
        )
        if len(capability_ids) != len(set(capability_ids)):
            raise ContractError('recovery capability IDs must be unique')

    def to_dict(self) -> dict[str, object]:
        return {
            'obligation_id': self.obligation_id,
            'reason': self.reason,
            'required_evidence': list(self.required_evidence),
            'capability_contracts': [
                item.to_dict() for item in self.capability_contracts
            ],
            'prohibited_assumptions': list(self.prohibited_assumptions),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RecoveryObligation:
        if not isinstance(payload, dict):
            raise ContractError('recovery obligation must be an object')
        allowed = {
            'obligation_id',
            'reason',
            'required_evidence',
            'capability_contracts',
            'prohibited_assumptions',
        }
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ContractError(
                'recovery obligation contains unknown fields: '
                + ', '.join(unknown)
            )
        capabilities = payload.get('capability_contracts')
        if not isinstance(capabilities, list):
            raise ContractError('capability_contracts must be an object array')
        return cls(
            obligation_id=validate_id(
                payload.get('obligation_id'), 'recovery obligation_id'
            ),
            reason=required_string(
                payload.get('reason'), 'recovery obligation reason'
            ),
            required_evidence=_string_tuple(
                payload.get('required_evidence'), 'required_evidence'
            ),
            capability_contracts=tuple(
                RecoveryCapability.from_dict(item) for item in capabilities
            ),
            prohibited_assumptions=_string_tuple(
                payload.get('prohibited_assumptions'),
                'prohibited_assumptions',
            ),
        )


def _recovery_obligations(value: object) -> tuple[RecoveryObligation, ...]:
    if not isinstance(value, list):
        raise ContractError('recovery_obligations must be an object array')
    return tuple(RecoveryObligation.from_dict(item) for item in value)


@dataclass(frozen=True)
class Event:
    event_id: str
    session_id: str
    actor_id: str
    capability_id: str
    status: str
    input_artifacts: tuple[str, ...] = ()
    output_artifacts: tuple[str, ...] = ()
    claims: tuple[str, ...] = ()
    gaps: tuple[str, ...] = ()
    parent_events: tuple[str, ...] = ()
    decision: dict[str, object] = field(default_factory=dict)
    timestamp: str = ''

    def to_dict(self) -> dict[str, object]:
        return {
            'schema_version': CONTRACT_VERSION,
            'event_id': self.event_id,
            'session_id': self.session_id,
            'actor_id': self.actor_id,
            'capability_id': self.capability_id,
            'status': self.status,
            'input_artifacts': list(self.input_artifacts),
            'output_artifacts': list(self.output_artifacts),
            'claims': list(self.claims),
            'gaps': list(self.gaps),
            'parent_events': list(self.parent_events),
            'decision': self.decision,
            'timestamp': self.timestamp,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Event:
        if not isinstance(payload, dict):
            raise ContractError('event must be an object')
        status = payload.get('status')
        if status not in {
            'ok',
            'incomplete',
            'blocked',
            'recoverable',
            'invalidated',
            'integrity_error',
        }:
            raise ContractError('event status is invalid')
        return cls(
            event_id=validate_id(payload.get('event_id'), 'event_id'),
            session_id=validate_id(payload.get('session_id'), 'session_id'),
            actor_id=required_string(payload.get('actor_id'), 'actor_id'),
            capability_id=required_string(
                payload.get('capability_id'), 'capability_id'
            ),
            status=status,
            input_artifacts=_string_tuple(
                payload.get('input_artifacts', []), 'input_artifacts'
            ),
            output_artifacts=_string_tuple(
                payload.get('output_artifacts', []), 'output_artifacts'
            ),
            claims=_string_tuple(payload.get('claims', []), 'claims'),
            gaps=_string_tuple(payload.get('gaps', []), 'gaps'),
            parent_events=_string_tuple(
                payload.get('parent_events', []), 'parent_events'
            ),
            decision=_object(payload.get('decision', {}), 'decision'),
            timestamp=required_string(payload.get('timestamp'), 'timestamp'),
        )


@dataclass(frozen=True)
class ArtifactDraft:
    output_key: str
    kind: str
    schema: str
    payload: object
    inputs: tuple[str, ...] = ()
    parameters: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_id(self.output_key, 'artifact draft output_key')
        required_string(self.kind, 'artifact draft kind')
        required_string(self.schema, 'artifact draft schema')
        if len(self.inputs) != len(set(self.inputs)):
            raise ContractError('artifact draft inputs must be unique')
        for artifact_id in self.inputs:
            validate_id(artifact_id, 'artifact draft input')
        try:
            canonical_json(self.payload)
            parameters = json.loads(canonical_json(self.parameters).decode())
        except (TypeError, ValueError) as error:
            raise ContractError(
                'artifact draft payload must be JSON data'
            ) from error
        if not isinstance(parameters, dict):
            raise ContractError('artifact draft parameters must be an object')

    def to_dict(self) -> dict[str, object]:
        return {
            'output_key': self.output_key,
            'kind': self.kind,
            'schema': self.schema,
            'payload': self.payload,
            'inputs': list(self.inputs),
            'parameters': self.parameters,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ArtifactDraft:
        if not isinstance(payload, dict):
            raise ContractError('artifact draft must be an object')
        allowed = {
            'output_key',
            'kind',
            'schema',
            'payload',
            'inputs',
            'parameters',
        }
        unknown = set(payload) - allowed
        if unknown:
            raise ContractError(
                'artifact draft contains unknown fields: '
                + ', '.join(sorted(unknown))
            )
        inputs = payload.get('inputs', [])
        if not isinstance(inputs, list) or not all(
            isinstance(item, str) for item in inputs
        ):
            raise ContractError('artifact draft inputs must be a string array')
        parameters = payload.get('parameters', {})
        if not isinstance(parameters, dict):
            raise ContractError('artifact draft parameters must be an object')
        return cls(
            output_key=validate_id(
                payload.get('output_key'), 'artifact draft output_key'
            ),
            kind=required_string(payload.get('kind'), 'artifact draft kind'),
            schema=required_string(
                payload.get('schema'), 'artifact draft schema'
            ),
            payload=payload.get('payload'),
            inputs=tuple(inputs),
            parameters=dict(parameters),
        )


@dataclass(frozen=True)
class EvidenceConflict:
    """Immutable description of conflicting evidence sources."""

    conflict_id: str
    conflict_type: str
    statement: str
    source_artifacts: tuple[str, ...]
    domain: str = 'generic'
    source_claims: tuple[str, ...] = ()
    locations: tuple[dict[str, object], ...] = ()
    observations: tuple[dict[str, object], ...] = ()
    resolution_state: str = 'unresolved'

    def __post_init__(self) -> None:
        validate_id(self.conflict_id, 'conflict_id')
        required_string(self.conflict_type, 'conflict_type')
        required_string(self.statement, 'conflict statement')
        if self.domain not in {
            'generic',
            'integer-range',
            'loop',
            'memory',
            'launch',
            'dependency',
        }:
            raise ContractError('conflict domain is invalid')
        _string_tuple(list(self.source_artifacts), 'source_artifacts')
        _string_tuple(list(self.source_claims), 'source_claims')
        _object_tuple(list(self.locations), 'conflict locations')
        _object_tuple(list(self.observations), 'observations')
        for artifact_id in self.source_artifacts:
            validate_id(artifact_id, 'source_artifact')
        for claim_id in self.source_claims:
            validate_id(claim_id, 'source_claim')
        if self.resolution_state not in {'unresolved', 'resolved', 'dismissed'}:
            raise ContractError('conflict resolution state is invalid')

    def to_dict(self) -> dict[str, object]:
        return {
            'schema_version': CONTRACT_VERSION,
            'conflict_id': self.conflict_id,
            'conflict_type': self.conflict_type,
            'statement': self.statement,
            'source_artifacts': list(self.source_artifacts),
            'domain': self.domain,
            'source_claims': list(self.source_claims),
            'locations': list(self.locations),
            'observations': list(self.observations),
            'resolution_state': self.resolution_state,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvidenceConflict:
        if not isinstance(payload, dict):
            raise ContractError('evidence conflict must be an object')
        return cls(
            conflict_id=validate_id(payload.get('conflict_id'), 'conflict_id'),
            conflict_type=required_string(
                payload.get('conflict_type'), 'conflict_type'
            ),
            statement=required_string(
                payload.get('statement'), 'conflict statement'
            ),
            source_artifacts=_string_tuple(
                payload.get('source_artifacts', []), 'source_artifacts'
            ),
            domain=required_string(payload.get('domain'), 'domain'),
            source_claims=_string_tuple(
                payload.get('source_claims', []), 'source_claims'
            ),
            locations=_object_tuple(
                payload.get('locations'), 'conflict locations'
            ),
            observations=_object_tuple(
                payload.get('observations', []), 'observations'
            ),
            resolution_state=required_string(
                payload.get('resolution_state'), 'resolution_state'
            ),
        )


@dataclass(frozen=True)
class EvidenceReconciliation:
    """Append-only resolution evidence for one immutable conflict."""

    reconciliation_id: str
    conflict_artifact: str
    resolution_state: str
    statement: str
    evidence_artifacts: tuple[str, ...]
    domain: str = 'generic'

    def __post_init__(self) -> None:
        validate_id(self.reconciliation_id, 'reconciliation_id')
        validate_id(self.conflict_artifact, 'conflict_artifact')
        if self.resolution_state not in {'resolved', 'dismissed'}:
            raise ContractError('reconciliation resolution state is invalid')
        required_string(self.statement, 'reconciliation statement')
        if self.domain not in {
            'generic',
            'integer-range',
            'loop',
            'memory',
            'launch',
            'dependency',
        }:
            raise ContractError('reconciliation domain is invalid')
        _string_tuple(list(self.evidence_artifacts), 'evidence_artifacts')
        for artifact_id in self.evidence_artifacts:
            validate_id(artifact_id, 'evidence_artifact')

    def to_dict(self) -> dict[str, object]:
        return {
            'schema_version': CONTRACT_VERSION,
            'reconciliation_id': self.reconciliation_id,
            'conflict_artifact': self.conflict_artifact,
            'resolution_state': self.resolution_state,
            'statement': self.statement,
            'evidence_artifacts': list(self.evidence_artifacts),
            'domain': self.domain,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvidenceReconciliation:
        if not isinstance(payload, dict):
            raise ContractError('evidence reconciliation must be an object')
        return cls(
            reconciliation_id=validate_id(
                payload.get('reconciliation_id'), 'reconciliation_id'
            ),
            conflict_artifact=validate_id(
                payload.get('conflict_artifact'), 'conflict_artifact'
            ),
            resolution_state=required_string(
                payload.get('resolution_state'), 'resolution_state'
            ),
            statement=required_string(
                payload.get('statement'), 'reconciliation statement'
            ),
            evidence_artifacts=_string_tuple(
                payload.get('evidence_artifacts', []), 'evidence_artifacts'
            ),
            domain=required_string(payload.get('domain'), 'domain'),
        )


@dataclass(frozen=True)
class ScopeExpansion:
    path: str
    reason: str
    source_artifact: str | None = None
    source_event: str | None = None
    budget: int = 1

    def __post_init__(self) -> None:
        required_string(self.path, 'scope expansion path')
        required_string(self.reason, 'scope expansion reason')
        if self.source_artifact is None and self.source_event is None:
            raise ContractError(
                'scope expansion needs an artifact or event source'
            )
        if self.source_artifact is not None:
            validate_id(self.source_artifact, 'scope expansion source_artifact')
        if self.source_event is not None:
            validate_id(self.source_event, 'scope expansion source_event')
        if (
            isinstance(self.budget, bool)
            or not isinstance(self.budget, int)
            or self.budget <= 0
        ):
            raise ContractError('scope expansion budget must be positive')

    def to_dict(self) -> dict[str, object]:
        return {
            'kind': 'scope.expand',
            'path': self.path,
            'reason': self.reason,
            'source_artifact': self.source_artifact,
            'source_event': self.source_event,
            'budget': self.budget,
        }


@dataclass(frozen=True)
class CapabilityResult:
    capability_id: str
    status: str
    artifacts: tuple[ArtifactRef, ...] = ()
    claims: tuple[Claim, ...] = ()
    gaps: tuple[Gap, ...] = ()
    mutations: tuple[ScopeExpansion, ...] = ()
    observations: tuple[dict[str, object], ...] = ()
    diagnostics: tuple[dict[str, object], ...] = ()
    retryable: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            'schema_version': CONTRACT_VERSION,
            'capability_id': self.capability_id,
            'status': self.status,
            'artifacts': [item.to_dict() for item in self.artifacts],
            'claims': [item.to_dict() for item in self.claims],
            'gaps': [item.to_dict() for item in self.gaps],
            'mutations': [item.to_dict() for item in self.mutations],
            'observations': list(self.observations),
            'diagnostics': list(self.diagnostics),
            'retryable': self.retryable,
        }


@dataclass(frozen=True)
class AdapterResult:
    """Untrusted adapter output before Runtime materializes draft artifacts."""

    capability_id: str
    status: str
    artifacts: tuple[ArtifactRef, ...] = ()
    drafts: tuple[ArtifactDraft, ...] = ()
    claims: tuple[Claim, ...] = ()
    gaps: tuple[Gap, ...] = ()
    mutations: tuple[ScopeExpansion, ...] = ()
    observations: tuple[dict[str, object], ...] = ()
    diagnostics: tuple[dict[str, object], ...] = ()
    retryable: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            'schema_version': CONTRACT_VERSION,
            'capability_id': self.capability_id,
            'status': self.status,
            'artifacts': [item.to_dict() for item in self.artifacts],
            'drafts': [item.to_dict() for item in self.drafts],
            'claims': [item.to_dict() for item in self.claims],
            'gaps': [item.to_dict() for item in self.gaps],
            'mutations': [item.to_dict() for item in self.mutations],
            'observations': list(self.observations),
            'diagnostics': list(self.diagnostics),
            'retryable': self.retryable,
        }


@dataclass(frozen=True)
class SessionRecord:
    session_id: str
    status: str
    identity: SessionIdentity
    policy: SessionPolicy
    scope_paths: tuple[str, ...] = ()
    artifact_heads: tuple[str, ...] = ()
    claim_ids: tuple[str, ...] = ()
    gap_ids: tuple[str, ...] = ()
    event_ids: tuple[str, ...] = ()
    revision: int = 0
    tip_event_id: str | None = None
    created_at: str = ''
    updated_at: str = ''

    def to_dict(self) -> dict[str, object]:
        return {
            'schema_version': CONTRACT_VERSION,
            'session_id': self.session_id,
            'status': self.status,
            'identity': self.identity.to_dict(),
            'policy': self.policy.to_dict(),
            'scope_paths': list(self.scope_paths),
            'artifact_heads': list(self.artifact_heads),
            'claim_ids': list(self.claim_ids),
            'gap_ids': list(self.gap_ids),
            'event_ids': list(self.event_ids),
            'revision': self.revision,
            'tip_event_id': self.tip_event_id,
            'created_at': self.created_at,
            'updated_at': self.updated_at,
        }


def content_id(kind: str, payload: object) -> str:
    """Return the stable identity used by immutable graph nodes."""
    return f'{kind}-{_digest(kind, payload)[:24]}'


def _object(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ContractError(f'{field} must be an object')
    return dict(value)


def _object_tuple(value: object, field: str) -> tuple[dict[str, object], ...]:
    if not isinstance(value, list) or not all(
        isinstance(item, dict) for item in value
    ):
        raise ContractError(f'{field} must be an object array')
    return tuple(dict(item) for item in value)


def _authority(value: object) -> str:
    if value not in {'observed', 'derived', 'proved', 'agent_assertion'}:
        raise ContractError('claim authority is invalid')
    return value
