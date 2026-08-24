"""Evidence graph contracts and recovery obligations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .contract_primitives import (
    CONTRACT_VERSION,
    ContractError,
    _object,
    _object_tuple,
    _string_tuple,
    required_string,
    validate_id,
)


def _authority(value: object) -> str:
    if value not in {'observed', 'derived', 'proved', 'agent_assertion'}:
        raise ContractError('claim authority is invalid')
    return value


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
