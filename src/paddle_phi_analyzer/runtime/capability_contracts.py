"""Capability handler results and runtime mutation contracts."""

from __future__ import annotations

from dataclasses import dataclass

from .artifact_contracts import ArtifactDraft, ArtifactRef
from .contract_primitives import (
    CONTRACT_VERSION,
    ContractError,
    required_string,
    validate_id,
)
from .evidence_contracts import Claim, Gap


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
