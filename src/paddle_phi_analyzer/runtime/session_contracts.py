"""Session identity, policy, and snapshot contracts."""

from __future__ import annotations

from dataclasses import dataclass

from .contract_primitives import ContractError
from .objectives import ObjectiveBinding

SESSION_CONTRACT_VERSION = 2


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

    objective_bindings: tuple[ObjectiveBinding, ...]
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
        if not self.objective_bindings:
            raise ContractError('policy objective bindings are required')
        objective_ids = tuple(
            item.objective_id for item in self.objective_bindings
        )
        if len(objective_ids) != len(set(objective_ids)):
            raise ContractError('policy objective IDs must be unique')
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
            'objective_bindings': [
                item.to_dict() for item in self.objective_bindings
            ],
            'scope_roots': list(self.scope_roots),
            'allow_scope_expansion': self.allow_scope_expansion,
            'read_only': self.read_only,
            'forbidden_effects': list(self.forbidden_effects),
            'max_scope_files': self.max_scope_files,
            'max_artifacts': self.max_artifacts,
        }

    @property
    def objective_ids(self) -> tuple[str, ...]:
        return tuple(item.objective_id for item in self.objective_bindings)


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
            'schema_version': SESSION_CONTRACT_VERSION,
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
