"""Shared API types for Explorer capability adapters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from .artifacts import ArtifactStore
from .contracts import SessionRecord

if TYPE_CHECKING:
    from .evidence import EvidenceSnapshot


class CapabilityInputError(ValueError):
    """Raised when an adapter input is missing or outside its contract."""


class CapabilityHandler(Protocol):
    def __call__(self, context: CapabilityContext) -> Any: ...


@dataclass(frozen=True)
class CapabilityContext:
    """Immutable context supplied to one capability invocation."""

    project_root: Path
    session: SessionRecord
    artifacts: ArtifactStore
    input_payload: dict[str, object]
    input_artifacts: tuple[str, ...] = ()
    input_bindings: tuple[tuple[str, tuple[str, ...]], ...] = ()
    evidence: EvidenceSnapshot | None = None

    def required(self, field: str) -> object:
        value = self.input_payload.get(field)
        if value is None:
            raise CapabilityInputError(f'missing capability input: {field}')
        return value

    def text(self, field: str, *, default: str | None = None) -> str:
        value = self.input_payload.get(field, default)
        if not isinstance(value, str) or not value:
            raise CapabilityInputError(f'{field} must be a non-empty string')
        return value

    def integer(self, field: str, *, default: int) -> int:
        value = self.input_payload.get(field, default)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise CapabilityInputError(f'{field} must be a positive integer')
        return value

    def path(
        self,
        value: str | Path,
        *,
        allow_directory: bool = True,
        require_scope: bool = True,
    ) -> Path:
        raw = Path(value)
        candidate = raw if raw.is_absolute() else self.project_root / raw
        if candidate.is_symlink():
            raise CapabilityInputError('capability paths must not be symlinks')
        candidate = candidate.resolve()
        if not candidate.is_relative_to(self.project_root.resolve()):
            raise CapabilityInputError(
                'capability path is outside project root'
            )
        if not candidate.exists() or (
            not allow_directory and not candidate.is_file()
        ):
            raise CapabilityInputError(
                f'capability path does not exist: {candidate}'
            )
        if require_scope and not self.in_scope(candidate):
            raise CapabilityInputError(
                'capability path is outside the current session scope'
            )
        return candidate

    def in_scope(self, candidate: Path) -> bool:
        root = self.project_root.resolve()
        candidate = candidate.resolve()
        for relative in self.session.scope_paths:
            scoped = (root / relative).resolve()
            if candidate == scoped:
                return True
            if scoped.is_dir() and candidate.is_relative_to(scoped):
                return True
        return False
