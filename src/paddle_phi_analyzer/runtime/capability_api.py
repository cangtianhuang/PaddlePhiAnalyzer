"""Shared API types for Explorer capability adapters."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from .artifact_contracts import ArtifactDraft, ArtifactRef
from .capability_contracts import AdapterResult
from .session_contracts import SessionRecord

if TYPE_CHECKING:
    from .evidence import EvidenceSnapshot


class CapabilityInputError(ValueError):
    """Raised when an adapter input is missing or outside its contract."""


class ArtifactReader(Protocol):
    def load(
        self, artifact_id: str, *, _seen: frozenset[str] = frozenset()
    ) -> dict[str, object]: ...

    def ref(self, artifact_id: str) -> ArtifactRef: ...

    def verify(self, ref: ArtifactRef) -> None: ...


class CapabilityHandler(Protocol):
    def __call__(self, context: CapabilityContext) -> AdapterResult: ...


@dataclass(frozen=True, init=False)
class CapabilityContext:
    """Immutable context supplied to one capability invocation."""

    project_root: Path
    session: SessionRecord
    artifacts: ArtifactReader
    parameters: dict[str, object]
    artifact_bindings: tuple[tuple[str, tuple[str, ...]], ...]
    evidence: EvidenceSnapshot | None = None
    _draft_writer: Callable[..., ArtifactRef] | None = None
    _drafts: list[ArtifactDraft] | None = None

    def __init__(
        self,
        project_root: Path,
        session: SessionRecord,
        artifacts: ArtifactReader,
        parameters: dict[str, object] | None = None,
        artifact_bindings: tuple[tuple[str, tuple[str, ...]], ...] = (),
        evidence: EvidenceSnapshot | None = None,
        draft_writer: Callable[..., ArtifactRef] | None = None,
        **legacy: object,
    ) -> None:
        # Accept the old constructor spelling while callers migrate to the
        # explicit request boundary. These values are normalized into the new
        # fields and are not persisted as duplicate state.
        if parameters is None:
            value = legacy.pop('input_payload', {})
            parameters = value if isinstance(value, dict) else {}
        old_bindings = legacy.pop('input_bindings', None)
        if not artifact_bindings and old_bindings is not None:
            if not isinstance(old_bindings, tuple):
                raise TypeError('input_bindings must be a tuple')
            artifact_bindings = old_bindings
        legacy.pop('input_artifacts', None)
        if legacy:
            unknown = ', '.join(sorted(legacy))
            raise TypeError(f'unexpected capability context fields: {unknown}')
        if not isinstance(parameters, dict):
            raise TypeError('parameters must be a dictionary')
        bindings = tuple(artifact_bindings)
        names = tuple(name for name, _ in bindings)
        if len(names) != len(set(names)):
            raise TypeError('artifact binding names must be unique')
        object.__setattr__(self, 'project_root', project_root)
        object.__setattr__(self, 'session', session)
        object.__setattr__(self, 'artifacts', artifacts)
        object.__setattr__(self, 'parameters', dict(parameters))
        object.__setattr__(self, 'artifact_bindings', bindings)
        object.__setattr__(self, 'evidence', evidence)
        object.__setattr__(self, '_draft_writer', draft_writer)
        object.__setattr__(self, '_drafts', [])

    @property
    def input_payload(self) -> dict[str, object]:
        """Migration alias; new adapters use ``parameters``."""
        return self.parameters

    @property
    def input_bindings(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        """Migration alias; bindings are now named artifact inputs."""
        return self.artifact_bindings

    @property
    def input_artifacts(self) -> tuple[str, ...]:
        """Flatten named bindings without storing a duplicate input list."""
        return tuple(
            dict.fromkeys(
                artifact_id
                for _, artifact_ids in self.artifact_bindings
                for artifact_id in artifact_ids
            )
        )

    def required(self, field: str) -> object:
        value = self.parameters.get(field)
        if value is None:
            raise CapabilityInputError(f'missing capability input: {field}')
        return value

    def text(self, field: str, *, default: str | None = None) -> str:
        value = self.parameters.get(field, default)
        if value is default and field in dict(self.artifact_bindings):
            values = self.artifact_ids(field)
            if len(values) == 1:
                value = values[0]
        if not isinstance(value, str) or not value:
            raise CapabilityInputError(f'{field} must be a non-empty string')
        return value

    def integer(self, field: str, *, default: int) -> int:
        value = self.parameters.get(field, default)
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

    def artifact_ids(
        self, name: str, *, required: bool = True
    ) -> tuple[str, ...]:
        bindings = dict(self.artifact_bindings)
        values = bindings.get(name, ())
        if required and not values:
            raise CapabilityInputError(
                f'missing required artifact binding: {name}'
            )
        return values

    def artifact_id(self, name: str, *, required: bool = True) -> str | None:
        values = self.artifact_ids(name, required=required)
        if not values:
            return None
        if len(values) != 1:
            raise CapabilityInputError(
                f'artifact binding must contain one artifact: {name}'
            )
        return values[0]

    def draft_json(
        self,
        kind: str,
        schema: str,
        payload: object,
        *,
        tool_id: str,
        tool_version: str,
        environment_fingerprint: str,
        inputs: tuple[str, ...] = (),
        parameters: dict[str, object] | None = None,
    ) -> ArtifactRef:
        """Create a draft through Runtime's collector, never the formal store."""
        draft_parameters = {
            'effective_parameters': dict(self.parameters),
            **(parameters or {}),
        }
        draft = ArtifactDraft(
            output_key=f'{kind}-{len(self._drafts or ())}',
            kind=kind,
            schema=schema,
            payload=payload,
            inputs=inputs,
            parameters=draft_parameters,
        )
        if self._drafts is not None:
            self._drafts.append(draft)
        writer = self._draft_writer
        if writer is None:
            # Direct registry callers have no transaction boundary. Preserve
            # the old standalone behavior until they migrate to ExplorerRuntime.
            return self.artifacts.put_json(
                kind,
                schema,
                payload,
                tool_id=tool_id,
                tool_version=tool_version,
                environment_fingerprint=environment_fingerprint,
                inputs=inputs,
                parameters=draft_parameters,
            )
        return writer(
            kind,
            schema,
            payload,
            tool_id=tool_id,
            tool_version=tool_version,
            environment_fingerprint=environment_fingerprint,
            inputs=inputs,
            parameters=parameters,
            effective_parameters=self.parameters,
        )
