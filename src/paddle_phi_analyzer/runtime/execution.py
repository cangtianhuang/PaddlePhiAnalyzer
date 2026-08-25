"""Deep execution seam for Explorer capability invocations.

The execution module owns invocation validation, draft staging, and graph append. It
does not choose capabilities or impose an analysis recipe.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ..canonical_io import canonical_json
from .artifact_contracts import ArtifactDraft, ArtifactRef
from .artifacts import (
    ArtifactError,
    ArtifactIntegrityError,
    ArtifactStore,
    prepare_json_artifact,
)
from .capabilities import CapabilityDescriptor, CapabilityRegistry
from .capability_api import ArtifactReader, CapabilityContext
from .capability_contracts import AdapterResult, CapabilityResult
from .contract_primitives import required_string, validate_id
from .session_contracts import SessionRecord
from .session_store import SessionError, SessionStore


class ExecutionError(RuntimeError):
    """Base error for execution infrastructure failures."""


class ExecutionPersistenceError(ExecutionError):
    """Raised when a result cannot be safely committed to the graph."""


class DraftMaterializationError(ExecutionError):
    """Raised when an untrusted adapter draft cannot become an artifact."""


@dataclass(frozen=True)
class ArtifactBinding:
    name: str
    artifact_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        validate_id(self.name, 'artifact binding name')
        if not self.artifact_ids or len(self.artifact_ids) != len(
            set(self.artifact_ids)
        ):
            raise ExecutionError(
                'artifact binding IDs must be unique and non-empty'
            )
        for artifact_id in self.artifact_ids:
            validate_id(artifact_id, 'artifact binding artifact_id')


@dataclass(frozen=True)
class ExecutionRequest:
    session_id: str
    capability_id: str
    inputs: tuple[ArtifactBinding, ...] = ()
    parameters: dict[str, object] = field(default_factory=dict)
    actor_id: str = 'explorer'
    parent_events: tuple[str, ...] | None = None
    decision: dict[str, object] = field(default_factory=dict)
    attempt_id: str | None = None
    expected_revision: int | None = None
    expected_tip: str | None = None

    def __post_init__(self) -> None:
        validate_id(self.session_id, 'session_id')
        validate_id(self.capability_id, 'capability_id')
        required_string(self.actor_id, 'actor_id')
        names = tuple(item.name for item in self.inputs)
        if len(names) != len(set(names)):
            raise ExecutionError('artifact binding names must be unique')
        if self.parent_events is not None and len(self.parent_events) != len(
            set(self.parent_events)
        ):
            raise ExecutionError('parent events must be unique')
        if self.attempt_id is not None:
            validate_id(self.attempt_id, 'attempt_id')
        if self.expected_revision is not None and (
            isinstance(self.expected_revision, bool)
            or not isinstance(self.expected_revision, int)
            or self.expected_revision < 0
        ):
            raise ExecutionError(
                'expected_revision must be a non-negative integer'
            )
        if self.expected_tip is not None:
            validate_id(self.expected_tip, 'expected_tip')
        for field_name, value in (
            ('parameters', self.parameters),
            ('decision', self.decision),
        ):
            if not isinstance(value, dict):
                raise ExecutionError(f'{field_name} must be a JSON object')
            try:
                json.loads(canonical_json(value).decode('utf-8'))
            except (TypeError, ValueError) as error:
                raise ExecutionError(
                    f'{field_name} must be JSON data'
                ) from error


@dataclass(frozen=True)
class ExecutionReceipt:
    capability_id: str
    status: str
    result: CapabilityResult | None
    session: SessionRecord | None
    event_id: str | None
    committed: bool
    retryable: bool
    diagnostics: tuple[dict[str, object], ...]
    backend: str
    attempt_id: str


# Public callers may use the result-oriented name; receipts remain the
# concrete transport object returned by ExplorerRuntime.
ExecutionResult = ExecutionReceipt


class CapabilityExecution(Protocol):
    def catalog(self) -> tuple[CapabilityDescriptor, ...]: ...

    def execute(self, request: ExecutionRequest) -> ExecutionReceipt: ...


@dataclass(frozen=True)
class _StagedArtifact:
    ref: ArtifactRef
    manifest: dict[str, object]
    payload: object


class _StagedArtifactStore:
    """ArtifactStore facade that captures writes until execution commits."""

    def __init__(self, base: ArtifactStore) -> None:
        self._base = base
        self._staged: dict[str, _StagedArtifact] = {}

    def put_json(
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
        for input_id in inputs:
            self.load(input_id)
        ref, manifest, _ = prepare_json_artifact(
            kind,
            schema,
            payload,
            tool_id=tool_id,
            tool_version=tool_version,
            environment_fingerprint=environment_fingerprint,
            inputs=inputs,
            parameters=parameters,
        )
        existing = self._staged.get(ref.artifact_id)
        candidate = _StagedArtifact(ref, manifest, payload)
        if existing is not None and existing != candidate:
            raise ArtifactIntegrityError(
                f'staged artifact identity conflict: {ref.artifact_id}'
            )
        self._staged[ref.artifact_id] = candidate
        return ref

    def load(
        self,
        artifact_id: str,
        *,
        _seen: frozenset[str] = frozenset(),
    ) -> dict[str, object]:
        staged = self._staged.get(artifact_id)
        if staged is not None:
            if artifact_id in _seen:
                raise ArtifactIntegrityError(
                    f'artifact input cycle detected: {artifact_id}'
                )
            for input_id in staged.ref.inputs:
                self.load(input_id, _seen=_seen | {artifact_id})
            return {'manifest': staged.manifest, 'payload': staged.payload}
        return self._base.load(artifact_id, _seen=_seen)

    def ref(self, artifact_id: str) -> ArtifactRef:
        staged = self._staged.get(artifact_id)
        return staged.ref if staged is not None else self._base.ref(artifact_id)

    def verify(self, ref: ArtifactRef) -> None:
        loaded = self.load(ref.artifact_id)
        actual = ArtifactRef.from_dict(loaded['manifest']['artifact'])
        if actual != ref:
            raise ArtifactIntegrityError(
                f'artifact reference mismatch: {ref.artifact_id}'
            )

    def commit(self, roots: tuple[str, ...]) -> None:
        committed: set[str] = set()
        visiting: set[str] = set()

        def commit_one(artifact_id: str) -> None:
            if artifact_id in committed:
                return
            if artifact_id in visiting:
                raise ArtifactIntegrityError(
                    f'staged artifact input cycle detected: {artifact_id}'
                )
            staged = self._staged.get(artifact_id)
            if staged is None:
                self._base.load(artifact_id)
                committed.add(artifact_id)
                return
            visiting.add(artifact_id)
            for input_id in staged.ref.inputs:
                commit_one(input_id)
            self._base.put_json(
                staged.ref.kind,
                staged.ref.schema,
                staged.payload,
                tool_id=staged.ref.tool_id,
                tool_version=staged.ref.tool_version,
                environment_fingerprint=staged.ref.environment_fingerprint,
                inputs=staged.ref.inputs,
                parameters=staged.manifest.get('parameters', {}),
            )
            visiting.remove(artifact_id)
            committed.add(artifact_id)

        for root in roots:
            commit_one(root)


class _StagedArtifactReader:
    """Read-only view exposed to adapters during one staged invocation."""

    def __init__(self, store: _StagedArtifactStore) -> None:
        self._store = store

    def load(
        self,
        artifact_id: str,
        *,
        _seen: frozenset[str] = frozenset(),
    ) -> dict[str, object]:
        return self._store.load(artifact_id, _seen=_seen)

    def ref(self, artifact_id: str) -> ArtifactRef:
        return self._store.ref(artifact_id)

    def verify(self, ref: ArtifactRef) -> None:
        self._store.verify(ref)


class ExplorerRuntime:
    """Deep execution module for one dynamic Explorer capability invocation."""

    def __init__(
        self,
        project_root: Path,
        *,
        store: SessionStore | None = None,
        registry: CapabilityRegistry | None = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.store = store or SessionStore(self.project_root)
        self.registry = registry or CapabilityRegistry()

    def catalog(self) -> tuple[CapabilityDescriptor, ...]:
        return self.registry.descriptors()

    def execute(self, request: ExecutionRequest) -> ExecutionReceipt:
        attempt_id = request.attempt_id or f'attempt-{uuid.uuid4().hex[:16]}'
        try:
            session = self.store.load(request.session_id)
        except (OSError, ValueError, SessionError) as error:
            raise ExecutionPersistenceError(
                f'cannot load session {request.session_id}: {error}'
            ) from error
        if session.status != 'OPEN':
            result = CapabilityResult(
                capability_id=request.capability_id,
                status='blocked',
                diagnostics=(
                    {
                        'code': 'session-not-open',
                        'message': f'session is not open: {session.status}',
                    },
                ),
            )
            return self._receipt(
                request, attempt_id, result, session, None, False
            )
        descriptor = self.registry.descriptor(request.capability_id)
        receipt_only = (
            descriptor is not None and descriptor.persistence == 'receipt'
        )
        evidence = None
        if receipt_only:
            try:
                evidence = self.store.read_evidence(request.session_id)
            except (OSError, ValueError, SessionError) as error:
                result = CapabilityResult(
                    capability_id=request.capability_id,
                    status='integrity_error',
                    diagnostics=(
                        {
                            'code': 'evidence-integrity-error',
                            'message': str(error),
                        },
                    ),
                )
                return self._receipt(
                    request, attempt_id, result, session, None, False
                )
        try:
            parameters, input_ids, bindings = self._prepare_payload(request)
        except ExecutionError as error:
            result = CapabilityResult(
                capability_id=request.capability_id,
                status='blocked',
                diagnostics=({'code': 'input-invalid', 'message': str(error)},),
            )
            if receipt_only:
                return self._receipt(
                    request, attempt_id, result, session, None, False
                )
            return self._commit_result(
                request,
                attempt_id,
                session,
                result,
                input_ids=(),
            )
        staged = _StagedArtifactStore(self.store.artifacts)
        reader: ArtifactReader = _StagedArtifactReader(staged)

        def stage_adapter_draft(
            kind: str,
            schema: str,
            payload: object,
            *,
            inputs: tuple[str, ...] = (),
            parameters: dict[str, object] | None = None,
            effective_parameters: dict[str, object] | None = None,
            **_: object,
        ) -> ArtifactRef:
            artifact_parameters = {
                **(parameters or {}),
                'effective_parameters': dict(effective_parameters or {}),
            }
            return staged.put_json(
                kind,
                schema,
                payload,
                tool_id=request.capability_id,
                tool_version=descriptor.version if descriptor else 'unknown',
                environment_fingerprint=session.identity.environment_id,
                inputs=inputs,
                parameters=artifact_parameters,
            )

        result = self.registry.invoke(
            request.capability_id,
            context=CapabilityContext(
                project_root=self.project_root,
                session=session,
                artifacts=reader,
                parameters=parameters,
                artifact_bindings=bindings,
                evidence=evidence,
                draft_writer=stage_adapter_draft,
            ),
        )
        if descriptor is not None and getattr(result, 'drafts', ()):
            try:
                result = self._materialize_drafts(
                    request,
                    session,
                    descriptor.version,
                    result,
                    staged,
                    input_ids,
                )
            except DraftMaterializationError as error:
                result = CapabilityResult(
                    capability_id=request.capability_id,
                    status='blocked',
                    retryable=False,
                    diagnostics=(
                        {
                            'code': 'artifact-draft-invalid',
                            'message': str(error),
                        },
                    ),
                )
        if isinstance(result, AdapterResult):
            result = CapabilityResult(
                capability_id=result.capability_id,
                status=result.status,
                artifacts=result.artifacts,
                claims=result.claims,
                gaps=result.gaps,
                mutations=result.mutations,
                observations=result.observations,
                diagnostics=result.diagnostics,
                retryable=result.retryable,
            )
        if receipt_only:
            return self._receipt(
                request, attempt_id, result, session, None, False
            )
        produced_ids = {artifact.artifact_id for artifact in result.artifacts}
        output_ids = tuple(
            dict.fromkeys(
                input_id
                for artifact in result.artifacts
                for input_id in artifact.inputs
                if input_id not in produced_ids
            )
        )

        def materialize() -> None:
            staged.commit(tuple(item.artifact_id for item in result.artifacts))

        return self._commit_result(
            request,
            attempt_id,
            session,
            result,
            input_ids=tuple(dict.fromkeys((*input_ids, *output_ids))),
            materialize=materialize,
            verify_output=staged.verify,
        )

    @staticmethod
    def _reject_path_leaks(value: object, field: str) -> None:
        """Reject machine-specific paths before untrusted data enters the store."""
        if isinstance(value, str):
            normalized = value.replace('\\', '/')
            if (
                (Path(value).is_absolute() and normalized != '/')
                or re.match(r'^[A-Za-z]:/', normalized)
                or normalized.startswith('//')
                or normalized.startswith('/tmp/')
                or normalized.startswith('/var/tmp/')
            ):
                raise DraftMaterializationError(
                    f'{field} contains an absolute or temporary path'
                )
            return
        if isinstance(value, dict):
            for key, item in value.items():
                ExplorerRuntime._reject_path_leaks(item, f'{field}.{key}')
            return
        if isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                ExplorerRuntime._reject_path_leaks(item, f'{field}[{index}]')

    def _materialize_drafts(
        self,
        request: ExecutionRequest,
        session: SessionRecord,
        capability_version: str,
        result: AdapterResult,
        staged: _StagedArtifactStore,
        input_ids: tuple[str, ...],
    ) -> CapabilityResult:
        # Objective artifacts are immutable session-policy inputs.  They are
        # intentionally not ordinary invocation bindings, but capabilities
        # may include them in output lineage when evaluating the policy.
        allowed_inputs = {
            *input_ids,
            *(item.artifact_id for item in session.policy.objective_bindings),
        }
        refs: list[ArtifactRef] = []
        effective_parameters, parameter_error = (
            CapabilityRegistry._normalize_parameters(
                self.registry.descriptor(request.capability_id)
                or CapabilityDescriptor(
                    capability_id=request.capability_id,
                    version=capability_version,
                    description='runtime draft materialization',
                ),
                request.parameters,
            )
        )
        if parameter_error is not None:
            raise DraftMaterializationError(
                parameter_error.diagnostics[0]['message']
            )
        assert effective_parameters is not None
        for draft in result.drafts:
            if not isinstance(draft, ArtifactDraft):
                raise DraftMaterializationError(
                    'draft must be an ArtifactDraft'
                )
            unknown_inputs = sorted(set(draft.inputs) - allowed_inputs)
            if unknown_inputs:
                raise DraftMaterializationError(
                    'draft inputs must reference this invocation inputs: '
                    + ', '.join(unknown_inputs)
                )
            self._reject_path_leaks(draft.payload, f'draft {draft.output_key}')
            self._reject_path_leaks(
                draft.parameters, f'draft {draft.output_key}.parameters'
            )
            try:
                ref = staged.put_json(
                    draft.kind,
                    draft.schema,
                    draft.payload,
                    tool_id=request.capability_id,
                    tool_version=capability_version,
                    environment_fingerprint=session.identity.environment_id,
                    inputs=draft.inputs,
                    parameters={
                        **draft.parameters,
                        'effective_parameters': effective_parameters,
                    },
                )
                refs.append(ref)
                # Later drafts may depend on an artifact produced earlier in
                # this invocation; expose only materialized draft identities.
                allowed_inputs.add(ref.artifact_id)
            except (ArtifactError, TypeError, ValueError) as error:
                raise DraftMaterializationError(str(error)) from error
        return CapabilityResult(
            capability_id=result.capability_id,
            status=result.status,
            artifacts=tuple(refs),
            claims=result.claims,
            gaps=result.gaps,
            mutations=result.mutations,
            observations=result.observations,
            diagnostics=result.diagnostics,
            retryable=result.retryable,
        )

    def _prepare_payload(
        self, request: ExecutionRequest
    ) -> tuple[
        dict[str, object],
        tuple[str, ...],
        tuple[tuple[str, tuple[str, ...]], ...],
    ]:
        input_ids: list[str] = []
        bindings: list[tuple[str, tuple[str, ...]]] = []
        for binding in request.inputs:
            input_ids.extend(binding.artifact_ids)
            bindings.append((binding.name, binding.artifact_ids))
        return (
            dict(request.parameters),
            tuple(dict.fromkeys(input_ids)),
            tuple(bindings),
        )

    def _commit_result(
        self,
        request: ExecutionRequest,
        attempt_id: str,
        session: SessionRecord,
        result: CapabilityResult,
        *,
        input_ids: tuple[str, ...],
        materialize: Callable[[], None] | None = None,
        verify_output: Callable[[ArtifactRef], None] | None = None,
    ) -> ExecutionReceipt:
        try:
            updated = self.store.append_result(
                request.session_id,
                result,
                input_artifacts=input_ids,
                actor_id=request.actor_id,
                decision={
                    **request.decision,
                    'attempt_id': attempt_id,
                },
                parent_events=request.parent_events,
                expected_revision=request.expected_revision
                if request.expected_revision is not None
                else session.revision,
                expected_tip=request.expected_tip
                if request.expected_tip is not None
                else session.tip_event_id,
                materialize=materialize,
                verify_output=verify_output,
            )
        except (ArtifactError, SessionError, OSError) as error:
            raise ExecutionPersistenceError(
                f'cannot commit capability result: {error}'
            ) from error
        return self._receipt(
            request,
            attempt_id,
            result,
            updated,
            updated.event_ids[-1],
            True,
        )

    @staticmethod
    def _receipt(
        request: ExecutionRequest,
        attempt_id: str,
        result: CapabilityResult,
        session: SessionRecord | None,
        event_id: str | None,
        committed: bool,
    ) -> ExecutionReceipt:
        return ExecutionReceipt(
            capability_id=request.capability_id,
            status=result.status,
            result=result,
            session=session,
            event_id=event_id,
            committed=committed,
            retryable=result.retryable,
            diagnostics=result.diagnostics,
            backend='python',
            attempt_id=attempt_id,
        )
