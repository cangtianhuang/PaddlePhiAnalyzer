"""Dynamic capability registry used by Explorer sessions."""

from __future__ import annotations

from dataclasses import dataclass

from .artifacts import ArtifactError, ArtifactIntegrityError
from .capability_api import (
    CapabilityContext,
    CapabilityHandler,
    CapabilityInputError,
)
from .contracts import (
    ArtifactRef,
    CapabilityResult,
    ScopeExpansion,
    required_string,
    validate_id,
)


@dataclass(frozen=True)
class CapabilityDescriptor:
    capability_id: str
    version: str
    description: str
    requires: tuple[str, ...] = ()
    consumes: tuple[str, ...] = ()
    produces: tuple[str, ...] = ()
    effects: tuple[str, ...] = ()
    failure_modes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        validate_id(self.capability_id, 'capability_id')
        required_string(self.version, 'version')
        required_string(self.description, 'description')

    def to_dict(self) -> dict[str, object]:
        return {
            'capability_id': self.capability_id,
            'version': self.version,
            'description': self.description,
            'requires': list(self.requires),
            'consumes': list(self.consumes),
            'produces': list(self.produces),
            'effects': list(self.effects),
            'failure_modes': list(self.failure_modes),
        }


@dataclass(frozen=True)
class _RegisteredCapability:
    descriptor: CapabilityDescriptor
    handler: CapabilityHandler


class CapabilityRegistry:
    """Registry implementation with explicit handlers and no fixed recipe."""

    _RESULT_STATUSES = frozenset(
        {
            'ok',
            'incomplete',
            'blocked',
            'recoverable',
            'invalidated',
            'integrity_error',
        }
    )

    def __init__(self, *, register_defaults: bool = True) -> None:
        self._capabilities: dict[str, _RegisteredCapability] = {}
        if register_defaults:
            self._register_defaults()

    def _register_defaults(self) -> None:
        from .adapters import register_frontend_capabilities
        from .native_capabilities import register_native_capabilities

        register_frontend_capabilities(self)
        register_native_capabilities(self)

    def register(
        self,
        descriptor: CapabilityDescriptor,
        handler: CapabilityHandler,
    ) -> None:
        if descriptor.capability_id in self._capabilities:
            raise ValueError(
                f'capability already registered: {descriptor.capability_id}'
            )
        self._capabilities[descriptor.capability_id] = _RegisteredCapability(
            descriptor, handler
        )

    def descriptors(self) -> tuple[CapabilityDescriptor, ...]:
        return tuple(
            self._capabilities[key].descriptor
            for key in sorted(self._capabilities)
        )

    def invoke(
        self,
        capability_id: str,
        input_payload: dict[str, object] | None = None,
        *,
        context: CapabilityContext | None = None,
    ) -> CapabilityResult:
        if capability_id not in self._capabilities:
            return CapabilityResult(
                capability_id=capability_id,
                status='blocked',
                diagnostics=(
                    {
                        'code': 'capability-not-registered',
                        'message': (
                            f'capability is not registered yet: {capability_id}'
                        ),
                    },
                ),
            )
        if context is None:
            return CapabilityResult(
                capability_id=capability_id,
                status='blocked',
                diagnostics=(
                    {
                        'code': 'session-context-required',
                        'message': 'capability invocation requires a session context',
                    },
                ),
            )
        if context.session.status != 'OPEN':
            return CapabilityResult(
                capability_id=capability_id,
                status='blocked',
                diagnostics=(
                    {
                        'code': 'session-not-open',
                        'message': (
                            'capability invocation requires an OPEN session: '
                            f'{context.session.status}'
                        ),
                    },
                ),
            )
        payload = input_payload or {}
        if not isinstance(payload, dict):
            return CapabilityResult(
                capability_id=capability_id,
                status='blocked',
                diagnostics=(
                    {
                        'code': 'input-invalid',
                        'message': 'capability input must be a JSON object',
                    },
                ),
            )
        invocation = CapabilityContext(
            project_root=context.project_root.resolve(),
            session=context.session,
            artifacts=context.artifacts,
            input_payload=dict(payload),
            input_artifacts=context.input_artifacts,
            input_bindings=context.input_bindings,
        )
        registered = self._capabilities[capability_id]
        forbidden_effects = tuple(
            sorted(
                set(registered.descriptor.effects)
                & set(context.session.policy.forbidden_effects)
            )
        )
        if forbidden_effects:
            return CapabilityResult(
                capability_id=capability_id,
                status='blocked',
                diagnostics=(
                    {
                        'code': 'policy-effect-forbidden',
                        'message': (
                            'capability effects are forbidden by session policy: '
                            + ', '.join(forbidden_effects)
                        ),
                    },
                ),
            )
        input_refs = []
        for artifact_id in context.input_artifacts:
            try:
                input_refs.append(context.artifacts.ref(artifact_id))
            except ArtifactIntegrityError as error:
                return CapabilityResult(
                    capability_id=capability_id,
                    status='integrity_error',
                    diagnostics=(
                        {
                            'code': 'artifact-integrity-error',
                            'message': str(error),
                        },
                    ),
                )
            except ArtifactError as error:
                return CapabilityResult(
                    capability_id=capability_id,
                    status='blocked',
                    diagnostics=(
                        {'code': 'input-invalid', 'message': str(error)},
                    ),
                )
        unexpected_inputs = sorted(
            {
                ref.kind
                for ref in input_refs
                if registered.descriptor.consumes
                and ref.kind not in registered.descriptor.consumes
            }
        )
        if unexpected_inputs:
            return CapabilityResult(
                capability_id=capability_id,
                status='blocked',
                diagnostics=(
                    {
                        'code': 'input-artifact-kind-invalid',
                        'message': (
                            'handler received undeclared artifact kinds: '
                            + ', '.join(unexpected_inputs)
                        ),
                    },
                ),
            )
        try:
            result = registered.handler(invocation)
        except CapabilityInputError as error:
            return CapabilityResult(
                capability_id=capability_id,
                status='blocked',
                diagnostics=({'code': 'input-invalid', 'message': str(error)},),
            )
        except ArtifactIntegrityError as error:
            return CapabilityResult(
                capability_id=capability_id,
                status='integrity_error',
                diagnostics=(
                    {'code': 'artifact-integrity-error', 'message': str(error)},
                ),
            )
        except ArtifactError as error:
            return CapabilityResult(
                capability_id=capability_id,
                status='blocked',
                diagnostics=(
                    {'code': 'artifact-input-invalid', 'message': str(error)},
                ),
            )
        except (
            Exception
        ) as error:  # adapters must never crash the Explorer loop
            return CapabilityResult(
                capability_id=capability_id,
                status='recoverable',
                retryable=True,
                diagnostics=(
                    {
                        'code': 'capability-failed',
                        'message': f'{type(error).__name__}: {error}',
                    },
                ),
            )
        if not isinstance(result, CapabilityResult):
            return CapabilityResult(
                capability_id=capability_id,
                status='recoverable',
                retryable=False,
                diagnostics=(
                    {
                        'code': 'capability-contract-invalid',
                        'message': 'handler did not return CapabilityResult',
                    },
                ),
            )
        if result.capability_id != capability_id:
            return CapabilityResult(
                capability_id=capability_id,
                status='integrity_error',
                diagnostics=(
                    {
                        'code': 'capability-id-mismatch',
                        'message': result.capability_id,
                    },
                ),
            )
        if result.status not in self._RESULT_STATUSES:
            return CapabilityResult(
                capability_id=capability_id,
                status='recoverable',
                retryable=False,
                diagnostics=(
                    {
                        'code': 'capability-contract-invalid',
                        'message': f'unsupported result status: {result.status}',
                    },
                ),
            )
        if (
            result.status not in {'ok', 'incomplete'}
            and result.status not in registered.descriptor.failure_modes
        ):
            return CapabilityResult(
                capability_id=capability_id,
                status='recoverable',
                retryable=False,
                diagnostics=(
                    {
                        'code': 'capability-contract-invalid',
                        'message': (
                            f'{result.status} is not declared by capability '
                            f'{capability_id}'
                        ),
                    },
                ),
            )
        if not isinstance(result.artifacts, tuple) or not all(
            isinstance(artifact, ArtifactRef) for artifact in result.artifacts
        ):
            return CapabilityResult(
                capability_id=capability_id,
                status='recoverable',
                retryable=False,
                diagnostics=(
                    {
                        'code': 'capability-contract-invalid',
                        'message': 'handler artifacts must be an ArtifactRef tuple',
                    },
                ),
            )
        if not isinstance(result.mutations, tuple) or not all(
            isinstance(mutation, ScopeExpansion)
            for mutation in result.mutations
        ):
            return CapabilityResult(
                capability_id=capability_id,
                status='recoverable',
                retryable=False,
                diagnostics=(
                    {
                        'code': 'capability-contract-invalid',
                        'message': 'handler mutations must be a ScopeExpansion tuple',
                    },
                ),
            )
        unexpected_kinds = sorted(
            {
                artifact.kind
                for artifact in result.artifacts
                if artifact.kind not in registered.descriptor.produces
            }
        )
        if unexpected_kinds:
            return CapabilityResult(
                capability_id=capability_id,
                status='recoverable',
                retryable=False,
                diagnostics=(
                    {
                        'code': 'capability-contract-invalid',
                        'message': (
                            'handler produced undeclared artifact kinds: '
                            + ', '.join(unexpected_kinds)
                        ),
                    },
                ),
            )
        try:
            for artifact in result.artifacts:
                context.artifacts.verify(artifact)
        except ArtifactIntegrityError as error:
            return CapabilityResult(
                capability_id=capability_id,
                status='integrity_error',
                diagnostics=(
                    {
                        'code': 'artifact-integrity-error',
                        'message': str(error),
                    },
                ),
            )
        except ArtifactError as error:
            return CapabilityResult(
                capability_id=capability_id,
                status='recoverable',
                retryable=False,
                diagnostics=(
                    {
                        'code': 'capability-contract-invalid',
                        'message': str(error),
                    },
                ),
            )
        return result
