"""Dynamic capability registry used by Explorer sessions."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib.util import find_spec

from ..canonical_io import canonical_json
from .artifact_contracts import ArtifactDraft, ArtifactRef
from .artifacts import ArtifactError, ArtifactIntegrityError
from .capability_api import (
    CapabilityContext,
    CapabilityHandler,
    CapabilityInputError,
)
from .capability_contracts import (
    AdapterResult,
    CapabilityResult,
    ScopeExpansion,
)
from .contract_primitives import required_string, validate_id


@dataclass(frozen=True)
class CapabilityInputSpec:
    name: str
    kinds: tuple[str, ...] = ()
    schemas: tuple[str, ...] = ()
    cardinality: str = 'one'
    required: bool = True

    def __post_init__(self) -> None:
        validate_id(self.name, 'capability input name')
        if self.cardinality not in {'one', 'optional', 'many'}:
            raise ValueError('capability input cardinality is invalid')
        if self.cardinality == 'optional' and self.required:
            raise ValueError('optional input cannot be required')
        if len(self.kinds) != len(set(self.kinds)):
            raise ValueError('capability input kinds must be unique')
        if len(self.schemas) != len(set(self.schemas)):
            raise ValueError('capability input schemas must be unique')

    def to_dict(self) -> dict[str, object]:
        return {
            'name': self.name,
            'kinds': list(self.kinds),
            'schemas': list(self.schemas),
            'cardinality': self.cardinality,
            'required': self.required,
        }


@dataclass(frozen=True)
class CapabilityOutputSpec:
    kind: str
    schemas: tuple[str, ...] = ()
    cardinality: str = 'one'

    def __post_init__(self) -> None:
        required_string(self.kind, 'capability output kind')
        if self.cardinality not in {'one', 'optional', 'many'}:
            raise ValueError('capability output cardinality is invalid')
        if len(self.schemas) != len(set(self.schemas)):
            raise ValueError('capability output schemas must be unique')

    def to_dict(self) -> dict[str, object]:
        return {
            'kind': self.kind,
            'schemas': list(self.schemas),
            'cardinality': self.cardinality,
        }


@dataclass(frozen=True)
class CapabilityLimits:
    max_input_artifacts: int = 64
    max_output_artifacts: int = 16
    max_mutations: int = 8

    def __post_init__(self) -> None:
        for field_name in (
            'max_input_artifacts',
            'max_output_artifacts',
            'max_mutations',
        ):
            value = getattr(self, field_name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(f'{field_name} must be positive')

    def to_dict(self) -> dict[str, object]:
        return {
            'max_input_artifacts': self.max_input_artifacts,
            'max_output_artifacts': self.max_output_artifacts,
            'max_mutations': self.max_mutations,
        }


@dataclass(frozen=True)
class CapabilityParameterSpec:
    """A typed capability parameter with an explicit safe default or requirement."""

    name: str
    value_type: str
    required: bool = True
    default: object | None = None
    minimum: int | float | None = None
    maximum: int | float | None = None

    def __post_init__(self) -> None:
        validate_id(self.name, 'capability parameter name')
        if self.value_type not in {
            'string',
            'string_or_null',
            'integer',
            'number',
            'boolean',
            'object',
            'object_or_null',
            'array',
            'array_or_null',
        }:
            raise ValueError('capability parameter type is invalid')
        if self.required and self.default is not None:
            raise ValueError(
                'required capability parameter cannot have a default'
            )
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError('capability parameter bounds are invalid')

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            'name': self.name,
            'type': self.value_type,
            'required': self.required,
        }
        if not self.required:
            payload['default'] = self.default
        if self.minimum is not None:
            payload['minimum'] = self.minimum
        if self.maximum is not None:
            payload['maximum'] = self.maximum
        return payload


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
    contract_version: int = 1
    inputs: tuple[CapabilityInputSpec, ...] = ()
    outputs: tuple[CapabilityOutputSpec, ...] = ()
    parameter_specs: tuple[CapabilityParameterSpec, ...] = ()
    limits: CapabilityLimits = field(default_factory=CapabilityLimits)
    mutation_kinds: tuple[str, ...] = ()
    acceptance_obligations: tuple[str, ...] = ()
    persistence: str = 'event'

    def __post_init__(self) -> None:
        validate_id(self.capability_id, 'capability_id')
        required_string(self.version, 'version')
        required_string(self.description, 'description')
        if (
            isinstance(self.contract_version, bool)
            or not isinstance(self.contract_version, int)
            or self.contract_version <= 0
        ):
            raise ValueError('capability contract_version must be positive')
        names = tuple(item.name for item in self.inputs)
        if len(names) != len(set(names)):
            raise ValueError('capability input names must be unique')
        kinds = tuple(item.kind for item in self.outputs)
        if len(kinds) != len(set(kinds)):
            raise ValueError('capability output kinds must be unique')
        if len(self.mutation_kinds) != len(set(self.mutation_kinds)):
            raise ValueError('capability mutation kinds must be unique')
        parameter_names = tuple(item.name for item in self.parameter_specs)
        if len(parameter_names) != len(set(parameter_names)):
            raise ValueError('capability parameter names must be unique')
        if self.persistence not in {'event', 'receipt'}:
            raise ValueError('capability persistence must be event or receipt')

    def to_dict(self) -> dict[str, object]:
        return {
            'capability_id': self.capability_id,
            'version': self.version,
            'description': self.description,
            'requires': list(self.requires),
            'effects': list(self.effects),
            'failure_modes': list(self.failure_modes),
            'contract_version': self.contract_version,
            'inputs': [item.to_dict() for item in self.inputs],
            'outputs': [item.to_dict() for item in self.outputs],
            'parameters': [item.to_dict() for item in self.parameter_specs],
            'limits': self.limits.to_dict(),
            'mutation_kinds': list(self.mutation_kinds),
            'acceptance_obligations': list(self.acceptance_obligations),
            'persistence': self.persistence,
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

    def __init__(self, *, register_builtins: bool = True) -> None:
        self._capabilities: dict[str, _RegisteredCapability] = {}
        if register_builtins:
            self.register_builtins()

    def register_builtins(self) -> None:
        from .acceptance_adapters import register_acceptance_capabilities
        from .analysis_adapters import register_analysis_capabilities
        from .evidence_adapters import register_evidence_capabilities
        from .frontend_adapters import register_frontend_capabilities
        from .native_capabilities import register_native_capabilities

        register_frontend_capabilities(self)
        register_analysis_capabilities(self)
        register_evidence_capabilities(self)
        register_acceptance_capabilities(self)
        register_native_capabilities(self)

    @staticmethod
    def _normalize_parameters(
        descriptor: CapabilityDescriptor,
        parameters: dict[str, object],
    ) -> tuple[dict[str, object] | None, CapabilityResult | None]:
        if not descriptor.parameter_specs:
            return dict(parameters), None
        specs = {item.name: item for item in descriptor.parameter_specs}
        unknown = sorted(set(parameters) - set(specs))
        if unknown:
            return None, CapabilityRegistry._blocked(
                descriptor.capability_id,
                'capability-parameter-unknown',
                'unknown parameters: ' + ', '.join(unknown),
            )
        normalized: dict[str, object] = {}
        for name, spec in specs.items():
            if name in parameters:
                value = parameters[name]
            elif spec.required:
                return None, CapabilityRegistry._blocked(
                    descriptor.capability_id,
                    'capability-parameter-required',
                    f'missing required parameter: {name}',
                )
            else:
                value = spec.default
            valid = {
                'string': isinstance(value, str) and bool(value),
                'string_or_null': value is None
                or (isinstance(value, str) and bool(value)),
                'integer': isinstance(value, int)
                and not isinstance(value, bool),
                'number': isinstance(value, (int, float))
                and not isinstance(value, bool),
                'boolean': isinstance(value, bool),
                'object': isinstance(value, dict),
                'object_or_null': value is None or isinstance(value, dict),
                'array': isinstance(value, list),
                'array_or_null': value is None or isinstance(value, list),
            }[spec.value_type]
            if not valid:
                return None, CapabilityRegistry._blocked(
                    descriptor.capability_id,
                    'capability-parameter-type',
                    f'parameter {name} must be a {spec.value_type}',
                )
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if spec.minimum is not None and value < spec.minimum:
                    return None, CapabilityRegistry._blocked(
                        descriptor.capability_id,
                        'capability-parameter-range',
                        f'parameter {name} is below its minimum',
                    )
                if spec.maximum is not None and value > spec.maximum:
                    return None, CapabilityRegistry._blocked(
                        descriptor.capability_id,
                        'capability-parameter-range',
                        f'parameter {name} exceeds its maximum',
                    )
            normalized[name] = value
        return normalized, None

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

    def descriptor(self, capability_id: str) -> CapabilityDescriptor | None:
        """Return one descriptor for runtime-owned draft materialization."""
        registered = self._capabilities.get(capability_id)
        return None if registered is None else registered.descriptor

    @staticmethod
    def _blocked(
        capability_id: str, code: str, message: str
    ) -> CapabilityResult:
        return CapabilityResult(
            capability_id=capability_id,
            status='blocked',
            diagnostics=({'code': code, 'message': message},),
        )

    @staticmethod
    def _preflight_requires(
        descriptor: CapabilityDescriptor,
        context: CapabilityContext,
    ) -> CapabilityResult | None:
        for requirement in descriptor.requires:
            if requirement == 'scope-expansion-enabled':
                satisfied = context.session.policy.allow_scope_expansion
            elif requirement == 'read-only':
                satisfied = context.session.policy.read_only
            elif requirement.startswith('solver:'):
                satisfied = find_spec(requirement.partition(':')[2]) is not None
            else:
                return CapabilityRegistry._blocked(
                    descriptor.capability_id,
                    'capability-requirement-unknown',
                    f'unsupported capability requirement: {requirement}',
                )
            if not satisfied:
                return CapabilityRegistry._blocked(
                    descriptor.capability_id,
                    'capability-requirement-unsatisfied',
                    f'capability requirement is not satisfied: {requirement}',
                )
        return None

    @staticmethod
    def _validate_input_specs(
        descriptor: CapabilityDescriptor,
        context: CapabilityContext,
        input_refs: list[ArtifactRef],
    ) -> CapabilityResult | None:
        if len(input_refs) > descriptor.limits.max_input_artifacts:
            return CapabilityRegistry._blocked(
                descriptor.capability_id,
                'capability-input-limit',
                'capability input artifact limit exceeded',
            )
        if not descriptor.inputs:
            return None
        bindings = dict(context.artifact_bindings)
        allowed = {item.name for item in descriptor.inputs}
        unexpected = sorted(set(bindings) - allowed)
        if unexpected:
            return CapabilityRegistry._blocked(
                descriptor.capability_id,
                'capability-input-binding-unknown',
                'unknown input bindings: ' + ', '.join(unexpected),
            )
        for spec in descriptor.inputs:
            ids = bindings.get(spec.name, ())
            if spec.required and not ids:
                return CapabilityRegistry._blocked(
                    descriptor.capability_id,
                    'capability-input-required',
                    f'missing required input binding: {spec.name}',
                )
            if spec.cardinality in {'one', 'optional'} and len(ids) > 1:
                return CapabilityRegistry._blocked(
                    descriptor.capability_id,
                    'capability-input-cardinality',
                    f'input binding has too many artifacts: {spec.name}',
                )
            if spec.cardinality == 'many' and spec.required and not ids:
                return CapabilityRegistry._blocked(
                    descriptor.capability_id,
                    'capability-input-cardinality',
                    f'input binding must contain artifacts: {spec.name}',
                )
            for artifact_id in ids:
                ref = context.artifacts.ref(artifact_id)
                if spec.kinds and ref.kind not in spec.kinds:
                    return CapabilityRegistry._blocked(
                        descriptor.capability_id,
                        'capability-input-kind',
                        f'input {spec.name} has undeclared kind: {ref.kind}',
                    )
                if spec.schemas and ref.schema not in spec.schemas:
                    return CapabilityRegistry._blocked(
                        descriptor.capability_id,
                        'capability-input-schema',
                        f'input {spec.name} has undeclared schema: {ref.schema}',
                    )
        return None

    @staticmethod
    def _validate_output_specs(
        descriptor: CapabilityDescriptor,
        result: AdapterResult | CapabilityResult,
    ) -> CapabilityResult | None:
        drafts = getattr(result, 'drafts', ())
        if (
            len(result.artifacts) + len(drafts)
            > descriptor.limits.max_output_artifacts
        ):
            return CapabilityRegistry._blocked(
                descriptor.capability_id,
                'capability-output-limit',
                'capability output artifact limit exceeded',
            )
        if len(result.mutations) > descriptor.limits.max_mutations:
            return CapabilityRegistry._blocked(
                descriptor.capability_id,
                'capability-mutation-limit',
                'capability mutation limit exceeded',
            )
        undeclared_mutations = sorted(
            {
                'scope.expand'
                for mutation in result.mutations
                if 'scope.expand' not in descriptor.mutation_kinds
            }
        )
        if undeclared_mutations:
            return CapabilityRegistry._blocked(
                descriptor.capability_id,
                'capability-mutation-kind',
                'undeclared mutation kinds: ' + ', '.join(undeclared_mutations),
            )
        if not isinstance(result.observations, tuple) or not all(
            isinstance(item, dict) for item in result.observations
        ):
            return CapabilityRegistry._blocked(
                descriptor.capability_id,
                'capability-contract-invalid',
                'handler observations must be an object tuple',
            )
        try:
            for item in result.observations:
                canonical_json(item)
        except (TypeError, ValueError) as error:
            return CapabilityRegistry._blocked(
                descriptor.capability_id,
                'capability-contract-invalid',
                f'handler observations must be JSON data: {error}',
            )
        if descriptor.persistence == 'receipt' and (
            result.artifacts
            or drafts
            or result.claims
            or result.gaps
            or result.mutations
        ):
            return CapabilityRegistry._blocked(
                descriptor.capability_id,
                'capability-receipt-mutation',
                'receipt-only capability cannot return persisted evidence',
            )
        if descriptor.persistence == 'event' and result.observations:
            return CapabilityRegistry._blocked(
                descriptor.capability_id,
                'capability-observation-persistence',
                'event capability must persist evidence instead of observations',
            )
        outputs = tuple(
            (artifact.kind, artifact.schema) for artifact in result.artifacts
        ) + tuple((draft.kind, draft.schema) for draft in drafts)
        if not descriptor.outputs or result.status not in {'ok', 'incomplete'}:
            return None
        counts = {
            spec.kind: sum(kind == spec.kind for kind, _ in outputs)
            for spec in descriptor.outputs
        }
        declared = {spec.kind for spec in descriptor.outputs}
        unexpected = sorted({kind for kind, _ in outputs} - declared)
        if unexpected:
            return CapabilityRegistry._blocked(
                descriptor.capability_id,
                'capability-output-kind',
                'undeclared output kinds: ' + ', '.join(unexpected),
            )
        for spec in descriptor.outputs:
            count = counts[spec.kind]
            if spec.cardinality == 'one' and count != 1:
                return CapabilityRegistry._blocked(
                    descriptor.capability_id,
                    'capability-output-cardinality',
                    f'output kind requires exactly one artifact: {spec.kind}',
                )
            if spec.cardinality == 'optional' and count > 1:
                return CapabilityRegistry._blocked(
                    descriptor.capability_id,
                    'capability-output-cardinality',
                    f'output kind allows at most one artifact: {spec.kind}',
                )
            for kind, schema in outputs:
                if (
                    kind == spec.kind
                    and spec.schemas
                    and schema not in spec.schemas
                ):
                    return CapabilityRegistry._blocked(
                        descriptor.capability_id,
                        'capability-output-schema',
                        f'output {spec.kind} has undeclared schema: {schema}',
                    )
        return None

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
        payload = dict(context.parameters)
        if input_payload is not None:
            if not isinstance(input_payload, dict):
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
            payload.update(input_payload)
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
        registered = self._capabilities[capability_id]
        normalized, parameter_error = self._normalize_parameters(
            registered.descriptor, payload
        )
        if parameter_error is not None:
            return parameter_error
        assert normalized is not None
        payload = normalized
        input_bindings = context.artifact_bindings
        if (
            input_payload is not None
            and not input_bindings
            and context._draft_writer is None
            and registered.descriptor.inputs
        ):
            # Standalone registry callers from the pre-Runtime API may still
            # pass artifact IDs in the payload. ExplorerRuntime never enters
            # this branch: it always supplies explicit bindings.
            derived_bindings: list[tuple[str, tuple[str, ...]]] = []
            for spec in registered.descriptor.inputs:
                value = payload.get(spec.name)
                if isinstance(value, str) and value:
                    artifact_ids = (value,)
                elif isinstance(value, list) and all(
                    isinstance(item, str) and item for item in value
                ):
                    artifact_ids = tuple(value)
                else:
                    continue
                derived_bindings.append((spec.name, artifact_ids))
            input_bindings = tuple(derived_bindings)
        invocation = CapabilityContext(
            project_root=context.project_root.resolve(),
            session=context.session,
            artifacts=context.artifacts,
            parameters=dict(payload),
            artifact_bindings=input_bindings,
            evidence=context.evidence,
            draft_writer=context._draft_writer,
        )
        context = invocation
        requirement_error = self._preflight_requires(
            registered.descriptor, context
        )
        if requirement_error is not None:
            return requirement_error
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
        input_contract_error = self._validate_input_specs(
            registered.descriptor,
            context,
            input_refs,
        )
        if input_contract_error is not None:
            return input_contract_error
        if not registered.descriptor.inputs and registered.descriptor.consumes:
            unexpected_inputs = sorted(
                {
                    ref.kind
                    for ref in input_refs
                    if ref.kind not in registered.descriptor.consumes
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
        if not isinstance(result, (AdapterResult, CapabilityResult)):
            return CapabilityResult(
                capability_id=capability_id,
                status='recoverable',
                retryable=False,
                diagnostics=(
                    {
                        'code': 'capability-contract-invalid',
                        'message': 'handler did not return AdapterResult',
                    },
                ),
            )
        if (
            isinstance(result, AdapterResult)
            and context._draft_writer is not None
            and context._drafts
        ):
            result = AdapterResult(
                capability_id=result.capability_id,
                status=result.status,
                drafts=tuple(context._drafts),
                claims=result.claims,
                gaps=result.gaps,
                mutations=result.mutations,
                observations=result.observations,
                diagnostics=result.diagnostics,
                retryable=result.retryable,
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
        drafts = getattr(result, 'drafts', ())
        if not isinstance(drafts, tuple) or not all(
            isinstance(draft, ArtifactDraft) for draft in drafts
        ):
            return CapabilityResult(
                capability_id=capability_id,
                status='recoverable',
                retryable=False,
                diagnostics=(
                    {
                        'code': 'capability-contract-invalid',
                        'message': 'handler drafts must be an ArtifactDraft tuple',
                    },
                ),
            )
        if result.artifacts and drafts:
            return CapabilityResult(
                capability_id=capability_id,
                status='recoverable',
                retryable=False,
                diagnostics=(
                    {
                        'code': 'capability-contract-invalid',
                        'message': 'handler cannot return artifacts and drafts together',
                    },
                ),
            )
        output_keys = tuple(draft.output_key for draft in drafts)
        if len(output_keys) != len(set(output_keys)):
            return CapabilityResult(
                capability_id=capability_id,
                status='recoverable',
                retryable=False,
                diagnostics=(
                    {
                        'code': 'capability-contract-invalid',
                        'message': 'handler draft output_key values must be unique',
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
        output_contract_error = self._validate_output_specs(
            registered.descriptor, result
        )
        if output_contract_error is not None:
            return output_contract_error
        declared_kinds = {
            output.kind for output in registered.descriptor.outputs
        }
        if not declared_kinds:
            declared_kinds = set(registered.descriptor.produces)
        unexpected_kinds = sorted(
            {
                artifact.kind
                for artifact in result.artifacts
                if artifact.kind not in declared_kinds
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
