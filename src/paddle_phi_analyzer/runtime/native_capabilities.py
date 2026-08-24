"""Capabilities whose mutations are applied by the session transaction."""

from __future__ import annotations

from typing import Any

from .capabilities import (
    CapabilityDescriptor,
    CapabilityInputSpec,
    CapabilityParameterSpec,
)
from .capability_api import CapabilityContext, CapabilityInputError
from .capability_contracts import AdapterResult, ScopeExpansion
from .evidence import inspect_evidence


def _scope_expand(context: CapabilityContext) -> AdapterResult:
    capability_id = 'scope.expand'
    raw_path = context.text('path')
    reason = context.text('reason')
    source_artifact = context.artifact_id('source_artifact', required=False)
    source_event = context.parameters.get('source_event')
    if source_event is not None and not isinstance(source_event, str):
        raise CapabilityInputError('source_event must be an event ID')
    binding_ids = dict(context.artifact_bindings).get('source_artifact', ())
    if source_artifact is not None and binding_ids != (source_artifact,):
        raise CapabilityInputError(
            'source_artifact must be supplied through the named input binding'
        )
    if source_artifact is None and source_event is None:
        raise CapabilityInputError(
            'scope expansion needs an artifact or event source'
        )
    if (
        source_event is not None
        and source_event not in context.session.event_ids
    ):
        raise CapabilityInputError(
            'scope expansion source event is not in this session'
        )
    if not context.session.policy.allow_scope_expansion:
        raise CapabilityInputError('scope expansion is disabled by policy')
    budget = context.integer('budget', default=1)
    candidate = context.path(
        raw_path, allow_directory=False, require_scope=False
    )
    if not any(
        candidate == root or candidate.is_relative_to(root)
        for root in (
            (context.project_root / item).resolve()
            for item in context.session.policy.scope_roots
        )
    ):
        raise CapabilityInputError('scope path is outside policy scope roots')
    relative = candidate.relative_to(context.project_root).as_posix()
    if (
        relative not in context.session.scope_paths
        and len(context.session.scope_paths)
        >= context.session.policy.max_scope_files
    ):
        raise CapabilityInputError('scope file budget exceeded')
    mutation = ScopeExpansion(
        path=relative,
        reason=reason.strip(),
        source_artifact=source_artifact,
        source_event=source_event,
        budget=budget,
    )
    return AdapterResult(
        capability_id=capability_id,
        status='ok',
        mutations=(mutation,),
    )


def register_native_capabilities(registry: Any) -> None:
    registry.register(
        CapabilityDescriptor(
            capability_id='scope.expand',
            version='1',
            description='Expand the current source scope with explicit provenance',
            requires=('scope-expansion-enabled',),
            inputs=(
                CapabilityInputSpec(
                    'source_artifact',
                    cardinality='optional',
                    required=False,
                ),
            ),
            effects=('scope-expand',),
            mutation_kinds=('scope.expand',),
            parameter_specs=(
                CapabilityParameterSpec('path', 'string'),
                CapabilityParameterSpec('reason', 'string'),
                CapabilityParameterSpec(
                    'source_event',
                    'string_or_null',
                    required=False,
                    default=None,
                ),
                CapabilityParameterSpec(
                    'budget', 'integer', required=False, default=1, minimum=1
                ),
            ),
            failure_modes=('blocked', 'recoverable'),
        ),
        _scope_expand,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='evidence.inspect',
            version='1',
            description='Inspect committed session evidence with deterministic filters',
            inputs=(
                CapabilityInputSpec(
                    'artifact',
                    cardinality='optional',
                    required=False,
                ),
            ),
            effects=('read-session-evidence',),
            parameter_specs=(
                CapabilityParameterSpec(
                    'artifact_id',
                    'string_or_null',
                    required=False,
                    default=None,
                ),
                CapabilityParameterSpec(
                    'artifact_kind',
                    'string_or_null',
                    required=False,
                    default=None,
                ),
                CapabilityParameterSpec(
                    'event_id', 'string_or_null', required=False, default=None
                ),
                CapabilityParameterSpec(
                    'gap_code', 'string_or_null', required=False, default=None
                ),
                CapabilityParameterSpec(
                    'lineage_input',
                    'string_or_null',
                    required=False,
                    default=None,
                ),
                CapabilityParameterSpec(
                    'input_ref', 'string_or_null', required=False, default=None
                ),
                CapabilityParameterSpec(
                    'limit',
                    'integer',
                    required=False,
                    default=256,
                    minimum=1,
                    maximum=512,
                ),
                CapabilityParameterSpec(
                    'location', 'object_or_null', required=False, default=None
                ),
                CapabilityParameterSpec(
                    'source_location',
                    'object_or_null',
                    required=False,
                    default=None,
                ),
            ),
            failure_modes=('blocked', 'integrity_error', 'recoverable'),
            persistence='receipt',
        ),
        inspect_evidence,
    )
