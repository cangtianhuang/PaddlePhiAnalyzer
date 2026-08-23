"""Capabilities whose mutations are applied by the session transaction."""

from __future__ import annotations

from typing import Any

from .capabilities import CapabilityDescriptor, CapabilityInputSpec
from .capability_api import CapabilityContext, CapabilityInputError
from .contracts import CapabilityResult, ScopeExpansion
from .evidence import inspect_evidence


def _scope_expand(context: CapabilityContext) -> CapabilityResult:
    capability_id = 'scope.expand'
    raw_path = context.text('path')
    reason = context.text('reason')
    source_artifact = context.input_payload.get('source_artifact')
    source_event = context.input_payload.get('source_event')
    if source_artifact is not None and not isinstance(source_artifact, str):
        raise CapabilityInputError('source_artifact must be an artifact ID')
    if source_event is not None and not isinstance(source_event, str):
        raise CapabilityInputError('source_event must be an event ID')
    binding_ids = dict(context.input_bindings).get('source_artifact', ())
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
    return CapabilityResult(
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
            failure_modes=('blocked', 'integrity_error', 'recoverable'),
            persistence='receipt',
        ),
        inspect_evidence,
    )
