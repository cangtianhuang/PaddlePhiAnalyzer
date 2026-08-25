"""Evidence capability adapters for explicit contracts and reconciliation."""

from __future__ import annotations

from typing import Any

from .. import __version__
from ..frontend.clang_ast import AstUnit
from ..modeling.external_contracts import extract_source_contract
from .adapter_support import (
    artifact_reference,
    bound_ids,
    claim,
    conflict_recovery,
    gap,
    load_payload,
    required_object,
    string_list,
)
from .artifacts import ArtifactIntegrityError
from .capability_api import CapabilityContext, CapabilityInputError
from .capability_contracts import AdapterResult
from .contract_primitives import ContractError, content_id
from .evidence_contracts import (
    EvidenceConflict,
    EvidenceReconciliation,
)

_TOOL_VERSION = __version__


def _external_contract_review(context: CapabilityContext) -> AdapterResult:
    capability_id = 'evidence.external-contract-review'
    contract_id = context.artifact_id('contract_artifact')
    payload = load_payload(context, contract_id)
    if payload.get('kind') != 'external-contract':
        raise CapabilityInputError(
            'contract_artifact must contain an external-contract payload'
        )
    missing_effects = payload.get('missing_effects')
    facts = payload.get('facts')
    effects = payload.get('effects')
    subject = payload.get('subject')
    version = payload.get('version')
    applicability = payload.get('applicability')
    complete = (
        payload.get('status') == 'observed'
        and payload.get('extraction_mode') == 'deterministic'
        and
        isinstance(subject, str)
        and bool(subject)
        and isinstance(version, str)
        and bool(version)
        and isinstance(applicability, dict)
        and bool(applicability)
        and isinstance(facts, dict)
        and bool(facts)
        and isinstance(effects, dict)
        and bool(effects)
        and isinstance(missing_effects, list)
        and not missing_effects
    )
    review = {
        'schema_version': 1,
        'kind': 'external-contract-review',
        'authority': 'derived',
        'status': 'derived' if complete else 'unknown',
        'subject': subject if isinstance(subject, str) else '<unknown>',
        'version': version if isinstance(version, str) else '<unknown>',
        'source': {
            'type': 'review',
            'reference': contract_id,
        },
        'applicability': applicability
        if isinstance(applicability, dict)
        else {},
        'facts': facts if isinstance(facts, dict) else {},
        'effects': effects if isinstance(effects, dict) else {},
        'missing_effects': list(missing_effects)
        if isinstance(missing_effects, list)
        else ['contract-shape'],
        'contract_artifact': contract_id,
    }
    ref = context.draft_json(
        'external-contract-review',
        'external-contract-review-v1',
        review,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=(contract_id,),
        parameters={'contract_artifact': contract_id},
    )
    gaps = (
        ()
        if complete
        else (
            gap(
                capability_id=capability_id,
                code='external-contract-review-incomplete',
                statement='external contract lacks complete source, applicability, facts or effects',
                evidence=(contract_id, ref.artifact_id),
                required_for=context.session.policy.objective_ids,
            ),
        )
    )
    return AdapterResult(
        capability_id=capability_id,
        status='ok' if complete else 'incomplete',
        artifacts=(ref,),
        claims=(
            claim(
                capability_id=capability_id,
                statement=f'external contract review completed for {review["subject"]}@{review["version"]}',
                evidence=(contract_id, ref.artifact_id),
                authority='derived',
            ),
        ),
        gaps=gaps,
    )


def _external_contract(context: CapabilityContext) -> AdapterResult:
    capability_id = 'evidence.external-contract'
    allowed = {
        'contract_kind',
        'subject',
        'version',
        'source',
        'applicability',
        'facts',
        'effects',
        'missing_effects',
        'extraction_mode',
    }
    unknown = sorted(set(context.parameters) - allowed)
    if unknown:
        raise CapabilityInputError(
            'external contract contains unknown fields: ' + ', '.join(unknown)
        )
    contract_kind = context.text('contract_kind')
    if contract_kind not in {'public-api', 'header-summary', 'manual-fact'}:
        raise CapabilityInputError(
            'contract_kind must be public-api, header-summary or manual-fact'
        )
    subject = context.text('subject')
    version = context.text('version')
    source = required_object(context, 'source')
    source_type = source.get('type')
    source_reference = source.get('reference')
    if source_type not in {'public-api', 'header', 'manual'}:
        raise CapabilityInputError(
            'external source type must be public-api, header or manual'
        )
    if not isinstance(source_reference, str) or not source_reference:
        raise CapabilityInputError('external source reference is required')
    applicability = required_object(context, 'applicability')
    target = applicability.get('target')
    if not isinstance(target, str) or not target:
        raise CapabilityInputError('external applicability target is required')
    extraction_mode = context.parameters.get('extraction_mode', 'manual')
    if extraction_mode not in {'manual', 'deterministic'}:
        raise CapabilityInputError(
            'extraction_mode must be manual or deterministic'
        )
    source_artifact_id = context.artifact_id('source_artifact', required=False)
    extraction_gaps: list[dict[str, object]] = []
    if extraction_mode == 'deterministic':
        if contract_kind == 'manual-fact':
            raise CapabilityInputError(
                'deterministic extraction cannot use manual-fact contracts'
            )
        if source_artifact_id is None:
            raise CapabilityInputError(
                'deterministic extraction requires source_artifact'
            )
        source_payload = load_payload(context, source_artifact_id)
        ast_payload = source_payload.get('ast')
        if not isinstance(ast_payload, dict):
            raise CapabilityInputError(
                'source_artifact must contain an AST payload'
            )
        unit = AstUnit.from_dict(ast_payload, project_root=context.project_root)
        facts, effects, extracted_missing, extraction_gaps = (
            extract_source_contract(
                unit,
                subject=subject,
                project_root=context.project_root,
            )
        )
        missing_effects = tuple(extracted_missing)
    else:
        facts = required_object(context, 'facts')
        effects = required_object(context, 'effects')
        raw_missing = context.parameters.get('missing_effects')
        if raw_missing is None:
            raise CapabilityInputError(
                'missing_effects must be explicitly provided, including when empty'
            )
        missing_effects = string_list(
            raw_missing, 'missing_effects', required=False
        )
    payload = {
        'schema_version': 1,
        'kind': 'external-contract',
        'provenance': 'external',
        'status': 'observed'
        if extraction_mode == 'deterministic' and not extraction_gaps and not missing_effects
        else 'unknown',
        'contract_kind': contract_kind,
        'subject': subject,
        'version': version,
        'source': {
            'type': source_type,
            'reference': source_reference,
            **(
                {
                    'artifact_id': source_artifact_id,
                    'sha256': context.artifacts.ref(
                        source_artifact_id
                    ).content_sha256,
                }
                if source_artifact_id is not None
                else {}
            ),
        },
        'applicability': applicability,
        'facts': facts,
        'effects': effects,
        'missing_effects': list(missing_effects),
        'extraction_mode': extraction_mode,
    }
    ref = context.draft_json(
        'external-contract',
        'external-contract-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=(source_artifact_id,) if source_artifact_id is not None else (),
        parameters={
            'contract_kind': contract_kind,
            'subject': subject,
            'version': version,
            'applicability_target': target,
            'extraction_mode': extraction_mode,
        },
    )
    gaps = tuple(
        gap(
            capability_id=capability_id,
            code=str(item.get('code') or 'external-contract-extraction-gap'),
            statement=str(
                item.get('message')
                or 'deterministic contract extraction is incomplete'
            ),
            evidence=(ref.artifact_id, source_artifact_id)
            if source_artifact_id is not None
            else (ref.artifact_id,),
            required_for=context.session.policy.objective_ids,
        )
        for item in extraction_gaps
    )
    if missing_effects:
        gaps = (
            *gaps,
            gap(
                capability_id=capability_id,
                code='external-contract-effects-missing',
                statement=(
                    'External contract does not declare all effects: '
                    + ', '.join(missing_effects)
                ),
                evidence=(ref.artifact_id,)
                + ((source_artifact_id,) if source_artifact_id else ()),
                required_for=context.session.policy.objective_ids,
            ),
        )
    if extraction_mode == 'manual':
        gaps = gaps + (
            gap(
                capability_id=capability_id,
                code='external-contract-authority-untrusted',
                statement=(
                    '手工提交的 external contract 只能作为 agent_assertion，'
                    '不能闭合依赖契约。'
                ),
                evidence=(ref.artifact_id,),
                required_for=context.session.policy.objective_ids,
            ),
        )
    return AdapterResult(
        capability_id=capability_id,
        status='incomplete',
        artifacts=(ref,),
        claims=(
            claim(
                capability_id=capability_id,
                statement=f'external contract supplied for {subject}@{version}',
                evidence=(ref.artifact_id,)
                + ((source_artifact_id,) if source_artifact_id else ()),
                authority=(
                    'observed'
                    if extraction_mode == 'deterministic'
                    else 'agent_assertion'
                ),
            ),
        ),
        gaps=gaps,
    )


def _evidence_conflict(context: CapabilityContext) -> AdapterResult:
    capability_id = 'evidence.conflict'
    source_artifacts = bound_ids(context, 'source_artifacts')
    if len(source_artifacts) < 2:
        raise CapabilityInputError(
            'evidence conflict needs at least two source artifacts'
        )
    source_claims = string_list(
        context.parameters.get('source_claims'),
        'source_claims',
        required=False,
    )
    unknown_claims = sorted(set(source_claims) - set(context.session.claim_ids))
    if unknown_claims:
        raise CapabilityInputError(
            'source_claims must reference claims in this session: '
            + ', '.join(unknown_claims)
        )
    conflict_type = context.text('conflict_type')
    domain = context.text('domain', default='generic')
    if domain not in {
        'generic',
        'integer-range',
        'loop',
        'memory',
        'launch',
        'dependency',
    }:
        raise CapabilityInputError('conflict domain is invalid')
    statement = context.text('statement')
    locations_value = context.parameters.get('locations', [])
    if not isinstance(locations_value, list) or not all(
        isinstance(item, dict) for item in locations_value
    ):
        raise CapabilityInputError('locations must be an object array')
    observations_value = context.parameters.get('observations', [])
    if not isinstance(observations_value, list) or not all(
        isinstance(item, dict) for item in observations_value
    ):
        raise CapabilityInputError('observations must be an object array')
    conflict = EvidenceConflict(
        conflict_id=content_id(
            'conflict',
            {
                'type': conflict_type,
                'domain': domain,
                'statement': statement,
                'source_artifacts': list(source_artifacts),
                'source_claims': list(source_claims),
                'locations': locations_value,
                'observations': observations_value,
            },
        ),
        conflict_type=conflict_type,
        statement=statement,
        source_artifacts=source_artifacts,
        domain=domain,
        source_claims=source_claims,
        locations=tuple(dict(item) for item in locations_value),
        observations=tuple(dict(item) for item in observations_value),
    )
    payload = conflict.to_dict()
    payload['sources'] = [
        artifact_reference(context, artifact_id)
        for artifact_id in source_artifacts
    ]
    ref = context.draft_json(
        'evidence-conflict',
        'evidence-conflict-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=source_artifacts,
        parameters={
            'conflict_type': conflict_type,
            'domain': domain,
            'source_claims': list(source_claims),
        },
    )
    conflict_gap = gap(
        capability_id=capability_id,
        code='evidence-conflict-unresolved',
        statement=statement,
        evidence=(ref.artifact_id, *source_artifacts, *source_claims),
        required_for=context.session.policy.objective_ids,
        recovery_obligations=(conflict_recovery(),),
    )
    return AdapterResult(
        capability_id=capability_id,
        status='incomplete',
        artifacts=(ref,),
        claims=(
            claim(
                capability_id=capability_id,
                statement=f'unresolved evidence conflict: {conflict_type}',
                evidence=(ref.artifact_id, *source_artifacts),
            ),
        ),
        gaps=(conflict_gap,),
    )


def _evidence_reconcile(context: CapabilityContext) -> AdapterResult:
    capability_id = 'evidence.reconcile'
    conflict_id = context.artifact_id('conflict_artifact')
    conflict_payload = load_payload(context, conflict_id)
    try:
        conflict = EvidenceConflict.from_dict(conflict_payload)
    except ContractError as error:
        raise ArtifactIntegrityError(
            f'conflict artifact is invalid: {conflict_id}'
        ) from error
    if conflict.resolution_state != 'unresolved':
        raise CapabilityInputError('conflict is already resolved')
    evidence_artifacts = bound_ids(context, 'evidence_artifacts')
    if not evidence_artifacts:
        raise CapabilityInputError(
            'reconciliation needs at least one evidence artifact'
        )
    resolution_state = context.text('resolution_state')
    if resolution_state not in {'resolved', 'dismissed'}:
        raise CapabilityInputError(
            'resolution_state must be resolved or dismissed'
        )
    statement = context.text('statement')
    reconciliation = EvidenceReconciliation(
        reconciliation_id=content_id(
            'reconciliation',
            {
                'conflict_artifact': conflict_id,
                'resolution_state': resolution_state,
                'statement': statement,
                'evidence_artifacts': list(evidence_artifacts),
            },
        ),
        conflict_artifact=conflict_id,
        resolution_state=resolution_state,
        statement=statement,
        evidence_artifacts=evidence_artifacts,
        domain=conflict.domain,
    )
    payload = reconciliation.to_dict()
    payload['conflict'] = artifact_reference(context, conflict_id)
    payload['evidence'] = [
        artifact_reference(context, artifact_id)
        for artifact_id in evidence_artifacts
    ]
    ref = context.draft_json(
        'evidence-reconciliation',
        'evidence-reconciliation-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=(conflict_id, *evidence_artifacts),
        parameters={
            'conflict_artifact': conflict_id,
            'resolution_state': resolution_state,
            'domain': conflict.domain,
        },
    )
    return AdapterResult(
        capability_id=capability_id,
        status='ok',
        artifacts=(ref,),
        claims=(
            claim(
                capability_id=capability_id,
                statement=f'evidence conflict is {resolution_state}',
                evidence=(ref.artifact_id, conflict_id, *evidence_artifacts),
            ),
        ),
    )


def _evidence_review(context: CapabilityContext) -> AdapterResult:
    capability_id = 'evidence.review'
    reviewed_artifacts = bound_ids(context, 'reviewed_artifacts')
    if not reviewed_artifacts:
        raise CapabilityInputError('review needs at least one artifact')
    reviewer_id = context.text('reviewer_id')
    statement = context.text('statement')
    disposition = context.text('disposition', default='noted')
    if disposition not in {'affirmed', 'questioned', 'noted'}:
        raise CapabilityInputError(
            'disposition must be affirmed, questioned or noted'
        )
    questions = string_list(
        context.parameters.get('questions'),
        'questions',
        required=False,
    )
    payload = {
        'schema_version': 1,
        'reviewer_id': reviewer_id,
        'disposition': disposition,
        'statement': statement,
        'questions': list(questions),
        'reviewed': [
            artifact_reference(context, artifact_id)
            for artifact_id in reviewed_artifacts
        ],
    }
    ref = context.draft_json(
        'evidence-review',
        'evidence-review-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=reviewed_artifacts,
        parameters={
            'reviewer_id': reviewer_id,
            'disposition': disposition,
        },
    )
    return AdapterResult(
        capability_id=capability_id,
        status='ok',
        artifacts=(ref,),
        claims=(
            claim(
                capability_id=capability_id,
                statement=f'optional evidence review is {disposition}',
                evidence=(ref.artifact_id, *reviewed_artifacts),
            ),
        ),
    )


def register_evidence_capabilities(registry: Any) -> None:
    """Register evidence and external-contract capabilities."""
    from .capabilities import (
        CapabilityDescriptor,
        CapabilityInputSpec,
        CapabilityOutputSpec,
        CapabilityParameterSpec,
    )

    registry.register(
        CapabilityDescriptor(
            capability_id='evidence.external-contract',
            version='1',
            description='Record an explicitly supplied external API contract',
            inputs=(
                CapabilityInputSpec(
                    'source_artifact',
                    ('ast',),
                    ('generic-ast-manifest-v1',),
                    cardinality='optional',
                    required=False,
                ),
            ),
            produces=('external-contract',),
            outputs=(
                CapabilityOutputSpec(
                    'external-contract', ('external-contract-v1',)
                ),
            ),
            effects=('accept-external-evidence',),
            parameter_specs=(
                CapabilityParameterSpec('contract_kind', 'string'),
                CapabilityParameterSpec('subject', 'string'),
                CapabilityParameterSpec('version', 'string'),
                CapabilityParameterSpec('source', 'object'),
                CapabilityParameterSpec('applicability', 'object'),
                CapabilityParameterSpec(
                    'facts', 'object_or_null', required=False, default=None
                ),
                CapabilityParameterSpec(
                    'effects', 'object_or_null', required=False, default=None
                ),
                CapabilityParameterSpec(
                    'missing_effects',
                    'array_or_null',
                    required=False,
                    default=None,
                ),
                CapabilityParameterSpec(
                    'extraction_mode',
                    'string',
                    required=False,
                    default='manual',
                ),
            ),
            failure_modes=('blocked', 'incomplete', 'recoverable'),
        ),
        _external_contract,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='evidence.external-contract-review',
            version='1',
            description='Promote a complete external contract to derived authority',
            consumes=('external-contract',),
            produces=('external-contract-review',),
            inputs=(
                CapabilityInputSpec(
                    'contract_artifact',
                    ('external-contract',),
                    ('external-contract-v1',),
                ),
            ),
            outputs=(
                CapabilityOutputSpec(
                    'external-contract-review',
                    ('external-contract-review-v1',),
                ),
            ),
            failure_modes=('blocked', 'incomplete', 'recoverable'),
        ),
        _external_contract_review,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='evidence.conflict',
            version='1',
            description='Record immutable conflicting evidence without overwriting sources',
            produces=('evidence-conflict',),
            inputs=(
                CapabilityInputSpec('source_artifacts', cardinality='many'),
            ),
            outputs=(
                CapabilityOutputSpec(
                    'evidence-conflict', ('evidence-conflict-v1',)
                ),
            ),
            failure_modes=('incomplete', 'blocked', 'recoverable'),
        ),
        _evidence_conflict,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='evidence.reconcile',
            version='1',
            description='Append a resolution record for one evidence conflict',
            produces=('evidence-reconciliation',),
            inputs=(
                CapabilityInputSpec(
                    'conflict_artifact',
                    ('evidence-conflict',),
                    ('evidence-conflict-v1',),
                ),
                CapabilityInputSpec('evidence_artifacts', cardinality='many'),
            ),
            outputs=(
                CapabilityOutputSpec(
                    'evidence-reconciliation',
                    ('evidence-reconciliation-v1',),
                ),
            ),
            failure_modes=('blocked', 'recoverable'),
        ),
        _evidence_reconcile,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='evidence.review',
            version='1',
            description='Append optional review evidence for selected artifacts',
            produces=('evidence-review',),
            inputs=(
                CapabilityInputSpec('reviewed_artifacts', cardinality='many'),
            ),
            outputs=(
                CapabilityOutputSpec(
                    'evidence-review', ('evidence-review-v1',)
                ),
            ),
            failure_modes=('blocked', 'recoverable'),
        ),
        _evidence_review,
    )
