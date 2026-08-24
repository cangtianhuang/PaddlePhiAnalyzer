"""Acceptance capability adapter for proof and evidence reconciliation."""

from __future__ import annotations

from typing import Any

from .. import __version__
from ..analysis.evidence_coverage import (
    EvidenceProjectionError,
    extend_proof_evidence,
    project_evidence_provenance,
    validate_proof_evidence,
)
from ..canonical_io import sha256_file
from .adapter_support import (
    artifact_reference,
    bound_ids,
    claim,
    conflict_recovery,
    gap,
    load_payload,
    proof_recovery,
)
from .artifacts import ArtifactIntegrityError
from .capability_api import CapabilityContext, CapabilityInputError
from .capability_contracts import AdapterResult
from .contract_primitives import ContractError
from .evidence_contracts import (
    EvidenceConflict,
    EvidenceReconciliation,
    RecoveryObligation,
)
from .objectives import ObjectiveError, parse_objective_contract

_TOOL_VERSION = __version__


def _acceptance(context: CapabilityContext) -> AdapterResult:
    capability_id = 'analysis.acceptance'
    proof_id = context.artifact_id('proof_artifact')
    report_id = context.artifact_id('report_artifact', required=False)
    if report_id is not None and (
        not isinstance(report_id, str) or not report_id
    ):
        raise CapabilityInputError('report_artifact must be a non-empty string')
    conflict_ids = bound_ids(context, 'conflict_artifacts')
    reconciliation_ids = bound_ids(context, 'reconciliation_artifacts')
    proof_payload = load_payload(context, proof_id)
    proof_ref = context.artifacts.ref(proof_id)
    objective_artifact_ids: tuple[str, ...] = ()
    if proof_payload.get('format') == 'proof-v2':
        expected_bindings = tuple(
            item.to_dict() for item in context.session.policy.objective_bindings
        )
        actual_bindings = proof_payload.get('objective_bindings')
        if actual_bindings != list(expected_bindings):
            raise ArtifactIntegrityError(
                'proof objective bindings do not match session policy'
            )
        objective_artifact_ids = tuple(
            item.artifact_id
            for item in context.session.policy.objective_bindings
        )
        if not set(objective_artifact_ids).issubset(proof_ref.inputs):
            raise ArtifactIntegrityError(
                'proof objective bindings are missing from artifact lineage'
            )
        for binding in context.session.policy.objective_bindings:
            try:
                objective_path = (context.project_root / binding.path).resolve()
                if not objective_path.is_relative_to(
                    context.project_root.resolve()
                ):
                    raise ObjectiveError(
                        f'objective source path is outside project: {binding.objective_id}'
                    )
                if sha256_file(objective_path) != binding.sha256:
                    raise ObjectiveError(
                        f'objective source hash differs: {binding.objective_id}'
                    )
                loaded = context.artifacts.load(binding.artifact_id)
                payload = loaded['payload']
                if (
                    not isinstance(payload, dict)
                    or payload.get('objective_id') != binding.objective_id
                    or payload.get('version') != binding.version
                    or context.artifacts.ref(binding.artifact_id).content_sha256
                    != binding.artifact_sha256
                ):
                    raise ObjectiveError(
                        f'objective artifact does not match binding: {binding.objective_id}'
                    )
                parse_objective_contract(payload)
            except (
                ObjectiveError,
                ArtifactIntegrityError,
                ValueError,
            ) as error:
                raise ArtifactIntegrityError(str(error)) from error
    proof_binding_ids: list[str] = []
    for field in ('semantic', 'contracts', 'paths'):
        reference = proof_payload.get(field)
        if not isinstance(reference, dict):
            raise CapabilityInputError(
                f'generic proof artifact lacks {field} binding'
            )
        binding_id = reference.get('artifact_id')
        if not isinstance(binding_id, str) or not binding_id:
            raise CapabilityInputError(
                f'generic proof {field} binding is invalid'
            )
        binding_ref = context.artifacts.ref(binding_id)
        if (
            reference.get('kind') != 'artifact'
            or reference.get('sha256') != binding_ref.content_sha256
        ):
            raise ArtifactIntegrityError(
                f'generic proof {field} binding does not match artifact'
            )
        proof_binding_ids.append(binding_id)
    if not set(proof_binding_ids).issubset(proof_ref.inputs):
        raise ArtifactIntegrityError(
            'generic proof bindings are missing from artifact lineage'
        )
    result = proof_payload.get('result')
    blockers = proof_payload.get('blockers')
    obligations = proof_payload.get('obligations')
    if result not in {
        'bug',
        'clean_reject',
        'supported_static',
        'unknown',
    }:
        raise CapabilityInputError(
            'generic proof result must be bug, clean_reject, '
            'supported_static or unknown'
        )
    if (
        result == 'supported_static'
        and proof_payload.get('eligible') is not True
    ):
        raise ArtifactIntegrityError(
            'generic proof result is supported_static but eligible is false'
        )
    if (result == 'unknown' and proof_payload.get('eligible') is True) or (
        result in {'bug', 'clean_reject'}
        and proof_payload.get('eligible') is not True
    ):
        raise ArtifactIntegrityError(
            'generic proof result and eligible flag do not match'
        )
    if not isinstance(blockers, list) or not all(
        isinstance(item, dict) for item in blockers
    ):
        raise CapabilityInputError('generic proof blockers must be objects')
    if not isinstance(obligations, list) or not all(
        isinstance(item, dict) for item in obligations
    ):
        raise CapabilityInputError('generic proof obligations must be objects')
    if proof_payload.get('format') == 'proof-v2':
        expected_obligation_ids = {
            f'{objective.objective_id}:{obligation.obligation_id}'
            for binding in context.session.policy.objective_bindings
            for objective in (
                parse_objective_contract(
                    context.artifacts.load(binding.artifact_id)['payload']
                ),
            )
            for obligation in objective.obligations
        }
        actual_obligation_ids = {
            item.get('id') for item in obligations if isinstance(item, dict)
        }
        if actual_obligation_ids != expected_obligation_ids:
            raise ArtifactIntegrityError(
                'proof obligation coverage does not match objective policy'
            )
    try:
        proof_projection = validate_proof_evidence(proof_payload)
    except EvidenceProjectionError as error:
        raise ArtifactIntegrityError(str(error)) from error
    proof_gap_ids = proof_projection['gap_ids']
    proof_provenance = proof_projection.get('evidence_provenance')
    if not isinstance(proof_provenance, list):
        proof_provenance = project_evidence_provenance(
            (
                (
                    'semantic',
                    proof_payload.get('semantic'),
                    proof_binding_ids[0],
                ),
                (
                    'contracts',
                    proof_payload.get('contracts'),
                    proof_binding_ids[1],
                ),
                ('paths', proof_payload.get('paths'), proof_binding_ids[2]),
            )
        )
    proof_report_provenance = [
        *proof_provenance,
        *project_evidence_provenance(
            (
                (
                    'proof',
                    {
                        'artifact_id': proof_id,
                        'sha256': proof_ref.content_sha256,
                    },
                    proof_id,
                ),
            )
        ),
    ]
    report_payload: dict[str, object] | None = None
    inputs = [
        proof_id,
        *objective_artifact_ids,
        *conflict_ids,
        *reconciliation_ids,
    ]
    report_ref_payload: dict[str, object] | None = None
    if isinstance(report_id, str):
        report_payload = load_payload(context, report_id)
        report_inputs = report_payload.get('inputs')
        proof_input = (
            report_inputs.get('proof')
            if isinstance(report_inputs, dict)
            else None
        )
        if (
            not isinstance(proof_input, dict)
            or proof_input.get('artifact_id') != proof_id
        ):
            raise CapabilityInputError(
                f'report artifact binding does not match {proof_id}'
            )
        report_record = report_payload.get('report')
        if (
            not isinstance(report_record, dict)
            or report_record.get('result') != result
        ):
            raise ArtifactIntegrityError(
                'report result does not match generic proof result'
            )
        optional_provenance: list[dict[str, object]] = []
        report_artifacts = report_record.get('artifacts', {})
        if not isinstance(report_artifacts, dict):
            raise ArtifactIntegrityError('report artifacts must be an object')
        for field, role, allowed_kinds in (
            ('function_models', 'function-model', {'function-model'}),
            (
                'dependency_closures',
                'dependency-closure',
                {'dependency-closure'},
            ),
            (
                'contract_evidence',
                'contract-evidence',
                {'external-contract', 'external-contract-review'},
            ),
        ):
            references = report_artifacts.get(field, [])
            if not isinstance(references, list):
                raise ArtifactIntegrityError(
                    f'report artifact references must be a list: {field}'
                )
            for reference in references:
                if not isinstance(reference, dict):
                    raise ArtifactIntegrityError(
                        f'report artifact reference must be an object: {field}'
                    )
                artifact_id = reference.get('artifact_id')
                sha256 = reference.get('sha256')
                if not isinstance(artifact_id, str) or not isinstance(
                    sha256, str
                ):
                    raise ArtifactIntegrityError(
                        f'report artifact reference is invalid: {field}'
                    )
                actual_ref = context.artifacts.ref(artifact_id)
                if actual_ref.content_sha256 != sha256:
                    raise ArtifactIntegrityError(
                        f'report artifact reference hash mismatch: {artifact_id}'
                    )
                if actual_ref.kind not in allowed_kinds:
                    raise ArtifactIntegrityError(
                        f'report artifact kind mismatch: {artifact_id}'
                    )
                optional_provenance.extend(
                    project_evidence_provenance(
                        (
                            (
                                role,
                                {'artifact_id': artifact_id, 'sha256': sha256},
                                artifact_id,
                            ),
                        )
                    )
                )
            input_references = report_inputs.get(field, [])
            if input_references != references:
                raise ArtifactIntegrityError(
                    f'report inputs do not match artifact references: {field}'
                )
        if (
            report_record.get('gap_ids') != proof_gap_ids
            or report_record.get('obligation_coverage')
            != proof_projection['obligation_coverage']
            or report_record.get('unknown_classification')
            != proof_projection['unknown_classification']
            or report_record.get('recovery_recommendations')
            != proof_projection['recovery_recommendations']
            or report_record.get('evidence_provenance')
            != [*proof_report_provenance, *optional_provenance]
        ):
            raise ArtifactIntegrityError(
                'report coverage does not match generic proof coverage'
            )
        report_ref = context.artifacts.ref(report_id)
        optional_ids = {
            reference.get('artifact_id')
            for field in (
                'function_models',
                'dependency_closures',
                'contract_evidence',
            )
            for reference in report_artifacts.get(field, [])
            if isinstance(reference, dict)
        }
        if not optional_ids.issubset(report_ref.inputs):
            raise ArtifactIntegrityError(
                'report optional evidence is missing from artifact lineage'
            )
        report_ref_payload = {
            'kind': 'artifact',
            'artifact_id': report_id,
            'sha256': report_ref.content_sha256,
        }
        inputs.append(report_id)
    formal_result = {
        'bug': 'BUG',
        'clean_reject': 'CLEAN_REJECT',
        'supported_static': 'SUPPORTED_STATIC',
        'unknown': 'UNKNOWN',
    }[result]
    if proof_payload.get('format') == 'proof-v2':
        allowed_sets = [
            set(
                parse_objective_contract(
                    context.artifacts.load(binding.artifact_id)['payload']
                ).allowed_results
            )
            for binding in context.session.policy.objective_bindings
        ]
        allowed_results = set.intersection(*allowed_sets)
        if formal_result not in allowed_results:
            raise ArtifactIntegrityError(
                f'acceptance result is not allowed by objective policy: {formal_result}'
            )
    conflicts: dict[str, EvidenceConflict] = {}
    for conflict_id in conflict_ids:
        conflict_payload = load_payload(context, conflict_id)
        try:
            conflict = EvidenceConflict.from_dict(conflict_payload)
        except ContractError as error:
            raise ArtifactIntegrityError(
                f'conflict artifact is invalid: {conflict_id}'
            ) from error
        conflict_ref = context.artifacts.ref(conflict_id)
        if not set(conflict.source_artifacts).issubset(conflict_ref.inputs):
            raise ArtifactIntegrityError(
                f'conflict lineage is incomplete: {conflict_id}'
            )
        if conflict.resolution_state != 'unresolved':
            raise ArtifactIntegrityError(
                f'conflict artifact must remain unresolved: {conflict_id}'
            )
        conflicts[conflict_id] = conflict
    resolutions: dict[str, set[str]] = {}
    for reconciliation_id in reconciliation_ids:
        reconciliation_payload = load_payload(context, reconciliation_id)
        try:
            reconciliation = EvidenceReconciliation.from_dict(
                reconciliation_payload
            )
        except ContractError as error:
            raise ArtifactIntegrityError(
                f'reconciliation artifact is invalid: {reconciliation_id}'
            ) from error
        if reconciliation.conflict_artifact not in conflicts:
            raise CapabilityInputError(
                'reconciliation must reference a supplied conflict artifact'
            )
        reconciliation_ref = context.artifacts.ref(reconciliation_id)
        expected_inputs = {
            reconciliation.conflict_artifact,
            *reconciliation.evidence_artifacts,
        }
        if not expected_inputs.issubset(reconciliation_ref.inputs):
            raise ArtifactIntegrityError(
                f'reconciliation lineage is incomplete: {reconciliation_id}'
            )
        resolutions.setdefault(reconciliation.conflict_artifact, set()).add(
            reconciliation.resolution_state
        )
    if formal_result == 'SUPPORTED_STATIC' and blockers:
        raise ArtifactIntegrityError(
            'generic proof claims supported_static with blockers'
        )
    effective_blockers: list[dict[str, object]] = []
    for item in blockers:
        blocker = dict(item)
        code = str(blocker.get('code') or 'proof-obligation-blocked')
        if not isinstance(blocker.get('gap_ids'), list):
            blocker['gap_ids'] = list(proof_gap_ids)
        if not isinstance(blocker.get('recovery_obligations'), list):
            blocker['recovery_obligations'] = [proof_recovery(code).to_dict()]
        effective_blockers.append(blocker)
    conflict_blockers: list[dict[str, object]] = []
    for conflict_id, conflict in conflicts.items():
        states = resolutions.get(conflict_id, set())
        if len(states) > 1:
            conflict_blockers.append(
                {
                    'code': 'evidence-conflict-resolution-conflict',
                    'message': f'conflict has contradictory resolutions: {conflict_id}',
                    'gap_ids': [],
                    'recovery_obligations': [conflict_recovery().to_dict()],
                }
            )
        elif not states:
            conflict_blockers.append(
                {
                    'code': 'evidence-conflict-unresolved',
                    'message': conflict.statement,
                    'gap_ids': [],
                    'recovery_obligations': [conflict_recovery().to_dict()],
                }
            )
    effective_blockers.extend(conflict_blockers)
    if conflict_blockers and formal_result != 'UNKNOWN':
        formal_result = 'UNKNOWN'
    if formal_result == 'UNKNOWN' and not effective_blockers:
        effective_blockers.append(
            {
                'code': 'proof-result-unknown',
                'message': 'generic proof did not close all obligations',
                'gap_ids': list(proof_gap_ids),
                'recovery_obligations': [
                    proof_recovery('proof-result-unknown').to_dict()
                ],
            }
        )
    acceptance_projection = extend_proof_evidence(
        proof_projection,
        result=formal_result,
        blockers=effective_blockers,
    )
    evidence_provenance = [
        *project_evidence_provenance(
            (
                (
                    'proof',
                    {
                        'artifact_id': proof_id,
                        'sha256': proof_ref.content_sha256,
                    },
                    proof_id,
                ),
            )
        ),
        *proof_provenance,
    ]
    if isinstance(report_ref_payload, dict):
        evidence_provenance.extend(
            project_evidence_provenance(
                (('report', report_ref_payload, report_id),)
            )
        )
    for role, artifact_ids in (
        ('conflict', conflict_ids),
        ('reconciliation', reconciliation_ids),
    ):
        evidence_provenance.extend(
            project_evidence_provenance(
                (
                    role,
                    artifact_reference(context, artifact_id),
                    artifact_id,
                )
                for artifact_id in artifact_ids
            )
        )
    payload = {
        'schema_version': 1,
        'objective_ids': list(context.session.policy.objective_ids),
        'objective_bindings': [
            item.to_dict() for item in context.session.policy.objective_bindings
        ],
        'result': formal_result,
        'proof': {
            'kind': 'artifact',
            'artifact_id': proof_id,
            'sha256': proof_ref.content_sha256,
        },
        'report': report_ref_payload,
        'conflicts': [
            artifact_reference(context, artifact_id)
            for artifact_id in conflict_ids
        ],
        'reconciliations': [
            artifact_reference(context, artifact_id)
            for artifact_id in reconciliation_ids
        ],
        'obligations': obligations,
        'blockers': effective_blockers,
        **acceptance_projection,
        'evidence_provenance': evidence_provenance,
        'reason': (
            'all declared proof obligations are closed'
            if formal_result == 'SUPPORTED_STATIC'
            else f'{len(effective_blockers)} proof obligations remain unresolved'
        ),
    }
    ref = context.draft_json(
        'acceptance',
        'acceptance-gate-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=tuple(inputs),
        parameters={
            'proof_artifact': proof_id,
            'report_artifact': report_id,
            'conflict_artifacts': list(conflict_ids),
            'reconciliation_artifacts': list(reconciliation_ids),
            'objective_ids': list(context.session.policy.objective_ids),
        },
    )
    gaps = tuple(
        gap(
            capability_id=capability_id,
            code=str(item.get('code') or 'acceptance-blocker'),
            statement=str(
                item.get('message') or 'acceptance obligation is unresolved'
            ),
            identity=item.get('gap_ids') or item,
            evidence=(
                ref.artifact_id,
                proof_id,
                *conflict_ids,
                *reconciliation_ids,
            ),
            required_for=context.session.policy.objective_ids,
            recovery_obligations=tuple(
                RecoveryObligation.from_dict(value)
                for value in item.get('recovery_obligations', [])
                if isinstance(value, dict)
            ),
        )
        for item in effective_blockers
    )
    return AdapterResult(
        capability_id=capability_id,
        status='incomplete' if gaps else 'ok',
        artifacts=(ref,),
        claims=(
            claim(
                capability_id=capability_id,
                statement=f'acceptance result is {formal_result}',
                evidence=(
                    ref.artifact_id,
                    proof_id,
                    *conflict_ids,
                    *reconciliation_ids,
                ),
            ),
        ),
        gaps=gaps,
    )


def register_acceptance_capabilities(registry: Any) -> None:
    """Register the acceptance gate capability."""
    from .capabilities import (
        CapabilityDescriptor,
        CapabilityInputSpec,
        CapabilityOutputSpec,
    )

    registry.register(
        CapabilityDescriptor(
            capability_id='analysis.acceptance',
            version='1',
            description='Evaluate objective proof obligations without ordering assumptions',
            consumes=(
                'proof',
                'analysis-report',
                'evidence-conflict',
                'evidence-reconciliation',
            ),
            produces=('acceptance',),
            inputs=(
                CapabilityInputSpec(
                    'proof_artifact',
                    ('proof',),
                    ('proof-v1',),
                ),
                CapabilityInputSpec(
                    'report_artifact',
                    ('analysis-report',),
                    ('analysis-report-v1',),
                    cardinality='optional',
                    required=False,
                ),
                CapabilityInputSpec(
                    'conflict_artifacts',
                    ('evidence-conflict',),
                    ('evidence-conflict-v1',),
                    cardinality='many',
                    required=False,
                ),
                CapabilityInputSpec(
                    'reconciliation_artifacts',
                    ('evidence-reconciliation',),
                    ('evidence-reconciliation-v1',),
                    cardinality='many',
                    required=False,
                ),
            ),
            outputs=(
                CapabilityOutputSpec('acceptance', ('acceptance-gate-v1',)),
            ),
            acceptance_obligations=('boundary-safety-v1',),
            failure_modes=(
                'blocked',
                'incomplete',
                'recoverable',
                'integrity_error',
            ),
        ),
        _acceptance,
    )
