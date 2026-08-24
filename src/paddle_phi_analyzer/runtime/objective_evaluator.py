"""Pure evaluators for declarative analysis objective obligations."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from ..analysis.evidence_coverage import (
    gap_ids_from_records,
    project_evidence_provenance,
    project_proof_evidence,
)
from .contract_primitives import content_id
from .objectives import ObjectiveBinding, ObjectiveContract


@dataclass(frozen=True)
class ObjectiveEvaluationContext:
    semantic: Mapping[str, object]
    contracts: Mapping[str, object]
    paths: Mapping[str, object]
    semantic_ref: Mapping[str, object]
    contracts_ref: Mapping[str, object]
    paths_ref: Mapping[str, object]


@dataclass(frozen=True)
class RuleEvaluation:
    satisfied: bool
    reason: str
    evidence: tuple[str, ...]
    gap_ids: tuple[str, ...] = ()


RuleEvaluator = Callable[[ObjectiveEvaluationContext], RuleEvaluation]


def _reference_id(reference: Mapping[str, object]) -> str:
    """Read the stable ID from any stage-specific artifact reference."""
    for key in ('artifact_id', 'contract_id', 'path_id', 'proof_id'):
        value = reference.get(key)
        if isinstance(value, str) and value:
            return value
    return ''


def _semantic_complete(context: ObjectiveEvaluationContext) -> RuleEvaluation:
    semantic = context.semantic
    model = semantic.get('kernel_model')
    if (
        not isinstance(model, dict)
        and semantic.get('analysis_format')
        == 'generic-kernel-semantic-model-v1'
    ):
        model = semantic
    complete = (
        isinstance(semantic.get('coverage'), dict)
        and semantic['coverage'].get('complete') is True
        and isinstance(model, dict)
        and isinstance(model.get('coverage'), dict)
        and model['coverage'].get('complete') is True
        and not semantic.get('gaps')
        and not model.get('gaps')
    )
    gaps = tuple(gap_ids_from_records(semantic))
    return RuleEvaluation(
        complete,
        'semantic artifact and kernel model must be complete without gaps',
        (str(context.semantic_ref.get('artifact_id', '')),),
        gaps,
    )


def _contracts_observed(context: ObjectiveEvaluationContext) -> RuleEvaluation:
    contracts = context.contracts.get('contracts')
    gaps = context.contracts.get('gaps')
    satisfied = (
        context.contracts.get('readiness') == 'complete'
        and isinstance(contracts, list)
        and all(
            isinstance(item, dict) and item.get('status') == 'observed'
            for item in contracts
        )
        and isinstance(gaps, list)
        and not gaps
    )
    return RuleEvaluation(
        satisfied,
        'all boundary contracts must be observed without contract gaps',
        (_reference_id(context.contracts_ref),),
        tuple(gap_ids_from_records(context.contracts)),
    )


def _paths_covered(context: ObjectiveEvaluationContext) -> RuleEvaluation:
    paths = context.paths.get('paths')
    coverage = context.paths.get('coverage')
    satisfied = (
        context.paths.get('readiness') == 'complete'
        and isinstance(paths, list)
        and bool(paths)
        and isinstance(coverage, dict)
        and coverage.get('complete') is True
        and any(
            isinstance(item, dict) and item.get('solver_result') == 'sat'
            for item in paths
        )
        and all(
            isinstance(item, dict)
            and (
                (
                    item.get('solver_result') == 'sat'
                    and item.get('safety') == 'unknown'
                )
                or (
                    item.get('solver_result') == 'unsat'
                    and item.get('safety') == 'infeasible'
                )
            )
            and not item.get('blocker_ids')
            for item in paths
        )
        and not context.paths.get('gaps')
    )
    return RuleEvaluation(
        satisfied,
        'all finite symbolic paths must be covered and satisfiable',
        (_reference_id(context.paths_ref),),
        tuple(gap_ids_from_records(context.paths)),
    )


RULE_EVALUATORS: dict[str, RuleEvaluator] = {
    'semantic-complete': _semantic_complete,
    'boundary-contracts-observed': _contracts_observed,
    'symbolic-paths-covered': _paths_covered,
}


def evaluate_objectives(
    objectives: Sequence[tuple[ObjectiveContract, ObjectiveBinding]],
    context: ObjectiveEvaluationContext,
) -> dict[str, object]:
    """Evaluate objectives without inferring facts from target names or code."""
    obligations: list[dict[str, object]] = []
    blockers: list[dict[str, object]] = []
    objective_bindings: list[dict[str, object]] = []
    all_gap_ids = set(
        gap_ids_from_records(context.semantic, context.contracts, context.paths)
    )
    for contract, binding in objectives:
        objective_bindings.append(binding.to_dict())
        for declaration in contract.obligations:
            namespaced_id = (
                f'{contract.objective_id}:{declaration.obligation_id}'
            )
            evaluator = RULE_EVALUATORS.get(declaration.rule_id)
            if evaluator is None:
                gap_id = content_id(
                    'gap',
                    {
                        'code': 'objective-rule-unsupported',
                        'objective_id': contract.objective_id,
                        'obligation_id': declaration.obligation_id,
                        'rule_id': declaration.rule_id,
                    },
                )
                evaluation = RuleEvaluation(
                    False,
                    f'unsupported objective rule: {declaration.rule_id}',
                    (),
                    (gap_id,),
                )
                blocker = {
                    'code': 'objective-rule-unsupported',
                    'message': evaluation.reason,
                    'objective_id': contract.objective_id,
                    'obligation_id': declaration.obligation_id,
                    'rule_id': declaration.rule_id,
                    'gap_ids': [gap_id],
                }
                blockers.append(blocker)
                all_gap_ids.add(gap_id)
            else:
                evaluation = evaluator(context)
                if not evaluation.satisfied:
                    blockers.append(
                        {
                            'code': 'objective-obligation-blocked',
                            'message': evaluation.reason,
                            'objective_id': contract.objective_id,
                            'obligation_id': declaration.obligation_id,
                            'rule_id': declaration.rule_id,
                            'gap_ids': list(evaluation.gap_ids),
                        }
                    )
                all_gap_ids.update(evaluation.gap_ids)
            obligations.append(
                {
                    'id': namespaced_id,
                    'objective_id': contract.objective_id,
                    'obligation_id': declaration.obligation_id,
                    'rule_id': declaration.rule_id,
                    'required_evidence': [
                        {'kind': kind, 'schema': schema}
                        for kind, schema in declaration.required_evidence
                    ],
                    'status': 'satisfied'
                    if evaluation.satisfied
                    else 'blocked',
                    'reason': evaluation.reason,
                    'evidence': list(evaluation.evidence),
                    **(
                        {'gap_ids': list(evaluation.gap_ids)}
                        if evaluation.gap_ids
                        else {}
                    ),
                }
            )
    eligible = not blockers
    result = 'supported_static' if eligible else 'unknown'
    evidence_projection = project_proof_evidence(
        result=result,
        obligations=obligations,
        blockers=blockers,
        gap_ids=sorted(all_gap_ids),
    )
    provenance = project_evidence_provenance(
        (
            (
                'semantic',
                context.semantic_ref,
                context.semantic_ref.get('artifact_id'),
            ),
            (
                'contracts',
                context.contracts_ref,
                _reference_id(context.contracts_ref),
            ),
            ('paths', context.paths_ref, _reference_id(context.paths_ref)),
        )
    )
    return {
        'format': 'proof-v2',
        'eligible': eligible,
        'result': result,
        'scope': 'objective-contracts',
        'objective_bindings': objective_bindings,
        'objective_ids': [contract.objective_id for contract, _ in objectives],
        'obligations': obligations,
        'blockers': blockers,
        **evidence_projection,
        'evidence_provenance': provenance,
        'reason': (
            'all declared objective obligations are closed'
            if eligible
            else f'{len(blockers)} objective obligations remain unresolved'
        ),
    }
