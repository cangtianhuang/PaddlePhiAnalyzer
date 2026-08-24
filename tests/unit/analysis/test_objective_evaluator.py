from paddle_phi_analyzer.runtime.objective_evaluator import (
    ObjectiveEvaluationContext,
    evaluate_objectives,
)
from paddle_phi_analyzer.runtime.objectives import (
    ObjectiveBinding,
    ObjectiveContract,
    ObjectiveObligation,
)


def _binding(objective_id: str) -> ObjectiveBinding:
    return ObjectiveBinding(
        objective_id=objective_id,
        version='1',
        path=f'configs/{objective_id}.json',
        sha256='a' * 64,
        artifact_id=f'artifact-{objective_id}',
        artifact_sha256='b' * 64,
    )


def _context() -> ObjectiveEvaluationContext:
    return ObjectiveEvaluationContext(
        semantic={
            'coverage': {'complete': True},
            'kernel_model': {'coverage': {'complete': True}, 'gaps': []},
            'gaps': [],
        },
        contracts={
            'readiness': 'complete',
            'contracts': [{'status': 'observed'}],
            'gaps': [],
        },
        paths={
            'readiness': 'complete',
            'coverage': {'complete': True},
            'paths': [
                {'solver_result': 'sat', 'safety': 'unknown'},
            ],
            'gaps': [],
        },
        semantic_ref={'artifact_id': 'semantic', 'sha256': 'c' * 64},
        contracts_ref={'artifact_id': 'contracts', 'sha256': 'd' * 64},
        paths_ref={'artifact_id': 'paths', 'sha256': 'e' * 64},
    )


def test_objective_evaluation_namespaces_multiple_obligations():
    objective = ObjectiveContract(
        objective_id='memory-safety',
        version='1',
        description='fixture',
        applicability={},
        obligations=(
            ObjectiveObligation(
                'semantic',
                'semantic complete',
                'semantic-complete',
                (('semantic', 'semantic-v1'),),
            ),
            ObjectiveObligation(
                'paths',
                'paths covered',
                'symbolic-paths-covered',
                (('paths', 'paths-v1'),),
            ),
        ),
        allowed_results=('SUPPORTED_STATIC', 'UNKNOWN'),
    )

    result = evaluate_objectives(
        ((objective, _binding('memory-safety')),), _context()
    )

    assert result['result'] == 'supported_static'
    assert [item['id'] for item in result['obligations']] == [
        'memory-safety:semantic',
        'memory-safety:paths',
    ]
    assert result['obligations'][1]['evidence'] == ['paths']


def test_unknown_rule_produces_structured_unknown_blocker():
    objective = ObjectiveContract(
        objective_id='future-objective',
        version='1',
        description='fixture',
        applicability={},
        obligations=(
            ObjectiveObligation(
                'future',
                'future rule',
                'future-rule-v9',
                (('semantic', 'semantic-v1'),),
            ),
        ),
        allowed_results=('UNKNOWN',),
    )

    result = evaluate_objectives(
        ((objective, _binding('future-objective')),), _context()
    )

    assert result['result'] == 'unknown'
    assert result['blockers'][0]['code'] == 'objective-rule-unsupported'
    assert result['obligations'][0]['id'] == 'future-objective:future'
    assert result['obligations'][0]['status'] == 'blocked'
