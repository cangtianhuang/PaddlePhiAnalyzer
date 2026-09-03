from paddle_phi_analyzer.modeling.dependency_closure import (
    summarize_dependency_closure,
)


def _source(
    function, evidence_id, *, boundary='internal', status='observed', nested=()
):
    return {
        'function': function,
        'evidence_id': evidence_id,
        'boundary': boundary,
        'status': status,
        'effects': {'nested_targets': list(nested)},
    }


def _dependency(target, evidence_id):
    return {
        'target': target,
        'resolved': True,
        'contract_status': 'observed',
        'contract_evidence_ids': [evidence_id],
        'locations': [],
    }


def test_closure_expands_internal_node_to_external_boundary():
    result = summarize_dependency_closure(
        [_dependency('internal_call', 'internal-evidence')],
        [
            _source(
                'internal_call',
                'internal-evidence',
                nested=('public_api',),
            ),
            _source('public_api', 'external-evidence', boundary='external'),
        ],
    )

    assert result['status'] == 'observed'
    assert result['summary']['node_count'] == 2
    assert result['external_boundaries'][0]['target'] == 'public_api'
    assert not result['gaps']


def test_missing_transitive_model_and_cycle_remain_gaps():
    missing = summarize_dependency_closure(
        [_dependency('root', 'root-evidence')],
        [_source('root', 'root-evidence', nested=('missing',))],
    )
    assert missing['status'] == 'unknown'
    assert any(
        gap['code'] == 'dependency-nested-model-missing'
        for gap in missing['gaps']
    )

    cycle = summarize_dependency_closure(
        [_dependency('first', 'first-evidence')],
        [
            _source('first', 'first-evidence', nested=('second',)),
            _source('second', 'second-evidence', nested=('first',)),
        ],
    )
    assert any(gap['code'] == 'dependency-cycle' for gap in cycle['gaps'])


def test_internal_closure_matches_constructor_aliases():
    result = summarize_dependency_closure(
        [_dependency('construct:phi::DenseTensor', 'constructor-evidence')],
        [
            _source(
                'phi::DenseTensor::DenseTensor',
                'constructor-evidence',
            )
        ],
    )

    assert result['status'] == 'observed'
    assert result['nodes'][0]['target'] == 'construct:phi::DenseTensor'
    assert not result['gaps']
