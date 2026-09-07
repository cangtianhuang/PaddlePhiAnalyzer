import json

from paddle_phi_analyzer.modeling.contracts import (
    build_contract_index,
    load_contract_index,
)


def _model(function='foo', *, gaps=None, resolution='modeled'):
    return {
        'resolution': resolution,
        'candidate': {'function': function},
        'functions': [{'function': function, 'model_id': 'model-1'}],
        'gaps': [] if gaps is None else gaps,
        'parse': {'status': 'parsed'},
    }


def test_contract_index_requires_complete_model_and_normalizes_constructor():
    index = build_contract_index(
        [
            (None, _model('std::ifstream::<constructor>')),
            (None, _model('broken', gaps=[{'code': 'missing'}])),
        ]
    )

    assert index.bind('construct:std::ifstream').status == 'observed'
    assert index.bind('broken').status == 'unknown'
    assert index.bind('missing').status == 'unknown'


def test_contract_index_loads_only_project_local_records(tmp_path):
    record = tmp_path / 'model.json'
    record.write_text(json.dumps(_model('foo')), encoding='utf-8')

    index = load_contract_index((record,), project_root=tmp_path)

    binding = index.bind('foo')
    assert binding.status == 'observed'
    assert binding.evidence_ids
    assert index.sources[0]['source'] == 'model.json'


def test_contract_index_requires_transitive_nested_models():
    parent = _model('parent')
    parent['functions'][0]['new_dependency_candidates'] = [
        {'function': 'child'}
    ]
    child = _model('child', gaps=[{'code': 'unmodeled'}])
    index = build_contract_index([(None, parent), (None, child)])

    assert index.bind('parent').status == 'unknown'
    assert index.bind('child').status == 'unknown'


def test_contract_index_accepts_function_model_artifact_identity():
    model = {
        'kind': 'function-model',
        'target': {'qualified_name': 'foo'},
        'signature': {'name': 'foo'},
        'status': 'observed',
        'gaps': [],
        'direct_calls': [],
        'effects': {'direct_call_count': 0},
    }
    index = build_contract_index(
        [(None, {**model, '__artifact_id': 'artifact-function-model'})]
    )

    binding = index.bind('foo')
    assert binding.status == 'observed'
    assert binding.evidence_ids == ('artifact-function-model',)


def test_contract_index_accepts_derived_external_review():
    review = {
        'kind': 'external-contract-review',
        'authority': 'derived',
        'status': 'derived',
        'subject': 'library::lookup',
        'applicability': {'target': 'Kernel'},
        'facts': {'return_type': 'void'},
        'effects': {'memory': 'read-only'},
        'missing_effects': [],
    }
    index = build_contract_index(
        [(None, {**review, '__artifact_id': 'artifact-review'})]
    )

    binding = index.bind('library::lookup')
    assert binding.status == 'observed'
    assert binding.evidence_ids == ('artifact-review',)


def test_contract_index_keeps_review_with_missing_effects_untrusted():
    review = {
        'kind': 'external-contract-review',
        'authority': 'derived',
        'status': 'derived',
        'subject': 'library::lookup',
        'applicability': {'target': 'Kernel'},
        'facts': {'return_type': 'void'},
        'effects': {'memory': 'read-only'},
        'missing_effects': [
            'memory-effects',
            'synchronization-effects',
            'exception-effects',
        ],
    }
    index = build_contract_index(
        [(None, {**review, '__artifact_id': 'artifact-review'})]
    )

    binding = index.bind('library::lookup')
    assert binding.status == 'unknown'
