from json import loads
from pathlib import Path

from jsonschema import Draft202012Validator

from paddle_phi_analyzer.modeling.dependency_closure import (
    build_dependency_closure,
)
from paddle_phi_analyzer.modeling.dependency_names import dependency_name_keys

PROJECT_ROOT = Path(__file__).parents[3]


def test_dependency_name_keys_alias_constructors_members_and_suffixes():
    constructor = set(dependency_name_keys('construct:phi::DenseTensor'))
    model = set(dependency_name_keys('phi::DenseTensor::DenseTensor'))
    member = set(dependency_name_keys('member:phi::DenseTensor::Resize'))
    suffix = set(dependency_name_keys('DenseTensor::Resize'))
    qualified = set(dependency_name_keys('phi::DenseTensor::Resize'))

    assert constructor & model
    assert 'phi::DenseTensor' in constructor
    assert 'phi::DenseTensor' in model
    assert member & qualified
    assert suffix & qualified
    assert 'Resize' in suffix
    assert 'DenseTensor::Resize' in qualified
    assert 'size' in set(dependency_name_keys('First::size'))
    assert 'First::size' not in set(dependency_name_keys('Second::size'))


def _model(name, *, calls=(), status='observed'):
    return {
        'kind': 'function-model',
        'target': {
            'qualified_name': name,
            'signature': 'void ()',
            'dtype': None,
            'backend': None,
            'source_location': None,
        },
        'status': status,
        'gaps': [] if status == 'observed' else [{'code': 'fixture-gap'}],
        'direct_calls': [
            {
                'target': target,
                'resolved': resolved,
                'kind': 'CallExpr',
                'location': None,
            }
            for target, resolved in calls
        ],
    }


def test_dependency_closure_is_observed_only_when_all_models_close():
    root = _model('root', calls=(('child', True),))
    child = _model('child')

    closure = build_dependency_closure(
        ('artifact-root', root),
        (('artifact-root', root), ('artifact-child', child)),
    )

    assert closure['status'] == 'observed'
    assert closure['completeness']['complete'] is True
    assert {item['target'] for item in closure['nodes']} == {'child', 'root'}
    schema = loads(
        (
            PROJECT_ROOT
            / 'schemas/phi-boundary/analysis/dependency-closure-v1.schema.json'
        ).read_text(encoding='utf-8')
    )
    Draft202012Validator(schema).validate(closure)


def test_dependency_closure_keeps_missing_and_cycle_as_gaps():
    root = _model('root', calls=(('missing', True), ('root', True)))

    closure = build_dependency_closure(
        ('artifact-root', root), (('artifact-root', root),)
    )

    assert closure['status'] == 'unknown'
    codes = {item['code'] for item in closure['gaps']}
    assert 'dependency-model-missing' in codes
    assert 'dependency-cycle' in codes


def test_dependency_closure_keeps_conflicting_models_as_gap():
    root = _model('root', calls=(('child', True),))
    child_a = _model('child')
    child_b = {**_model('child'), 'signature': {'different': True}}

    closure = build_dependency_closure(
        ('artifact-root', root),
        (
            ('artifact-root', root),
            ('artifact-child-a', child_a),
            ('artifact-child-b', child_b),
        ),
    )

    assert closure['status'] == 'unknown'
    assert any(
        item['code'] == 'dependency-model-conflict' for item in closure['gaps']
    )


def test_dependency_closure_propagates_nested_model_gaps_and_signature():
    root = _model('root', calls=(('child', True),))
    child = _model('child', status='incomplete')
    child['target']['signature'] = 'void (int)'
    root['direct_calls'][0]['signature'] = 'void (int)'

    closure = build_dependency_closure(
        ('artifact-root', root),
        (('artifact-root', root), ('artifact-child', child)),
    )

    assert closure['status'] == 'unknown'
    assert any(
        item['code'] == 'dependency-model-incomplete'
        and item['target'] == 'child'
        for item in closure['gaps']
    )
    assert closure['edges'][0]['signature'] == 'void (int)'


def test_dependency_closure_accepts_trusted_external_contract_without_manual_upgrade():
    root = _model('root', calls=(('library::lookup', True),))
    contract = {
        'kind': 'external-contract-review',
        'authority': 'derived',
        'status': 'derived',
        'subject': 'library::lookup',
        'facts': {'return_type': 'void'},
        'effects': {'direct_calls': []},
        'missing_effects': [],
        'contract_artifact': 'artifact-source-contract',
    }
    source_contract = {
        'kind': 'external-contract',
        'extraction_mode': 'deterministic',
        'status': 'observed',
        'facts': {'return_type': 'void'},
        'effects': {'direct_calls': []},
        'missing_effects': [],
        'subject': 'library::lookup',
    }
    closure = build_dependency_closure(
        ('artifact-root', root),
        (('artifact-root', root),),
        (
            ('artifact-source-contract', source_contract),
            ('artifact-contract', contract),
        ),
    )
    assert closure['status'] == 'observed'
    node = next(
        item for item in closure['nodes'] if item['target'] == 'library::lookup'
    )
    assert node['contract_evidence'] == 'artifact-contract'


def test_dependency_closure_matches_constructor_model_to_construct_target():
    root = _model('root', calls=(('construct:phi::DenseTensor', True),))
    constructor = _model('phi::DenseTensor::DenseTensor')

    closure = build_dependency_closure(
        ('artifact-root', root),
        (
            ('artifact-root', root),
            ('artifact-constructor', constructor),
        ),
    )

    assert closure['status'] == 'observed'
    assert {item['target'] for item in closure['nodes']} == {
        'root',
        'phi::DenseTensor::DenseTensor',
    }


def test_dependency_closure_matches_namespace_suffix_for_filtered_call():
    root = _model('root', calls=(('DenseTensor::Resize', True),))
    resize = _model('phi::DenseTensor::Resize')

    closure = build_dependency_closure(
        ('artifact-root', root),
        (('artifact-root', root), ('artifact-resize', resize)),
    )

    assert closure['status'] == 'observed'
    assert any(
        item['target'] == 'phi::DenseTensor::Resize'
        for item in closure['nodes']
    )


def test_dependency_closure_matches_unique_unqualified_call_to_qualified_model():
    root = _model('root', calls=(('unique_helper', True),))
    helper = _model('library::unique_helper')
    helper['target']['signature'] = 'void (const library::Context &)'
    helper['signature'] = {
        'name': 'library::unique_helper',
        'type': 'void (const library::Context &)',
    }

    closure = build_dependency_closure(
        ('artifact-root', root),
        (('artifact-root', root), ('artifact-helper', helper)),
    )

    assert closure['status'] == 'observed'
    assert any(
        item['target'] == 'library::unique_helper' for item in closure['nodes']
    )
    assert not any(
        item['code'] == 'dependency-model-missing' for item in closure['gaps']
    )


def test_dependency_closure_selects_unique_qualified_suffix_among_distinct_json():
    root = _model('root', calls=(('helper', True),))
    root['direct_calls'][0]['signature'] = 'void (int)'
    qualified = _model('library::helper')
    qualified['target']['signature'] = 'void (int)'
    qualified['signature'] = {'name': 'library::helper', 'type': 'void (int)'}
    qualified['provenance'] = {'source': 'qualified'}
    short = _model('helper')
    short['target']['signature'] = 'void (int)'
    short['signature'] = {'name': 'helper', 'type': 'void (int)'}
    short['provenance'] = {'source': 'short'}

    closure = build_dependency_closure(
        ('artifact-root', root),
        (
            ('artifact-root', root),
            ('artifact-qualified', qualified),
            ('artifact-short', short),
        ),
    )

    codes = {item['code'] for item in closure['gaps']}
    assert 'dependency-model-missing' not in codes
    assert 'dependency-model-conflict' not in codes
    assert {item['target'] for item in closure['nodes']} == {
        'root',
        'library::helper',
    }
    assert [
        item['callee'] for item in closure['edges'] if item['caller'] == 'root'
    ] == ['library::helper']


def test_dependency_closure_selects_unique_qualified_fact_with_distinct_json():
    root = _model('root', calls=(('helper', True),))
    root['direct_calls'][0]['signature'] = 'void (int)'
    header = _model('library::helper')
    header['target']['signature'] = 'void (int)'
    header['signature'] = {'name': 'library::helper', 'type': 'void (int)'}
    header['effects'] = {'direct_call_count': 0, 'has_body': False}
    body = _model('library::helper')
    body['target']['signature'] = 'void (int)'
    body['signature'] = {'name': 'library::helper', 'type': 'void (int)'}
    body['effects'] = {'direct_call_count': 0, 'has_body': True}

    closure = build_dependency_closure(
        ('artifact-root', root),
        (
            ('artifact-root', root),
            ('artifact-header', header),
            ('artifact-body', body),
        ),
    )

    codes = {item['code'] for item in closure['gaps']}
    assert 'dependency-model-missing' not in codes
    assert 'dependency-model-conflict' not in codes
    assert any(item['target'] == 'library::helper' for item in closure['nodes'])
    assert not any(item['target'] == 'helper' for item in closure['nodes'])
    assert [
        item['callee'] for item in closure['edges'] if item['caller'] == 'root'
    ] == ['library::helper']


def test_dependency_closure_keeps_ambiguous_unqualified_call_as_gap():
    root = _model('root', calls=(('shared_helper', True),))
    first = _model('first::shared_helper')
    second = _model('second::shared_helper')

    closure = build_dependency_closure(
        ('artifact-root', root),
        (
            ('artifact-root', root),
            ('artifact-first', first),
            ('artifact-second', second),
        ),
    )

    assert closure['status'] == 'unknown'
    assert any(
        item['code']
        in {'dependency-model-missing', 'dependency-model-conflict'}
        for item in closure['gaps']
    )
    assert not any(
        item['target'] == 'first::shared_helper' for item in closure['nodes']
    )


def test_dependency_closure_keeps_distinct_qualified_names_on_separate_edges():
    root = _model(
        'root',
        calls=(
            ('First::size', True),
            ('Second::size', True),
            ('First::Owner::size', True),
            ('Second::Owner::size', True),
        ),
    )
    first = _model('First::size')
    second = _model('Second::size')
    first_owner = _model('First::Owner::size')
    second_owner = _model('Second::Owner::size')

    closure = build_dependency_closure(
        ('artifact-root', root),
        (
            ('artifact-root', root),
            ('artifact-first', first),
            ('artifact-second', second),
            ('artifact-first-owner', first_owner),
            ('artifact-second-owner', second_owner),
        ),
    )

    assert {item['target'] for item in closure['nodes']} == {
        'First::Owner::size',
        'First::size',
        'Second::Owner::size',
        'Second::size',
        'root',
    }
    assert [
        (item['caller'], item['callee'])
        for item in closure['edges']
        if item['caller'] == 'root'
    ] == [
        ('root', 'First::Owner::size'),
        ('root', 'First::size'),
        ('root', 'Second::Owner::size'),
        ('root', 'Second::size'),
    ]
    assert not any(
        item['code'] == 'dependency-model-conflict' for item in closure['gaps']
    )
    assert closure['status'] == 'observed'


def test_dependency_closure_keeps_short_name_conflict_without_collapsing_qualified_names():
    root = _model(
        'root',
        calls=(('size', True), ('First::size', True), ('Second::size', True)),
    )
    first = _model('First::size')
    second = _model('Second::size')

    closure = build_dependency_closure(
        ('artifact-root', root),
        (
            ('artifact-root', root),
            ('artifact-first', first),
            ('artifact-second', second),
        ),
    )

    assert {item['target'] for item in closure['nodes']} == {
        'First::size',
        'Second::size',
        'root',
    }
    assert [
        (item['caller'], item['callee'])
        for item in closure['edges']
        if item['caller'] == 'root'
    ] == [
        ('root', 'First::size'),
        ('root', 'Second::size'),
        ('root', 'size'),
    ]
    assert any(
        item['code'] == 'dependency-model-conflict' and item['target'] == 'size'
        for item in closure['gaps']
    )
    assert not any(
        item['code'] == 'dependency-model-conflict'
        and item['target'] in {'First::size', 'Second::size'}
        for item in closure['gaps']
    )


def test_dependency_closure_rejects_manual_external_contract():
    root = _model('root', calls=(('library::lookup', True),))
    contract = {
        'kind': 'external-contract',
        'status': 'unknown',
        'contract_kind': 'manual-fact',
        'subject': 'library::lookup',
        'facts': {'return_type': 'void'},
        'effects': {'direct_calls': []},
        'missing_effects': [],
    }
    closure = build_dependency_closure(
        ('artifact-root', root),
        (('artifact-root', root),),
        (('artifact-contract', contract),),
    )
    assert closure['status'] == 'unknown'
    assert any(
        item['code'] == 'dependency-contract-untrusted'
        for item in closure['gaps']
    )
