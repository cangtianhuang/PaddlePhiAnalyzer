from pathlib import Path

from paddle_phi_analyzer.modeling.contracts import build_contract_index
from paddle_phi_analyzer.modeling.dependency_closure import (
    build_dependency_closure,
)
from paddle_phi_analyzer.modeling.ir import (
    Call,
    ExpressionStatement,
    Function,
    MachineIntegerType,
    NodeMeta,
    SourceRef,
    Variable,
    VoidType,
)
from paddle_phi_analyzer.modeling.kernel_semantics import (
    build_kernel_semantic_model,
)
from paddle_phi_analyzer.modeling.lowering import LoweringResult


def _meta():
    return NodeMeta(SourceRef('/project/kernel.cu', 3, 5), 'int')


def _function_model(name, *, calls=(), status='observed'):
    return {
        'kind': 'function-model',
        'target': {'qualified_name': name},
        'status': status,
        'direct_calls': [
            {'target': target, 'resolved': resolved}
            for target, resolved in calls
        ],
    }


def _modeled_source(function, *, nested=()):
    return {
        'resolution': 'modeled',
        'candidate': {'function': function},
        'functions': [
            {
                'function': function,
                'model_id': f'{function}-model',
                'new_dependency_candidates': [
                    {'function': item} for item in nested
                ],
            }
        ],
        'gaps': [],
        'parse': {'status': 'parsed'},
    }


def _kernel_model(target, *, contracts=None, resolved=True):
    function = Function(
        name='Kernel',
        parameters=(Variable('value', MachineIntegerType(32, True), _meta()),),
        body=(
            ExpressionStatement(
                Call(
                    function=target,
                    arguments=(),
                    value_type=VoidType(),
                    meta=_meta(),
                    resolved=resolved,
                ),
                _meta(),
            ),
        ),
        return_type=VoidType(),
        meta=_meta(),
    )
    result = LoweringResult(
        function=function,
        ast_kind_counts={},
        lowered_ast_kind_counts={},
        opaque_ast_kind_counts={},
        skipped_ast_kind_counts={},
        unaccounted_ast_kind_counts={},
        lowered_ast_kinds=(),
        opaque_ast_kinds=(),
        skipped_ast_kinds=(),
        unaccounted_ast_kinds=(),
        opaque_reasons=(),
        skipped_reasons=(),
    )
    return build_kernel_semantic_model(
        result,
        source=Path('/project/kernel.cu'),
        project_root=Path('/project'),
        contracts=contracts,
    )


def test_closure_expands_internal_node_to_external_boundary():
    external = {
        'kind': 'external-contract',
        'extraction_mode': 'deterministic',
        'status': 'observed',
        'subject': 'public_api',
        'facts': {'return_type': 'void'},
        'effects': {'direct_calls': []},
        'missing_effects': [],
    }
    index = build_contract_index(
        [
            (None, _modeled_source('internal_call', nested=('public_api',))),
            (None, external),
        ]
    )

    model, _gaps = _kernel_model('internal_call', contracts=index)
    closure = model['observations']['dependency_closure']

    assert closure['status'] == 'observed'
    assert any(
        item['target'] == 'public_api'
        for item in closure['external_boundaries']
    )
    assert not closure['gaps']


def test_missing_transitive_model_and_cycle_remain_gaps():
    missing = build_dependency_closure(
        ('artifact-root', _function_model('root', calls=(('missing', True),))),
        (
            (
                'artifact-root',
                _function_model('root', calls=(('missing', True),)),
            ),
        ),
    )
    assert missing['status'] == 'unknown'
    assert any(
        gap['code'] == 'dependency-model-missing' for gap in missing['gaps']
    )

    cycle = build_dependency_closure(
        ('artifact-first', _function_model('first', calls=(('second', True),))),
        (
            (
                'artifact-first',
                _function_model('first', calls=(('second', True),)),
            ),
            (
                'artifact-second',
                _function_model('second', calls=(('first', True),)),
            ),
        ),
    )
    assert any(gap['code'] == 'dependency-cycle' for gap in cycle['gaps'])

    index = build_contract_index(
        [
            (None, _modeled_source('root', nested=('missing',))),
            (None, _modeled_source('first', nested=('second',))),
            (None, _modeled_source('second', nested=('first',))),
        ]
    )
    kernel_missing, missing_gaps = _kernel_model('root', contracts=index)
    assert kernel_missing['observations']['dependency_closure']['status'] == (
        'unknown'
    )
    assert any(
        gap['code'] == 'kernel-model-dependency-model-missing'
        for gap in missing_gaps
    )

    kernel_cycle, cycle_gaps = _kernel_model('first', contracts=index)
    assert any(
        gap['code'] == 'kernel-model-dependency-cycle' for gap in cycle_gaps
    )


def test_internal_closure_matches_constructor_aliases():
    constructor = {
        'kind': 'function-model',
        'target': {'qualified_name': 'phi::DenseTensor::DenseTensor'},
        'status': 'observed',
        'gaps': [],
        'direct_calls': [],
        'effects': {'direct_call_count': 0},
    }
    index = build_contract_index([(None, constructor)])

    model, _gaps = _kernel_model('construct:phi::DenseTensor', contracts=index)
    closure = model['observations']['dependency_closure']

    assert closure['status'] == 'observed'
    assert any(
        item['target'] == 'phi::DenseTensor::DenseTensor'
        for item in closure['nodes']
    )
    assert not closure['gaps']
