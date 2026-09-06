from pathlib import Path

from paddle_phi_analyzer.modeling.contracts import build_contract_index
from paddle_phi_analyzer.modeling.ir import (
    Binary,
    Call,
    Cast,
    ExpressionStatement,
    Function,
    IntegerLiteral,
    MachineIntegerType,
    NodeMeta,
    SourceRef,
    UnknownType,
    Variable,
    VoidType,
)
from paddle_phi_analyzer.modeling.kernel_semantics import (
    build_kernel_semantic_model,
)
from paddle_phi_analyzer.modeling.lowering import LoweringResult


def _meta() -> NodeMeta:
    return NodeMeta(SourceRef('/project/kernel.cu', 3, 5), 'int')


def _model(expression, *, contracts=None):
    function = Function(
        name='Kernel',
        parameters=(Variable('value', MachineIntegerType(32, True), _meta()),),
        body=(ExpressionStatement(expression, _meta()),),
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


def test_kernel_model_records_proved_integer_range():
    expression = Binary(
        '+',
        IntegerLiteral(1, MachineIntegerType(32, True), _meta()),
        IntegerLiteral(2, MachineIntegerType(32, True), _meta()),
        MachineIntegerType(32, True),
        _meta(),
    )

    model, gaps = _model(expression)
    operation = model['observations']['integer_operations'][0]

    assert operation['status'] == 'observed'
    assert operation['observation']['mathematical_range'] == {
        'min': 3,
        'max': 3,
    }
    assert not any(
        gap['code'] == 'kernel-model-integer-range-unknown' for gap in gaps
    )


def test_kernel_model_keeps_integer_overflow_unknown():
    expression = Binary(
        '+',
        IntegerLiteral(2**31 - 1, MachineIntegerType(32, True), _meta()),
        IntegerLiteral(1, MachineIntegerType(32, True), _meta()),
        MachineIntegerType(32, True),
        _meta(),
    )

    model, gaps = _model(expression)
    operation = model['observations']['integer_operations'][0]

    assert operation['status'] == 'unknown'
    assert operation['observation']['mathematical_range'] == {
        'min': 2**31,
        'max': 2**31,
    }
    assert any(
        gap['code'] == 'kernel-model-integer-range-unknown' for gap in gaps
    )


def test_signedness_change_is_not_accepted_by_type_width_alone():
    expression = Cast(
        Variable('value', MachineIntegerType(32, True), _meta()),
        MachineIntegerType(64, False),
        explicit=True,
        cast_kind='IntegralCast',
        meta=_meta(),
    )

    model, gaps = _model(expression)
    operation = model['observations']['integer_operations'][0]

    assert operation['status'] == 'unknown'
    assert any(
        gap['code'] == 'kernel-model-integer-range-unknown' for gap in gaps
    )


def test_unknown_integer_source_propagates_through_cast():
    expression = Cast(
        Call(
            function='unresolved',
            arguments=(),
            value_type=UnknownType('dependent integer'),
            meta=_meta(),
            resolved=False,
        ),
        MachineIntegerType(32, True),
        explicit=True,
        cast_kind='IntegralCast',
        meta=_meta(),
    )

    model, gaps = _model(expression)
    operation = model['observations']['integer_operations'][0]

    assert operation['status'] == 'unknown'
    assert any(
        gap['code'] == 'kernel-model-integer-range-unknown' for gap in gaps
    )


def test_kernel_model_records_memory_byte_offset_evidence():
    expression = Call(
        function='malloc',
        arguments=(IntegerLiteral(64, MachineIntegerType(64, False), _meta()),),
        value_type=UnknownType('void pointer'),
        meta=_meta(),
    )

    model, gaps = _model(expression)
    memory_range = model['observations']['memory_ranges'][0]

    assert memory_range['bytes']['status'] == 'observed'
    assert memory_range['bytes']['range'] == {'min': 64, 'max': 64}
    assert memory_range['offset']['status'] == 'unknown'
    assert any(
        gap['code'] == 'kernel-model-memory-offset-unknown' for gap in gaps
    )


def test_unmatched_kernel_call_keeps_dependency_closure_unknown():
    expression = Call(
        function='unmatched_target',
        arguments=(),
        value_type=UnknownType('void'),
        meta=_meta(),
        resolved=True,
    )

    model, gaps = _model(expression)
    closure = model['observations']['dependency_closure']

    assert closure['status'] == 'unknown'
    assert isinstance(closure['external_boundaries'], list)
    assert any(item['target'] == 'unmatched_target' for item in closure['gaps'])
    assert any(
        gap['code'] == 'kernel-model-dependency-model-missing' for gap in gaps
    )


def _function_model(name, *, calls=(), status='observed', signature=None):
    return {
        'kind': 'function-model',
        'target': {
            'qualified_name': name,
            'signature': signature or 'void ()',
        },
        'signature': {'name': name, 'type': signature or 'void ()'},
        'status': status,
        'gaps': [] if status == 'observed' else [{'code': 'fixture-gap'}],
        'direct_calls': [
            {'target': target, 'resolved': resolved}
            for target, resolved in calls
        ],
        'effects': {'direct_call_count': len(calls)},
    }


def test_short_call_binds_unique_qualified_function_model():
    index = build_contract_index(
        [
            (
                None,
                _function_model(
                    'library::unique_helper',
                    signature='void (const library::Context &)',
                ),
            )
        ]
    )

    model, gaps = _model(
        Call(
            function='unique_helper',
            arguments=(),
            value_type=UnknownType('void'),
            meta=_meta(),
            resolved=True,
        ),
        contracts=index,
    )
    closure = model['observations']['dependency_closure']

    assert closure['status'] == 'observed'
    assert any(
        item['target'] == 'library::unique_helper' for item in closure['nodes']
    )
    assert not any(
        gap['code'] == 'kernel-model-dependency-model-missing' for gap in gaps
    )
    assert not any(
        item['target'] == 'unique_helper' for item in closure['gaps']
    )


def test_ambiguous_short_call_does_not_bind_conflicting_qualified_models():
    index = build_contract_index(
        [
            (None, _function_model('first::shared_helper')),
            (None, _function_model('second::shared_helper')),
        ]
    )

    model, gaps = _model(
        Call(
            function='shared_helper',
            arguments=(),
            value_type=UnknownType('void'),
            meta=_meta(),
            resolved=True,
        ),
        contracts=index,
    )
    closure = model['observations']['dependency_closure']

    assert closure['status'] == 'unknown'
    assert any(
        gap['code']
        in {
            'kernel-model-dependency-model-missing',
            'kernel-model-dependency-model-conflict',
        }
        for gap in gaps
    )
    assert not any(
        item['target'] == 'first::shared_helper' for item in closure['nodes']
    )
