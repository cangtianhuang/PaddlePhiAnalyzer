from z3 import BoolRef

from paddle_phi_analyzer.modeling.structured_expression import (
    constant_bool,
    expression_blockers,
    integer_range,
    is_structured_expression,
    lower_to_z3,
    range_proves_arithmetic,
)


def test_shared_semantics_fold_and_lower_the_same_condition():
    expression = {
        'kind': 'binary',
        'operator': '&&',
        'left': {
            'kind': 'binary',
            'operator': '>',
            'left': {'kind': 'integer', 'value': 2},
            'right': {'kind': 'integer', 'value': 1},
        },
        'right': {
            'kind': 'binary',
            'operator': '==',
            'left': {'kind': 'variable', 'name': 'ready'},
            'right': {'kind': 'integer', 'value': 1},
        },
    }

    assert is_structured_expression(expression)
    assert constant_bool(expression) is None
    variables: dict[str, object] = {}
    lowered = lower_to_z3(expression, variables)
    assert isinstance(lowered, BoolRef)
    assert set(variables) == {'ready'}


def test_invalid_leaf_stays_unknown_before_lowering():
    expression = {'kind': 'variable'}

    assert not is_structured_expression(expression)
    assert constant_bool(expression) is None
    assert lower_to_z3(expression, {}) is None
    assert integer_range(expression) is None


def test_shared_integer_safety_and_blockers_are_conservative():
    expression = {
        'kind': 'binary',
        'operator': '+',
        'type': 'int32',
        'left': {
            'kind': 'integer',
            'value': 2**31 - 1,
            'range': {'min': 2**31 - 1, 'max': 2**31 - 1},
        },
        'right': {
            'kind': 'integer',
            'value': 1,
            'range': {'min': 1, 'max': 1},
        },
    }

    assert integer_range(expression) == (2**31, 2**31)
    assert not range_proves_arithmetic(expression)
    blockers = expression_blockers(expression, 'condition-overflow')
    assert blockers[0]['code'] == 'integer-overflow-unproven'
    assert blockers[0]['condition_id'] == 'condition-overflow'


def test_unsupported_operator_remains_a_translation_gap():
    expression = {
        'kind': 'binary',
        'operator': '&',
        'left': {'kind': 'variable', 'name': 'flags'},
        'right': {'kind': 'integer', 'value': 1},
    }

    assert is_structured_expression(expression)
    assert lower_to_z3(expression, {}) is None
