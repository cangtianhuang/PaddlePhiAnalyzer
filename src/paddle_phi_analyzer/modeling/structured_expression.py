# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Conservative semantics for structured expression summaries.

The semantic frontend serializes a small expression vocabulary into JSON.
This module is the single interpretation seam for that vocabulary.  Consumers
can use the same shape validation, constant folding, solver lowering, and
integer-range rules without teaching each analysis capability a second copy of
the language.  Unsupported or incomplete summaries intentionally remain
unknown.
"""

from __future__ import annotations

from z3 import And, BoolRef, Int, IntVal, Or, Z3Exception

from .integer_ranges import (
    domain_for_type,
    interval_fits,
    interval_for_operator,
    range_from,
)


def is_structured_expression(expression: object) -> bool:
    """Return whether a summary has a complete structured-expression shape."""
    if not isinstance(expression, dict):
        return False
    kind = expression.get('kind')
    if kind == 'integer':
        return isinstance(expression.get('value'), int)
    if kind == 'variable':
        return isinstance(expression.get('name'), str) and bool(
            expression.get('name')
        )
    if kind in {'cast', 'unary'}:
        return is_structured_expression(expression.get('value'))
    if kind == 'binary':
        return is_structured_expression(
            expression.get('left')
        ) and is_structured_expression(expression.get('right'))
    return False


def constant_bool(expression: object) -> bool | None:
    """Fold a provably constant boolean expression, otherwise return unknown."""
    if not isinstance(expression, dict):
        return None
    kind = expression.get('kind')
    if kind == 'integer' and isinstance(expression.get('value'), int):
        return expression['value'] != 0
    if kind == 'cast':
        return constant_bool(expression.get('value'))
    if kind == 'unary':
        value = constant_bool(expression.get('value'))
        if value is None:
            return None
        return (
            not value if expression.get('operator') in {'!', 'not'} else value
        )
    if kind != 'binary':
        return None

    left = expression.get('left')
    right = expression.get('right')
    if (
        isinstance(left, dict)
        and isinstance(right, dict)
        and left.get('kind') == 'integer'
        and right.get('kind') == 'integer'
        and isinstance(left.get('value'), int)
        and isinstance(right.get('value'), int)
    ):
        left_value = left['value']
        right_value = right['value']
        operator = expression.get('operator')
        if operator == '==':
            return left_value == right_value
        if operator == '!=':
            return left_value != right_value
        if operator == '<':
            return left_value < right_value
        if operator == '<=':
            return left_value <= right_value
        if operator == '>':
            return left_value > right_value
        if operator == '>=':
            return left_value >= right_value

    left_bool = constant_bool(left)
    right_bool = constant_bool(right)
    if left_bool is None or right_bool is None:
        return None
    if expression.get('operator') == '&&':
        return left_bool and right_bool
    if expression.get('operator') == '||':
        return left_bool or right_bool
    return None


def lower_to_z3(
    expression: object, variables: dict[str, object]
) -> object | None:
    """Lower the supported summary vocabulary to a Z3 term.

    Variables are intentionally represented as mathematical integers.  The
    caller decides how a top-level arithmetic term is interpreted as a branch
    condition.  A sort mismatch or unsupported operation returns ``None`` so
    callers retain an explicit translation blocker instead of guessing.
    """
    if not isinstance(expression, dict):
        return None
    kind = expression.get('kind')
    if kind == 'integer' and isinstance(expression.get('value'), int):
        return IntVal(expression['value'])
    if (
        kind == 'variable'
        and isinstance(expression.get('name'), str)
        and expression.get('name')
    ):
        return variables.setdefault(expression['name'], Int(expression['name']))
    if kind == 'cast':
        return lower_to_z3(expression.get('value'), variables)
    if kind == 'unary':
        value = lower_to_z3(expression.get('value'), variables)
        if value is None:
            return None
        operator = expression.get('operator')
        if operator == '-':
            return -value
        if operator == '+':
            return value
        if operator in {'!', 'not'}:
            return ~value if isinstance(value, BoolRef) else None
        return None
    if kind != 'binary':
        return None

    left = lower_to_z3(expression.get('left'), variables)
    right = lower_to_z3(expression.get('right'), variables)
    if left is None or right is None:
        return None
    operator = expression.get('operator')
    operations = {
        '+': lambda: left + right,
        '-': lambda: left - right,
        '*': lambda: left * right,
        '/': lambda: left / right,
        '%': lambda: left % right,
        '==': lambda: left == right,
        '!=': lambda: left != right,
        '<': lambda: left < right,
        '<=': lambda: left <= right,
        '>': lambda: left > right,
        '>=': lambda: left >= right,
        '&&': lambda: And(left, right),
        '||': lambda: Or(left, right),
    }
    operation = operations.get(operator)
    if operation is None:
        return None
    try:
        return operation()
    except (TypeError, ValueError, ZeroDivisionError, Z3Exception):
        return None


def integer_range(expression: object) -> tuple[int, int] | None:
    """Recover a finite mathematical range from an expression summary."""
    if not isinstance(expression, dict):
        return None
    value = range_from(expression.get('range'))
    if value is not None:
        return value.minimum, value.maximum

    kind = expression.get('kind')
    if kind == 'cast':
        nested = integer_range(expression.get('value'))
        target = domain_for_type(expression.get('type'))
        if nested is None or target is None:
            return None
        from_range = range_from({'min': nested[0], 'max': nested[1]})
        return (
            (from_range.minimum, from_range.maximum)
            if from_range is not None and interval_fits(from_range, target)
            else None
        )
    if kind == 'unary' and expression.get('operator') == '-':
        nested = integer_range(expression.get('value'))
        if nested is not None:
            return -nested[1], -nested[0]
    if kind == 'binary':
        left = integer_range(expression.get('left'))
        right = integer_range(expression.get('right'))
        operator = expression.get('operator')
        if left is None or right is None:
            return None
        left_range = range_from({'min': left[0], 'max': left[1]})
        right_range = range_from({'min': right[0], 'max': right[1]})
        if left_range is None or right_range is None:
            return None
        result = interval_for_operator(operator, left_range, right_range)
        if result is not None:
            return result.minimum, result.maximum
    return None


def range_proves_arithmetic(expression: object) -> bool:
    """Return whether an expression's range fits its declared integer type."""
    if not isinstance(expression, dict):
        return False
    bounds = integer_range(expression)
    domain = domain_for_type(expression.get('type'))
    if bounds is None or domain is None:
        return False
    interval = range_from({'min': bounds[0], 'max': bounds[1]})
    return interval_fits(interval, domain)


def expression_blockers(
    expression: object, condition_id: str
) -> list[dict[str, object]]:
    """Return proof blockers for arithmetic and conversion subexpressions."""
    blockers: list[dict[str, object]] = []
    if not isinstance(expression, dict):
        return blockers
    if expression.get('kind') == 'binary':
        operator = expression.get('operator')
        if operator in {'+', '-', '*'} and not range_proves_arithmetic(
            expression
        ):
            blockers.append(
                {
                    'code': 'integer-overflow-unproven',
                    'message': '整数算术的位宽和溢出条件尚未证明。',
                    'condition_id': condition_id,
                }
            )
        if operator in {'/', '%'}:
            divisor = integer_range(expression.get('right'))
            if divisor is None or divisor[0] <= 0 <= divisor[1]:
                blockers.append(
                    {
                        'code': 'division-safety-unproven',
                        'message': '除法或取模的除数非零及溢出条件尚未证明。',
                        'condition_id': condition_id,
                    }
                )
        blockers.extend(
            expression_blockers(expression.get('left'), condition_id)
        )
        blockers.extend(
            expression_blockers(expression.get('right'), condition_id)
        )
    elif expression.get('kind') in {'unary', 'cast'}:
        if expression.get('kind') == 'cast':
            safety = expression.get('integer_safety')
            if not isinstance(safety, dict) or safety.get('status') != 'proved':
                blockers.append(
                    {
                        'code': 'integer-cast-unproven',
                        'message': '整数转换的源值范围和目标域尚未证明。',
                        'condition_id': condition_id,
                    }
                )
        blockers.extend(
            expression_blockers(expression.get('value'), condition_id)
        )
    return blockers
