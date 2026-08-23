"""Conservative summaries for loop progress and finite iteration bounds.

The public seam is :func:`summarize_loop`: callers provide one lowered
``Loop`` and the existing expression serializer.  The module deliberately
does not choose a traversal order or retry strategy.  It recognizes only a
small canonical induction-loop shape and returns explicit unknown evidence
for every other shape.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .integer_ranges import IntegerRange, domain_for_type, interval_fits
from .ir import (
    Assign,
    Binary,
    ExpressionStatement,
    IntegerLiteral,
    Loop,
    Unary,
    Variable,
)

ExpressionSummary = Callable[[object], dict[str, object]]
Location = dict[str, object] | None

_COMPARATORS = {'<', '<=', '>', '>='}


@dataclass(frozen=True)
class _Condition:
    variable: Variable
    comparator: str
    bound: object


@dataclass(frozen=True)
class _Progress:
    variable: Variable | None
    initial: int | None
    step: int | None
    comparator: str | None
    bound: int | None
    reason: str | None


def _constant_integer(value: object) -> int | None:
    if isinstance(value, IntegerLiteral):
        return value.value
    if isinstance(value, Unary) and value.operator in {'+', '-'}:
        nested = _constant_integer(value.value)
        if nested is not None:
            return nested if value.operator == '+' else -nested
    return None


def _condition(value: object) -> _Condition | None:
    if not isinstance(value, Binary) or value.operator not in _COMPARATORS:
        return None
    if isinstance(value.left, Variable):
        return _Condition(value.left, value.operator, value.right)
    if isinstance(value.right, Variable):
        reverse = {'<': '>', '<=': '>=', '>': '<', '>=': '<='}
        return _Condition(value.right, reverse[value.operator], value.left)
    return None


def _assignment(value: object) -> tuple[Variable, object] | None:
    if isinstance(value, Assign):
        return value.target, value.value
    if isinstance(value, ExpressionStatement):
        value = value.value
    if (
        isinstance(value, Binary)
        and value.operator == '='
        and isinstance(value.left, Variable)
    ):
        return value.left, value.right
    return None


def _initial_value(loop: Loop, variable: Variable) -> int | None:
    values: list[int] = []
    for statement in loop.initialization:
        assignment = _assignment(statement)
        if assignment is None:
            continue
        target, value = assignment
        if target.name == variable.name:
            constant = _constant_integer(value)
            if constant is not None:
                values.append(constant)
    if len(values) == 1:
        return values[0]
    return None


def _step_from_expression(value: object, variable: Variable) -> int | None:
    if isinstance(value, ExpressionStatement):
        value = value.value
    if (
        isinstance(value, Unary)
        and isinstance(value.value, Variable)
        and value.value.name == variable.name
        and value.operator in {'++', '--'}
    ):
        return 1 if value.operator == '++' else -1
    if isinstance(value, Binary) and isinstance(value.left, Variable):
        if value.left.name != variable.name:
            return None
        constant = _constant_integer(value.right)
        if constant is not None and value.operator in {'+=', '-='}:
            return constant if value.operator == '+=' else -constant
        if value.operator == '=' and isinstance(value.right, Binary):
            nested = value.right
            if (
                isinstance(nested.left, Variable)
                and nested.left.name == variable.name
            ):
                constant = _constant_integer(nested.right)
                if constant is not None and nested.operator in {'+', '-'}:
                    return constant if nested.operator == '+' else -constant
    if isinstance(value, Assign) and value.target.name == variable.name:
        return _step_from_expression(
            Binary(
                '=',
                value.target,
                value.value,
                value.target.value_type,
                value.meta,
            ),
            variable,
        )
    return None


def _progress(loop: Loop, condition: _Condition | None) -> _Progress:
    if condition is None:
        return _Progress(
            None,
            None,
            None,
            None,
            None,
            '循环条件不是可识别的单变量比较。',
        )
    initial = _initial_value(loop, condition.variable)
    steps: list[int] = []
    for value in loop.updates:
        step = _step_from_expression(value, condition.variable)
        if step is not None:
            steps.append(step)
    for statement in loop.body:
        step = _step_from_expression(statement, condition.variable)
        if step is not None:
            steps.append(step)
    step = steps[0] if len(steps) == 1 else None
    reason = None
    if initial is None:
        reason = '循环初值不是唯一的整数字面量。'
    elif step is None:
        reason = '循环更新不是唯一的常量步长。'
    elif step == 0:
        reason = '循环更新步长为零。'
    return _Progress(
        condition.variable,
        initial,
        step,
        condition.comparator,
        _constant_integer(condition.bound),
        reason,
    )


def _ceil_positive(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _iteration_count(progress: _Progress) -> int | None:
    initial = progress.initial
    step = progress.step
    bound = progress.bound
    comparator = progress.comparator
    if (
        initial is None
        or step is None
        or bound is None
        or comparator is None
        or step == 0
    ):
        return None
    if comparator in {'<', '<='} and step <= 0:
        return None
    if comparator in {'>', '>='} and step >= 0:
        return None
    if comparator == '<':
        return 0 if initial >= bound else _ceil_positive(bound - initial, step)
    if comparator == '<=':
        return 0 if initial > bound else (bound - initial) // step + 1
    if comparator == '>':
        magnitude = -step
        return (
            0
            if initial <= bound
            else _ceil_positive(initial - bound, magnitude)
        )
    if comparator == '>=':
        magnitude = -step
        return 0 if initial < bound else (initial - bound) // magnitude + 1
    return None


def _bound_evidence(
    loop: Loop, progress: _Progress
) -> tuple[dict[str, object], str | None]:
    count = _iteration_count(progress)
    domain = (
        domain_for_type(progress.variable.value_type)
        if progress.variable is not None
        else None
    )
    if count is None:
        return (
            {
                'status': 'unknown',
                'minimum': 1 if loop.kind == 'do' else 0,
                'maximum': None,
                'reason': progress.reason or '循环上界不是有限常量。',
            },
            progress.reason or '循环上界不是有限常量。',
        )
    initial = progress.initial
    step = progress.step
    assert initial is not None and step is not None
    last = initial + step * (count - 1) if count else initial
    after = initial + step * count
    interval = IntegerRange(
        min(initial, last, after), max(initial, last, after)
    )
    if not interval_fits(interval, domain):
        reason = '循环归纳变量在终止前后可能超出机器整数域。'
        return (
            {
                'status': 'unknown',
                'minimum': 1 if loop.kind == 'do' else 0,
                'maximum': count,
                'reason': reason,
            },
            reason,
        )
    return (
        {
            'status': 'observed',
            'minimum': 1 if loop.kind == 'do' else 0,
            'maximum': count,
            'reason': None,
        },
        None,
    )


def summarize_loop(
    loop: Loop,
    *,
    expression_summary: ExpressionSummary,
    location: Location,
) -> dict[str, object]:
    """Return a deterministic, conservative loop evidence record."""
    condition = _condition(loop.condition)
    progress = _progress(loop, condition)
    bound, bound_reason = _bound_evidence(loop, progress)
    induction_status = (
        'observed' if bound['status'] == 'observed' else 'unknown'
    )
    induction_reason = bound_reason
    if condition is None:
        variable = '<unknown>'
        comparator = None
        bound_value = None
    else:
        variable = condition.variable.name
        comparator = condition.comparator
        bound_value = expression_summary(condition.bound)
    invariant = {
        'kind': 'induction-progress',
        'status': induction_status,
        'variable': variable,
        'step': progress.step,
        'comparator': comparator,
        'reason': induction_reason,
    }
    return {
        'kind': 'loop-summary',
        'loop_kind': loop.kind,
        'location': location,
        'condition': (
            expression_summary(loop.condition)
            if loop.condition is not None
            else None
        ),
        'initialization': [
            expression_summary(statement.value)
            for statement in loop.initialization
            if isinstance(statement, (Assign, ExpressionStatement))
        ],
        'updates': [expression_summary(value) for value in loop.updates],
        'induction': {
            'status': induction_status,
            'variable': variable,
            'initial': progress.initial,
            'step': progress.step,
            'comparator': comparator,
            'bound': bound_value,
            'reason': induction_reason,
        },
        'iteration_bound': bound,
        'invariants': [invariant],
        'coverage': {
            'status': 'observed'
            if bound['status'] == 'observed'
            else 'unknown',
            'shape': 'one-or-more' if loop.kind == 'do' else 'zero-or-more',
            'body_statement_count': len(loop.body),
        },
    }
