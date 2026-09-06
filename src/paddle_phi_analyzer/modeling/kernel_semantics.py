"""Generic, conservative semantic facts for one Kernel function.

The model deliberately describes observed IR facts instead of proving a
Kernel property.  Unknown calls, opaque expressions, and unsupported paths
remain visible in ``gaps`` so callers can keep the result at ``unknown``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..canonical_io import canonical_json, sha256_bytes
from .contracts import ContractIndex, contract_source_records
from .dependency_closure import build_dependency_closure
from .integer_ranges import (
    IntegerDomain,
    IntegerRange,
    domain_for_type,
    domain_record,
    interval_fits,
    interval_for_operator,
    is_arithmetic_operator,
    range_record,
)
from .ir import (
    Assign,
    Binary,
    BooleanType,
    Call,
    Cast,
    ExpressionStatement,
    Function,
    If,
    IntegerLiteral,
    Launch,
    Loop,
    MachineIntegerType,
    MathIntegerType,
    NullPointerLiteral,
    Opaque,
    Return,
    StringLiteral,
    TensorQuery,
    TensorType,
    Unary,
    UnknownType,
    Variable,
    VoidType,
)
from .launch_contracts import summarize_launch
from .loop_summaries import summarize_loop
from .lowering import LoweringResult
from .memory_ranges import summarize_memory_call

KERNEL_SEMANTIC_SCHEMA_VERSION = 1

_MEMORY_NAMES = {
    'Alloc',
    'Allocate',
    'calloc',
    'cudaMalloc',
    'cudaMallocAsync',
    'cudaMemcpy',
    'cudaMemcpyAsync',
    'free',
    'malloc',
    'memcpy',
    'memmove',
    'realloc',
}
_SIZE_NAMES = {
    'bytes',
    'dim',
    'dims',
    'numel',
    'offset',
    'shape',
    'size',
    'strides',
}


def _type_name(value: object) -> str:
    if isinstance(value, MathIntegerType):
        return 'math-integer'
    if isinstance(value, MachineIntegerType):
        return f'{"u" if not value.signed else ""}int{value.bits}'
    if isinstance(value, BooleanType):
        return 'bool'
    if isinstance(value, TensorType):
        return 'tensor'
    if isinstance(value, VoidType):
        return 'void'
    if isinstance(value, UnknownType):
        return f'unknown:{value.spelling}'
    return 'unknown'


def _integer_bounds(value: object) -> dict[str, int] | None:
    domain = domain_for_type(value)
    return domain.range.to_dict() if domain is not None else None


@dataclass(frozen=True)
class _IntegerEvaluation:
    value_range: IntegerRange | None
    domain: IntegerDomain | None
    status: str
    reason: str | None = None


def _integer_evaluation(expression: object) -> _IntegerEvaluation | None:
    value_type = getattr(expression, 'value_type', None)
    domain = domain_for_type(value_type)
    if domain is None:
        return None
    if isinstance(expression, IntegerLiteral):
        value_range = IntegerRange(expression.value, expression.value)
        return _IntegerEvaluation(
            value_range,
            domain,
            'proved' if interval_fits(value_range, domain) else 'unknown',
            None
            if interval_fits(value_range, domain)
            else '整数字面量超出声明的机器整数域。',
        )
    if isinstance(expression, (Variable, TensorQuery, Call)):
        return _IntegerEvaluation(domain.range, domain, 'proved')
    if isinstance(expression, Cast):
        source = _integer_evaluation(expression.value)
        if source is None or source.value_range is None:
            return _IntegerEvaluation(
                domain.range,
                domain,
                'unknown',
                '整数转换缺少源值范围。',
            )
        safe = source.status == 'proved' and interval_fits(
            source.value_range, domain
        )
        return _IntegerEvaluation(
            source.value_range if safe else domain.range,
            domain,
            'proved' if safe else 'unknown',
            None if safe else '整数转换的源值范围不能证明落入目标整数域。',
        )
    if isinstance(expression, Unary) and expression.operator in {'+', '-'}:
        source = _integer_evaluation(expression.value)
        if source is None or source.value_range is None:
            return _IntegerEvaluation(
                None, domain, 'unknown', '一元整数运算缺少操作数范围。'
            )
        value_range = (
            source.value_range
            if expression.operator == '+'
            else IntegerRange(
                -source.value_range.maximum,
                -source.value_range.minimum,
            )
        )
        safe = source.status == 'proved' and interval_fits(value_range, domain)
        return _IntegerEvaluation(
            value_range,
            domain,
            'proved' if safe else 'unknown',
            None if safe else '一元整数运算的数学范围可能超出结果整数域。',
        )
    if isinstance(expression, Binary) and is_arithmetic_operator(
        expression.operator
    ):
        left = _integer_evaluation(expression.left)
        right = _integer_evaluation(expression.right)
        if (
            left is None
            or right is None
            or left.value_range is None
            or right.value_range is None
        ):
            return _IntegerEvaluation(
                None, domain, 'unknown', '整数算术缺少完整操作数范围。'
            )
        value_range = interval_for_operator(
            expression.operator, left.value_range, right.value_range
        )
        operands_proved = left.status == right.status == 'proved'
        safe = operands_proved and interval_fits(value_range, domain)
        reason = None
        if value_range is None:
            reason = '除数范围包含零或运算区间无法求值。'
        elif not operands_proved:
            reason = '整数算术的操作数范围包含未决转换或运算。'
        elif not safe:
            reason = '整数算术的数学范围可能超出结果整数域。'
        return _IntegerEvaluation(
            value_range,
            domain,
            'proved' if safe else 'unknown',
            reason,
        )
    return _IntegerEvaluation(domain.range, domain, 'proved')


def _attach_integer_safety(
    result: dict[str, object], expression: object
) -> None:
    evaluation = _integer_evaluation(expression)
    if evaluation is None:
        return
    result['integer_safety'] = {
        'status': evaluation.status,
        'type_domain': domain_record(evaluation.domain),
        'mathematical_range': range_record(evaluation.value_range),
        'reason': evaluation.reason,
    }
    if evaluation.status == 'proved' and evaluation.value_range is not None:
        result['range'] = evaluation.value_range.to_dict()


def _expression_bounds(expression: object) -> dict[str, int] | None:
    evaluation = _integer_evaluation(expression)
    if (
        evaluation is None
        or evaluation.status != 'proved'
        or evaluation.value_range is None
    ):
        return None
    return evaluation.value_range.to_dict()


def _location(meta: object, *, project_root: Path) -> dict[str, object] | None:
    source = getattr(meta, 'source', None)
    file_value = getattr(source, 'file', None)
    line = getattr(source, 'line', None)
    column = getattr(source, 'column', None)
    if not isinstance(file_value, str) or not file_value:
        return None
    if not isinstance(line, int) and line is not None:
        return None
    if not isinstance(column, int) and column is not None:
        return None
    try:
        relative = (
            Path(file_value).resolve().relative_to(project_root.resolve())
        )
    except ValueError:
        return None
    return {
        'path': relative.as_posix(),
        'line': line,
        'column': column,
    }


def _expr_summary(
    expression: object,
    *,
    project_root: Path,
    depth: int = 0,
) -> dict[str, object]:
    """Serialize IR expressions without evaluating non-constant input."""
    if depth > 32:
        return {'kind': 'unknown', 'reason': 'expression-depth-limit'}
    if isinstance(expression, IntegerLiteral):
        result = {
            'kind': 'integer',
            'value': expression.value,
            'type': _type_name(expression.value_type),
            'location': _location(expression.meta, project_root=project_root),
        }
        _attach_integer_safety(result, expression)
        return result
    if isinstance(expression, StringLiteral):
        return {
            'kind': 'string',
            'value': expression.value,
            'type': _type_name(expression.value_type),
            'location': _location(expression.meta, project_root=project_root),
        }
    if isinstance(expression, NullPointerLiteral):
        return {
            'kind': 'null-pointer',
            'type': _type_name(expression.value_type),
            'location': _location(expression.meta, project_root=project_root),
        }
    if isinstance(expression, Variable):
        result = {
            'kind': 'variable',
            'name': expression.name,
            'type': _type_name(expression.value_type),
            'location': _location(expression.meta, project_root=project_root),
        }
        _attach_integer_safety(result, expression)
        return result
    if isinstance(expression, TensorQuery):
        result: dict[str, object] = {
            'kind': 'tensor-query',
            'query': expression.query.value,
            'tensor': _expr_summary(
                expression.tensor,
                project_root=project_root,
                depth=depth + 1,
            ),
            'type': _type_name(expression.value_type),
            'location': _location(expression.meta, project_root=project_root),
        }
        if expression.index is not None:
            result['index'] = _expr_summary(
                expression.index,
                project_root=project_root,
                depth=depth + 1,
            )
        _attach_integer_safety(result, expression)
        return result
    if isinstance(expression, Binary):
        result = {
            'kind': 'binary',
            'operator': expression.operator,
            'left': _expr_summary(
                expression.left,
                project_root=project_root,
                depth=depth + 1,
            ),
            'right': _expr_summary(
                expression.right,
                project_root=project_root,
                depth=depth + 1,
            ),
            'type': _type_name(expression.value_type),
            'location': _location(expression.meta, project_root=project_root),
        }
        _attach_integer_safety(result, expression)
        return result
    if isinstance(expression, Unary):
        result = {
            'kind': 'unary',
            'operator': expression.operator,
            'value': _expr_summary(
                expression.value,
                project_root=project_root,
                depth=depth + 1,
            ),
            'type': _type_name(expression.value_type),
            'location': _location(expression.meta, project_root=project_root),
        }
        _attach_integer_safety(result, expression)
        return result
    if isinstance(expression, Cast):
        result = {
            'kind': 'cast',
            'cast_kind': expression.cast_kind,
            'explicit': expression.explicit,
            'value': _expr_summary(
                expression.value,
                project_root=project_root,
                depth=depth + 1,
            ),
            'type': _type_name(expression.target_type),
            'location': _location(expression.meta, project_root=project_root),
        }
        _attach_integer_safety(result, expression)
        return result
    if isinstance(expression, Call):
        result = {
            'kind': 'call',
            'function': expression.function,
            'resolved': expression.resolved,
            'arguments': [
                _expr_summary(
                    argument,
                    project_root=project_root,
                    depth=depth + 1,
                )
                for argument in expression.arguments
            ],
            'type': _type_name(expression.value_type),
            'location': _location(expression.meta, project_root=project_root),
        }
        _attach_integer_safety(result, expression)
        return result
    if isinstance(expression, Opaque):
        return {
            'kind': 'opaque',
            'ast_kind': expression.ast_kind,
            'reason': expression.reason,
            'children': [
                _expr_summary(
                    child,
                    project_root=project_root,
                    depth=depth + 1,
                )
                for child in expression.children
            ],
            'location': _location(expression.meta, project_root=project_root),
        }
    return {'kind': 'unknown', 'reason': 'unrecognized-ir-expression'}


def _walk_expressions(value: object) -> tuple[object, ...]:
    found: list[object] = []
    if isinstance(value, (Assign, ExpressionStatement)):
        found.append(value.value)
    elif isinstance(value, Return):
        if value.value is not None:
            found.append(value.value)
    elif isinstance(value, If):
        found.append(value.condition)
    elif isinstance(value, Loop):
        for statement in value.initialization:
            found.extend(_walk_expressions(statement))
        if value.condition is not None:
            found.append(value.condition)
        found.extend(value.updates)
    elif isinstance(value, Launch):
        found.extend(value.grid)
        found.extend(value.block)
        found.extend((value.shared_memory, value.stream))
        found.extend(value.arguments)
    return tuple(found)


def _walk_ir(value: object) -> tuple[object, ...]:
    values: list[object] = []
    if isinstance(value, Function):
        values.extend(value.body)
    elif isinstance(
        value, (Assign, ExpressionStatement, Return, If, Loop, Launch)
    ):
        values.append(value)
        if isinstance(value, If):
            for statement in (*value.then_body, *value.else_body):
                values.extend(_walk_ir(statement))
        elif isinstance(value, Loop):
            for statement in value.initialization:
                values.extend(_walk_ir(statement))
            for statement in value.body:
                values.extend(_walk_ir(statement))
    return tuple(values)


def _all_expr_nodes(expression: object) -> tuple[object, ...]:
    result = [expression]
    if isinstance(expression, TensorQuery):
        result.extend(_all_expr_nodes(expression.tensor))
        if expression.index is not None:
            result.extend(_all_expr_nodes(expression.index))
    elif isinstance(expression, Binary):
        result.extend(_all_expr_nodes(expression.left))
        result.extend(_all_expr_nodes(expression.right))
    elif isinstance(expression, (Unary, Cast)):
        result.extend(_all_expr_nodes(expression.value))
    elif isinstance(expression, Call):
        for argument in expression.arguments:
            result.extend(_all_expr_nodes(argument))
    elif isinstance(expression, Opaque):
        for child in expression.children:
            result.extend(_all_expr_nodes(child))
    return tuple(result)


def _parameter_role(value_type: object) -> str:
    if isinstance(value_type, TensorType):
        return 'tensor'
    if isinstance(value_type, MachineIntegerType):
        return 'scalar-integer'
    if isinstance(value_type, BooleanType):
        return 'scalar-boolean'
    if isinstance(value_type, (UnknownType, MathIntegerType)):
        return 'unknown'
    return 'other'


def _call_name(function: str) -> str:
    return function.rsplit('::', 1)[-1].removeprefix('member:')


def _stable_id(prefix: str, value: object) -> str:
    return prefix + sha256_bytes(canonical_json(value))[:16]


def _model_call(
    expression: Call,
    *,
    project_root: Path,
    contracts: ContractIndex | None,
) -> dict[str, object]:
    short_name = _call_name(expression.function)
    contract = None
    if short_name == 'conditional':
        category = 'control-flow'
        contract = {
            'status': 'observed',
            'evidence_ids': (),
            'effects': (),
            'reason': '条件运算符由本地 IR 直接建模。',
        }
    elif short_name in _MEMORY_NAMES:
        category = 'memory'
    elif short_name in _SIZE_NAMES:
        category = 'shape-or-size'
    elif expression.resolved:
        category = 'dependency'
    else:
        category = 'unknown'
    if contract is None:
        binding = (
            contracts.bind(expression.function)
            if contracts is not None
            else None
        )
        contract = {
            'status': binding.status if binding is not None else 'unknown',
            'evidence_ids': binding.evidence_ids if binding is not None else (),
            'effects': binding.effects if binding is not None else (),
            'reason': binding.reason
            if binding is not None
            else '没有提供匹配的函数契约证据。',
        }
    return {
        'target': expression.function,
        'short_name': short_name,
        'resolved': expression.resolved,
        'contract_status': contract['status'],
        'contract_evidence_ids': list(contract['evidence_ids']),
        'contract_effects': [dict(item) for item in contract['effects']],
        'contract_reason': contract['reason'],
        'category': category,
        'argument_count': len(expression.arguments),
        'arguments': [
            _expr_summary(argument, project_root=project_root)
            for argument in expression.arguments
        ],
        'location': _location(expression.meta, project_root=project_root),
    }


def _is_integer_operation(expression: object) -> bool:
    if isinstance(expression, Binary):
        return is_arithmetic_operator(expression.operator)
    if isinstance(expression, Unary):
        return expression.operator in {'+', '-'}
    if isinstance(expression, Cast):
        return domain_for_type(expression.target_type) is not None
    return False


def _integer_operation_record(
    expression: object, *, project_root: Path
) -> dict[str, object] | None:
    if not _is_integer_operation(expression):
        return None
    summary = _expr_summary(expression, project_root=project_root)
    safety = summary.get('integer_safety')
    if not isinstance(safety, dict):
        return None
    location = summary.get('location')
    operation = {
        'kind': 'integer-range',
        'operator': (
            expression.operator
            if isinstance(expression, (Binary, Unary))
            else expression.cast_kind
            if isinstance(expression, Cast)
            else None
        ),
        'status': (
            'observed' if safety.get('status') == 'proved' else 'unknown'
        ),
        'observation': safety,
        'expression': summary,
        'location': location,
    }
    operation['operation_id'] = _stable_id(
        'integer-operation-',
        {
            'operator': operation['operator'],
            'location': location,
            'expression': summary,
        },
    )
    return operation


def _function_model(
    function: Function, *, project_root: Path
) -> dict[str, object]:
    parameters = [
        {
            'name': parameter.name,
            'type': _type_name(parameter.value_type),
            'role': _parameter_role(parameter.value_type),
            'location': _location(parameter.meta, project_root=project_root),
        }
        for parameter in function.parameters
    ]
    return {
        'name': function.name,
        'return_type': _type_name(function.return_type),
        'parameters': parameters,
        'location': _location(function.meta, project_root=project_root),
        'statement_count': len(_walk_ir(function)),
    }


_KERNEL_ROOT_ID = 'kernel-root'


def _source_callee_calls(
    source: dict[str, object],
) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []
    seen: set[str] = set()

    def add(
        target: object,
        resolved: object = True,
        signature: object = None,
    ) -> None:
        if not isinstance(target, str) or not target or target in seen:
            return
        seen.add(target)
        item: dict[str, object] = {
            'target': target,
            'resolved': resolved is True,
        }
        if isinstance(signature, str) and signature:
            item['signature'] = signature
        calls.append(item)

    effects = source.get('effects')
    if not isinstance(effects, dict):
        return calls
    raw_calls = effects.get('direct_calls')
    if isinstance(raw_calls, list):
        for item in raw_calls:
            if isinstance(item, dict):
                add(
                    item.get('target'),
                    item.get('resolved', True),
                    item.get('signature'),
                )
            else:
                add(item)
    for key in ('nested_targets', 'call_targets'):
        raw = effects.get(key)
        if isinstance(raw, list):
            for item in raw:
                add(item)
    return calls


def _source_target_name(
    source: dict[str, object],
    bindings: dict[str, tuple[dict[str, object], ...]] | None,
) -> str | None:
    for key in ('function', 'subject'):
        value = source.get(key)
        if isinstance(value, str) and value:
            return value
    evidence_id = source.get('evidence_id')
    if not isinstance(evidence_id, str) or not bindings:
        return None
    names = [
        key
        for key, items in bindings.items()
        if any(item.get('evidence_id') == evidence_id for item in items)
    ]
    identifiers = [
        name for name in names if '(' not in name and not name.startswith('<')
    ]
    pool = identifiers or names
    if not pool:
        return None
    return max(pool, key=lambda name: (name.count('::'), len(name)))


def _kernel_closure_inputs(
    entry: str,
    dependencies: list[dict[str, object]],
    sources: list[dict[str, object]],
    bindings: dict[str, tuple[dict[str, object], ...]] | None,
) -> tuple[
    tuple[str, dict[str, object]],
    list[tuple[str, dict[str, object]]],
    list[tuple[str, dict[str, object]]],
]:
    root_calls: list[dict[str, object]] = []
    for item in dependencies:
        if not isinstance(item, dict):
            root_calls.append({})
            continue
        call: dict[str, object] = {'resolved': item.get('resolved') is True}
        target = item.get('target')
        if isinstance(target, str):
            call['target'] = target
        signature = item.get('signature')
        if isinstance(signature, str) and signature:
            call['signature'] = signature
        root_calls.append(call)
    root_record: dict[str, object] = {
        'kind': 'function-model',
        'target': {'qualified_name': entry},
        'status': 'observed',
        'direct_calls': root_calls,
    }
    root = (_KERNEL_ROOT_ID, root_record)
    model_records: list[tuple[str, dict[str, object]]] = [root]
    evidence_records: list[tuple[str, dict[str, object]]] = []
    for source in sources:
        evidence_id = source.get('evidence_id')
        if not isinstance(evidence_id, str) or not evidence_id:
            continue
        name = _source_target_name(source, bindings)
        if name is None:
            continue
        status = source.get('status')
        if status not in {
            'observed',
            'incomplete',
            'unknown',
            'conflict',
        }:
            status = 'unknown'
        calls = _source_callee_calls(source)
        if source.get('boundary') == 'external':
            effects = source.get('effects')
            effect_record = dict(effects) if isinstance(effects, dict) else {}
            if 'direct_calls' not in effect_record:
                effect_record['direct_calls'] = calls
            record = {
                'kind': 'external-contract',
                'status': status,
                'function': name,
                'subject': name,
                'facts': {},
                'effects': effect_record,
                'missing_effects': [],
            }
            if status == 'observed':
                record['extraction_mode'] = 'deterministic'
            evidence_records.append((evidence_id, record))
            continue
        model_records.append(
            (
                evidence_id,
                {
                    'kind': 'function-model',
                    'target': {'qualified_name': name},
                    'status': status,
                    'direct_calls': calls,
                },
            )
        )
    return root, model_records, evidence_records


def _project_kernel_dependency_closure(
    closure: dict[str, object],
) -> dict[str, object]:
    gaps = closure.get('gaps')
    if not isinstance(gaps, list):
        gaps = []
    raw_nodes = closure.get('nodes')
    if not isinstance(raw_nodes, list):
        raw_nodes = []
    nodes: list[dict[str, object]] = []
    external_boundaries: list[dict[str, object]] = []
    for node in raw_nodes:
        if not isinstance(node, dict):
            continue
        if node.get('function_model') == _KERNEL_ROOT_ID:
            continue
        target = node.get('target')
        is_external = isinstance(node.get('contract_evidence'), str)
        reason = next(
            (
                str(item['message'])
                for item in gaps
                if isinstance(item, dict)
                and item.get('target') == target
                and isinstance(item.get('message'), str)
            ),
            None,
        )
        projected = dict(node)
        projected['boundary'] = 'external' if is_external else 'internal'
        if reason is not None:
            projected['reason'] = reason
        nodes.append(projected)
        if not is_external:
            continue
        boundary: dict[str, object] = {
            'target': target,
            'status': node.get('status'),
            'contract_evidence_ids': [node['contract_evidence']],
        }
        if reason is not None:
            boundary['reason'] = reason
        external_boundaries.append(boundary)
    return {
        'kind': closure.get('kind'),
        'status': closure.get('status'),
        'nodes': nodes,
        'gaps': gaps,
        'external_boundaries': external_boundaries,
    }


def _observe_kernel_dependency_closure(
    entry: str,
    dependencies: list[dict[str, object]],
    sources: list[dict[str, object]],
    bindings: dict[str, tuple[dict[str, object], ...]] | None,
) -> dict[str, object]:
    root, models, evidence = _kernel_closure_inputs(
        entry, dependencies, sources, bindings
    )
    return _project_kernel_dependency_closure(
        build_dependency_closure(root, models, evidence)
    )


def build_kernel_semantic_model(
    result: LoweringResult,
    *,
    source: Path,
    project_root: Path,
    target_dtype: str | None = None,
    contracts: ContractIndex | None = None,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Build a conservative model from an already lowered function."""
    root = project_root.resolve()
    try:
        relative_source = source.resolve().relative_to(root).as_posix()
    except ValueError:
        relative_source = source.as_posix()
    function = result.function
    statements = _walk_ir(function)
    expressions: list[object] = []
    for statement in statements:
        expressions.extend(_walk_expressions(statement))
    expression_nodes: list[object] = []
    for expression in expressions:
        expression_nodes.extend(_all_expr_nodes(expression))

    calls = [
        _model_call(expression, project_root=root, contracts=contracts)
        for expression in expression_nodes
        if isinstance(expression, Call)
    ]
    memory_ranges: list[dict[str, object]] = []
    seen_memory_ranges: set[str] = set()
    for call in calls:
        memory_range = summarize_memory_call(call)
        if memory_range is None:
            continue
        memory_range['memory_range_id'] = _stable_id(
            'memory-range-',
            {
                'target': memory_range['target'],
                'location': memory_range['location'],
                'bytes': memory_range['bytes'],
                'offset': memory_range['offset'],
            },
        )
        memory_range_id = str(memory_range['memory_range_id'])
        if memory_range_id in seen_memory_ranges:
            continue
        seen_memory_ranges.add(memory_range_id)
        memory_ranges.append(memory_range)
    integer_operations = []
    seen_integer_operations: set[str] = set()
    for expression in expression_nodes:
        operation = _integer_operation_record(expression, project_root=root)
        if operation is None:
            continue
        operation_id = str(operation['operation_id'])
        if operation_id in seen_integer_operations:
            continue
        seen_integer_operations.add(operation_id)
        integer_operations.append(operation)
    loop_summaries: list[dict[str, object]] = []
    loop_records_by_object: dict[int, dict[str, object]] = {}
    for loop_index, statement in enumerate(
        item for item in statements if isinstance(item, Loop)
    ):
        location = _location(statement.meta, project_root=root)
        summary = summarize_loop(
            statement,
            expression_summary=lambda expression: _expr_summary(
                expression, project_root=root
            ),
            location=location,
        )
        loop_id = _stable_id(
            'loop-',
            {
                'index': loop_index,
                'kind': statement.kind,
                'location': location,
            },
        )
        summary['loop_id'] = loop_id
        loop_summaries.append(summary)
        loop_records_by_object[id(statement)] = summary
    dependencies_by_target: dict[str, dict[str, object]] = {}
    for call in calls:
        target = str(call['target'])
        record = dependencies_by_target.setdefault(
            target,
            {
                'target': target,
                'resolved': True,
                'contract_status': call['contract_status'],
                'contract_evidence_ids': list(
                    call.get('contract_evidence_ids', [])
                ),
                'contract_effects': [
                    dict(item)
                    for item in call.get('contract_effects', [])
                    if isinstance(item, dict)
                ],
                'contract_reason': call.get('contract_reason'),
                'categories': set(),
                'call_count': 0,
                'locations': [],
            },
        )
        record['resolved'] = bool(record['resolved']) and bool(call['resolved'])
        record['contract_status'] = (
            'observed'
            if record['contract_status'] == 'observed'
            and call['contract_status'] == 'observed'
            else 'unknown'
        )
        evidence_ids = record['contract_evidence_ids']
        assert isinstance(evidence_ids, list)
        evidence_ids.extend(
            value
            for value in call.get('contract_evidence_ids', [])
            if value not in evidence_ids
        )
        effects = record['contract_effects']
        assert isinstance(effects, list)
        for effect in call.get('contract_effects', []):
            if isinstance(effect, dict) and effect not in effects:
                effects.append(dict(effect))
        if record['contract_status'] != 'observed':
            record['contract_reason'] = call.get('contract_reason')
        categories = record['categories']
        assert isinstance(categories, set)
        categories.add(str(call['category']))
        record['call_count'] = int(record['call_count']) + 1
        locations = record['locations']
        assert isinstance(locations, list)
        location = call['location']
        if isinstance(location, dict) and location not in locations:
            locations.append(location)
    dependencies = []
    for target in sorted(dependencies_by_target):
        record = dependencies_by_target[target]
        categories = record.pop('categories')
        assert isinstance(categories, set)
        record['categories'] = sorted(categories)
        locations = record['locations']
        assert isinstance(locations, list)
        locations.sort(
            key=lambda item: (
                item.get('path', ''),
                item.get('line') or 0,
                item.get('column') or 0,
            )
        )
        record['location'] = locations[0] if locations else None
        record['candidate_id'] = _stable_id(
            'dep-',
            {'target': target, 'locations': locations},
        )
        dependencies.append(record)
    contract_source_values = (
        contract_source_records(contracts) if contracts is not None else []
    )
    dependency_closure = (
        _observe_kernel_dependency_closure(
            function.name,
            dependencies,
            contract_source_values,
            None if contracts is None else contracts.bindings,
        )
        if dependencies
        else None
    )

    conditions: list[dict[str, object]] = []
    launches: list[dict[str, object]] = []
    memory_operations: list[dict[str, object]] = []
    condition_count = 0
    for statement in statements:
        if isinstance(statement, If):
            condition_count += 1
            conditions.append(
                {
                    'condition_id': f'condition-{condition_count:04d}',
                    'kind': 'if',
                    'expression': _expr_summary(
                        statement.condition, project_root=root
                    ),
                    'location': _location(statement.meta, project_root=root),
                }
            )
        elif isinstance(statement, Loop):
            loop_summary = loop_records_by_object.get(id(statement))
            condition_count += 1
            condition_record = {
                'condition_id': f'condition-{condition_count:04d}',
                'kind': statement.kind,
                'expression': (
                    _expr_summary(statement.condition, project_root=root)
                    if statement.condition is not None
                    else None
                ),
                'location': _location(statement.meta, project_root=root),
            }
            if loop_summary is not None:
                condition_record['loop_summary_id'] = loop_summary['loop_id']
            conditions.append(condition_record)
        elif isinstance(statement, Launch):
            launch = {
                'kernel': statement.kernel,
                'grid': [
                    _expr_summary(item, project_root=root)
                    for item in statement.grid
                ],
                'block': [
                    _expr_summary(item, project_root=root)
                    for item in statement.block
                ],
                'shared_memory': _expr_summary(
                    statement.shared_memory, project_root=root
                ),
                'stream': _expr_summary(statement.stream, project_root=root),
                'arguments': [
                    _expr_summary(item, project_root=root)
                    for item in statement.arguments
                ],
                'location': _location(statement.meta, project_root=root),
            }
            launch['launch_id'] = _stable_id(
                'launch-',
                {
                    'index': len(launches),
                    'kernel': launch['kernel'],
                    'location': launch['location'],
                },
            )
            launches.append(launch)
    for call in calls:
        if call['category'] == 'memory':
            memory_operations.append(call)
    thread_index_expressions = [
        _expr_summary(expression, project_root=root)
        for expression in expression_nodes
    ]
    launch_contracts = [
        summarize_launch(launch, thread_indices=thread_index_expressions)
        for launch in launches
    ]

    parameter_usage: list[dict[str, object]] = []
    for parameter in function.parameters:
        name = parameter.name
        use_count = sum(
            1
            for expression in expression_nodes
            if isinstance(expression, Variable) and expression.name == name
        )
        query_count = sum(
            1
            for expression in expression_nodes
            if isinstance(expression, TensorQuery)
            and any(
                isinstance(node, Variable) and node.name == name
                for node in _all_expr_nodes(expression.tensor)
            )
        )
        parameter_record: dict[str, object] = {
            'name': name,
            'type': _type_name(parameter.value_type),
            'role': _parameter_role(parameter.value_type),
            'use_count': use_count,
            'tensor_query_count': query_count,
            'shape': {
                'status': 'observed' if query_count else 'unknown',
                'query_count': query_count,
            },
            'dtype': {
                'status': 'unknown',
                'reason': 'normalized AST 没有运行时 Tensor dtype 绑定。',
            },
            'bytes': {
                'status': 'unknown',
                'reason': '字节数需要 dtype、shape 和调用约定共同证明。',
            },
            'offset': {
                'status': 'unknown',
                'reason': '偏移需要指针/stride 语义和所有路径共同证明。',
            },
        }
        bounds = _integer_bounds(parameter.value_type)
        if bounds is not None:
            parameter_record['range'] = bounds
        parameter_usage.append(parameter_record)
    shape_queries = [
        _expr_summary(expression, project_root=root)
        for expression in expression_nodes
        if isinstance(expression, TensorQuery)
        or (
            isinstance(expression, Call)
            and _call_name(expression.function) in _SIZE_NAMES
        )
    ]
    byte_offset_calls = [
        call
        for call in calls
        if any(
            token in str(call['short_name']).lower()
            for token in ('byte', 'offset', 'stride')
        )
    ]

    gaps: list[dict[str, object]] = []
    for dependency in dependencies:
        if dependency['resolved'] is False:
            gaps.append(
                {
                    'code': 'kernel-model-unresolved-call',
                    'message': '调用目标未能从 AST 唯一解析。',
                    'target': dependency['target'],
                }
            )
    for operation in integer_operations:
        if operation['status'] != 'observed':
            gaps.append(
                {
                    'code': 'kernel-model-integer-range-unknown',
                    'message': '整数运算的范围或溢出条件尚未证明。',
                    'operation_id': operation['operation_id'],
                }
            )
    for memory_range in memory_ranges:
        for field, code, message in (
            (
                'bytes',
                'kernel-model-memory-bytes-unknown',
                '内存 bytes 范围尚未证明。',
            ),
            (
                'offset',
                'kernel-model-memory-offset-unknown',
                '内存 offset 范围尚未证明。',
            ),
        ):
            evidence = memory_range.get(field)
            if (
                not isinstance(evidence, dict)
                or evidence.get('status') != 'observed'
            ):
                gaps.append(
                    {
                        'code': code,
                        'message': message,
                        'memory_range_id': memory_range['memory_range_id'],
                    }
                )
    if isinstance(dependency_closure, dict):
        for closure_gap in dependency_closure.get('gaps', []):
            if isinstance(closure_gap, dict):
                gaps.append(
                    {
                        'code': f'kernel-model-{closure_gap.get("code", "dependency-gap")}',
                        'message': closure_gap.get('message'),
                        'target': closure_gap.get('target'),
                    }
                )
    for launch_contract in launch_contracts:
        geometry = launch_contract.get('geometry')
        if isinstance(geometry, dict):
            for dimension in (
                *geometry.get('grid', []),
                *geometry.get('block', []),
            ):
                if (
                    isinstance(dimension, dict)
                    and dimension.get('status') != 'observed'
                ):
                    gaps.append(
                        {
                            'code': 'kernel-model-launch-dimension-unknown',
                            'message': 'launch grid/block 维度尚未证明为正数。',
                            'launch_id': launch_contract['launch_id'],
                        }
                    )
        for index in launch_contract.get('thread_indices', []):
            if isinstance(index, dict) and index.get('status') != 'observed':
                gaps.append(
                    {
                        'code': 'kernel-model-thread-index-unknown',
                        'message': 'thread/block index 与 launch geometry 的覆盖关系尚未证明。',
                        'launch_id': launch_contract['launch_id'],
                        'index': index.get('name'),
                    }
                )
    for loop_summary in loop_summaries:
        bound = loop_summary.get('iteration_bound')
        if not isinstance(bound, dict) or bound.get('status') != 'observed':
            gaps.append(
                {
                    'code': 'kernel-model-loop-bound-unknown',
                    'message': '循环有限迭代上界尚未证明。',
                    'loop_id': loop_summary['loop_id'],
                }
            )
        invariants = loop_summary.get('invariants')
        if isinstance(invariants, list):
            for invariant in invariants:
                if (
                    isinstance(invariant, dict)
                    and invariant.get('status') != 'observed'
                ):
                    gaps.append(
                        {
                            'code': 'kernel-model-loop-invariant-unknown',
                            'message': '循环归纳不变量尚未证明。',
                            'loop_id': loop_summary['loop_id'],
                            'kind': invariant.get('kind'),
                        }
                    )
    if result.opaque_ast_kind_counts:
        gaps.append(
            {
                'code': 'kernel-model-opaque-expression',
                'message': 'Kernel 模型包含无法结构化表达的 AST 节点。',
                'kinds': sorted(result.opaque_ast_kind_counts),
            }
        )
    if result.unaccounted_ast_kind_counts:
        gaps.append(
            {
                'code': 'kernel-model-unaccounted-node',
                'message': 'Kernel 模型存在没有 lowering 归属的 AST 节点。',
                'kinds': sorted(result.unaccounted_ast_kind_counts),
            }
        )
    model = {
        'schema_version': KERNEL_SEMANTIC_SCHEMA_VERSION,
        'analysis_format': 'generic-kernel-semantic-model-v1',
        'source': relative_source,
        'entry': function.name,
        'function': _function_model(function, project_root=root),
        'inputs': parameter_usage,
        'observations': {
            'shape_queries': shape_queries,
            'byte_offset_calls': byte_offset_calls,
            'integer_operations': integer_operations,
            'memory_ranges': memory_ranges,
            'launch_contracts': launch_contracts,
            'loop_summaries': loop_summaries,
            'dtype': {
                'status': 'observed' if target_dtype else 'unknown',
                'value': target_dtype,
                'source': 'target-metadata' if target_dtype else None,
                'reason': (
                    None
                    if target_dtype
                    else 'dtype 由 Kernel 注册和调用输入共同决定，当前 AST 没有完整绑定。'
                ),
            },
        },
        'dependencies': dependencies,
        'contract_sources': contract_source_values,
        'conditions': conditions,
        'memory_operations': memory_operations,
        'launches': launches,
        'summary': {
            'dependency_count': len(dependencies),
            'condition_count': len(conditions),
            'memory_operation_count': len(memory_operations),
            'launch_count': len(launches),
            'integer_operation_count': len(integer_operations),
            'memory_range_count': len(memory_ranges),
            'launch_contract_count': len(launch_contracts),
            'loop_count': len(loop_summaries),
            'loop_bound_count': sum(
                1
                for item in loop_summaries
                if isinstance(item.get('iteration_bound'), dict)
                and item['iteration_bound'].get('status') == 'observed'
            ),
            'loop_invariant_count': sum(
                len(item.get('invariants', []))
                for item in loop_summaries
                if isinstance(item.get('invariants'), list)
            ),
            'dependency_closure_count': (
                len(dependency_closure.get('nodes', []))
                if isinstance(dependency_closure, dict)
                else 0
            ),
            'unresolved_dependency_count': sum(
                1 for item in dependencies if item['resolved'] is False
            ),
        },
        'coverage': {
            'complete': not gaps,
            'lowering_status': (
                'complete'
                if not result.opaque_ast_kind_counts
                and not result.unaccounted_ast_kind_counts
                else 'partial'
            ),
            'unknown_values_are_preserved': True,
        },
        'gaps': gaps,
    }
    if dependency_closure is not None:
        model['observations']['dependency_closure'] = dependency_closure
    return model, gaps


def model_from_lowering(
    result: LoweringResult, *, source: Path, project_root: Path
) -> dict[str, object]:
    model, _ = build_kernel_semantic_model(
        result, source=source, project_root=project_root
    )
    return model
