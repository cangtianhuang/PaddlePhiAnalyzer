"""Generic, conservative semantic facts for one Kernel function.

The model deliberately describes observed IR facts instead of proving a
Kernel property.  Unknown calls, opaque expressions, and unsupported paths
remain visible in ``gaps`` so callers can keep the result at ``unknown``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .contracts import ContractIndex, contract_source_records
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
from .lowering import LoweringResult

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
    if not isinstance(value, MachineIntegerType):
        return None
    if value.signed:
        return {
            'min': -(1 << (value.bits - 1)),
            'max': (1 << (value.bits - 1)) - 1,
        }
    return {'min': 0, 'max': (1 << value.bits) - 1}


def _expression_bounds(expression: object) -> dict[str, int] | None:
    if isinstance(expression, IntegerLiteral):
        return {'min': expression.value, 'max': expression.value}
    if isinstance(expression, Variable):
        return _integer_bounds(expression.value_type)
    if isinstance(expression, Cast):
        source = _expression_bounds(expression.value)
        target = _integer_bounds(expression.target_type)
        if source is None or target is None:
            return None
        if source['min'] < target['min'] or source['max'] > target['max']:
            return None
        return source
    if isinstance(expression, Unary):
        value = _expression_bounds(expression.value)
        if value is None:
            return None
        if expression.operator == '-':
            result = {'min': -value['max'], 'max': -value['min']}
        else:
            result = value
        target = _integer_bounds(expression.value_type)
        if (
            target is None
            or result['min'] < target['min']
            or result['max'] > target['max']
        ):
            return None
        return result
    if isinstance(expression, Binary):
        left = _expression_bounds(expression.left)
        right = _expression_bounds(expression.right)
        if left is None or right is None:
            return None
        operator = expression.operator
        if operator == '+':
            result = {
                'min': left['min'] + right['min'],
                'max': left['max'] + right['max'],
            }
        elif operator == '-':
            result = {
                'min': left['min'] - right['max'],
                'max': left['max'] - right['min'],
            }
        elif operator == '*':
            values = [
                left['min'] * right['min'],
                left['min'] * right['max'],
                left['max'] * right['min'],
                left['max'] * right['max'],
            ]
            result = {'min': min(values), 'max': max(values)}
        elif operator in {'/', '%'}:
            if right['min'] <= 0 <= right['max']:
                return None
            values = [
                left['min'] // right['min'],
                left['min'] // right['max'],
                left['max'] // right['min'],
                left['max'] // right['max'],
            ]
            result = {'min': min(values), 'max': max(values)}
        else:
            return None
        target = _integer_bounds(expression.value_type)
        if (
            target is None
            or result['min'] < target['min']
            or result['max'] > target['max']
        ):
            return None
        return result
    return None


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
        result['range'] = {'min': expression.value, 'max': expression.value}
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
        bounds = _expression_bounds(expression)
        if bounds is not None:
            result['range'] = bounds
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
        bounds = _expression_bounds(expression)
        if bounds is not None:
            result['range'] = bounds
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
        bounds = _expression_bounds(expression)
        if bounds is not None:
            result['range'] = bounds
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
        bounds = _expression_bounds(expression)
        if bounds is not None:
            result['range'] = bounds
        return result
    if isinstance(expression, Call):
        return {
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
        if value.condition is not None:
            found.append(value.condition)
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
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        separators=(',', ':'),
        sort_keys=True,
    ).encode('utf-8')
    return prefix + hashlib.sha256(encoded).hexdigest()[:16]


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
            condition_count += 1
            conditions.append(
                {
                    'condition_id': f'condition-{condition_count:04d}',
                    'kind': statement.kind,
                    'expression': (
                        _expr_summary(statement.condition, project_root=root)
                        if statement.condition is not None
                        else None
                    ),
                    'location': _location(statement.meta, project_root=root),
                }
            )
        elif isinstance(statement, Launch):
            launches.append(
                {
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
                    'stream': _expr_summary(
                        statement.stream, project_root=root
                    ),
                    'arguments': [
                        _expr_summary(item, project_root=root)
                        for item in statement.arguments
                    ],
                    'location': _location(statement.meta, project_root=root),
                }
            )
    for call in calls:
        if call['category'] == 'memory':
            memory_operations.append(call)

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
        'contract_sources': (
            contract_source_records(contracts) if contracts is not None else []
        ),
        'conditions': conditions,
        'memory_operations': memory_operations,
        'launches': launches,
        'summary': {
            'dependency_count': len(dependencies),
            'condition_count': len(conditions),
            'memory_operation_count': len(memory_operations),
            'launch_count': len(launches),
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
    return model, gaps


def model_from_lowering(
    result: LoweringResult, *, source: Path, project_root: Path
) -> dict[str, object]:
    model, _ = build_kernel_semantic_model(
        result, source=source, project_root=project_root
    )
    return model
