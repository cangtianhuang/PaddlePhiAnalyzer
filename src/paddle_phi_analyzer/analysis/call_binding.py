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

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..frontend.entry_ast import called_target, referenced_names, walk_nodes

_CALL_KINDS = {
    'CallExpr',
    'CXXMemberCallExpr',
    'CXXConstructExpr',
    'CXXOperatorCallExpr',
}
_WRAPPERS = {
    'CStyleCastExpr',
    'CXXFunctionalCastExpr',
    'CXXStaticCastExpr',
    'ExprWithCleanups',
    'ImplicitCastExpr',
    'MaterializeTemporaryExpr',
    'ParenExpr',
}
_INTEGER_TYPES = {
    'char',
    'signed char',
    'unsigned char',
    'short',
    'unsigned short',
    'int',
    'unsigned int',
    'long',
    'unsigned long',
    'long long',
    'unsigned long long',
    'int8_t',
    'uint8_t',
    'int16_t',
    'uint16_t',
    'int32_t',
    'uint32_t',
    'int64_t',
    'uint64_t',
    'ptrdiff_t',
    'size_type',
    'std::ptrdiff_t',
    'std::size_t',
    'std::streamsize',
    'streamsize',
}
_FLOAT_TYPES = {'float', 'double', 'long double'}


class CallBindingError(ValueError):
    pass


def _children(node: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    children = node.get('children')
    if not isinstance(children, list) or not all(
        isinstance(child, dict) for child in children
    ):
        raise CallBindingError('AST 的 children 结构无效')
    return tuple(children)


def _type(node: dict[str, Any]) -> str | None:
    value = node.get('type_name')
    return value if isinstance(value, str) and value else None


def expression_text(node: dict[str, Any], depth: int = 0) -> str:
    if depth >= 10:
        return f'<{node.get("kind", "Unknown")}>'
    kind = node.get('kind')
    children = _children(node)
    if kind == 'DeclRefExpr':
        value = node.get('referenced_name') or node.get('name')
        return str(value) if value else '<unnamed>'
    if kind == 'MemberExpr':
        base = expression_text(children[0], depth + 1) if children else ''
        name = node.get('name') or '<member>'
        return f'{base}.{name}' if base else str(name)
    if isinstance(kind, str) and kind.endswith('Literal'):
        value = node.get('value')
        return str(value).lower() if value is not None else kind
    if kind == 'UnaryOperator' and children:
        return f'{node.get("opcode") or "?"}{expression_text(children[0], depth + 1)}'
    if (
        kind in {'BinaryOperator', 'CompoundAssignOperator'}
        and len(children) == 2
    ):
        return (
            f'{expression_text(children[0], depth + 1)} '
            f'{node.get("opcode") or "?"} '
            f'{expression_text(children[1], depth + 1)}'
        )
    if kind == 'ConditionalOperator' and len(children) == 3:
        return (
            f'{expression_text(children[0], depth + 1)} ? '
            f'{expression_text(children[1], depth + 1)} : '
            f'{expression_text(children[2], depth + 1)}'
        )
    if kind == 'InitListExpr':
        return (
            '{'
            + ', '.join(expression_text(child, depth + 1) for child in children)
            + '}'
        )
    if kind in _WRAPPERS and children:
        return expression_text(children[0], depth + 1)
    if kind in _CALL_KINDS:
        name = _call_name(node)
        _, arguments = _receiver_and_arguments(node)
        return (
            f'{name}('
            + ', '.join(
                expression_text(child, depth + 1) for child in arguments
            )
            + ')'
        )
    name = node.get('name')
    if isinstance(name, str) and name:
        return name
    if len(children) == 1:
        return expression_text(children[0], depth + 1)
    return f'<{kind or "Unknown"}>'


def _call_name(node: dict[str, Any]) -> str:
    if node.get('kind') == 'CXXConstructExpr':
        value = _type(node)
        return value or '<constructor>'
    name, _ = called_target(node)
    return name or '<unknown>'


def _receiver_and_arguments(
    node: dict[str, Any],
) -> tuple[dict[str, Any] | None, tuple[dict[str, Any], ...]]:
    children = _children(node)
    kind = node.get('kind')
    if kind == 'CXXConstructExpr':
        return None, children
    if kind == 'CXXMemberCallExpr':
        if not children:
            return None, ()
        member = next(
            (
                item
                for item in walk_nodes(children[0])
                if item.get('kind') == 'MemberExpr'
            ),
            None,
        )
        receiver_children = _children(member) if member is not None else ()
        receiver = receiver_children[0] if receiver_children else None
        return receiver, children[1:]
    return None, children[1:] if children else ()


def _relative_location(
    node: dict[str, Any], paddle_root: Path
) -> dict[str, object] | None:
    value = node.get('location')
    if not isinstance(value, dict):
        return None
    path = value.get('file')
    line = value.get('line')
    column = value.get('column')
    if (
        not isinstance(path, str)
        or not isinstance(line, int)
        or not isinstance(column, int)
    ):
        return None
    try:
        relative = Path(path).resolve().relative_to(paddle_root.resolve())
    except ValueError as error:
        raise CallBindingError(f'调用位置不属于固定 Paddle：{path}') from error
    return {'path': relative.as_posix(), 'line': line, 'column': column}


def _matches_name(node: dict[str, Any], function: str) -> bool:
    if node.get('kind') == 'CXXConstructExpr':
        expected = function.removesuffix('::<constructor>')
        actual = _type(node) or ''
        return actual == expected or actual.endswith(f'::{expected}')
    actual = _call_name(node)
    return (
        actual == function
        or actual.rsplit('::', 1)[-1] == function.rsplit('::', 1)[-1]
    )


def _call_payload(
    node: dict[str, Any], *, paddle_root: Path
) -> dict[str, object]:
    receiver, arguments = _receiver_and_arguments(node)
    return {
        'kind': node.get('kind'),
        'location': _relative_location(node, paddle_root),
        'result_type': _type(node),
        'receiver': (
            {
                'expression': expression_text(receiver),
                'referenced_names': list(referenced_names(receiver)),
                'source_type': _type(receiver),
            }
            if receiver is not None
            else None
        ),
        'arguments': [
            {
                'index': index,
                'expression': expression_text(argument),
                'referenced_names': list(referenced_names(argument)),
                'source_type': _type(argument),
            }
            for index, argument in enumerate(arguments)
        ],
        'resolved_callee': called_target(node)[1]
        if node.get('kind') != 'CXXConstructExpr'
        else True,
    }


def _quality(call: dict[str, object]) -> tuple[int, int]:
    values = [call.get('result_type')]
    arguments = call.get('arguments')
    if isinstance(arguments, list):
        values.extend(
            item.get('source_type')
            for item in arguments
            if isinstance(item, dict)
        )
    concrete = sum(
        isinstance(value, str) and 'dependent type' not in value
        for value in values
    )
    return concrete, int(call.get('resolved_callee') is True)


def _normalize_type(value: object) -> str | None:
    if (
        not isinstance(value, str)
        or not value
        or value == '<unknown>'
        or (value.startswith('<') and value.endswith('>'))
    ):
        return None
    return ' '.join(value.replace('&', ' & ').split())


def _model_return_type(function: dict[str, Any]) -> object:
    """Read a stable return contract, falling back to the persisted signature."""
    if 'return_type' in function:
        return function.get('return_type')
    signature = function.get('signature')
    if not isinstance(signature, str):
        return None
    marker = signature.find('(')
    if marker <= 0:
        return None
    return signature[:marker].strip()


def _type_match(
    source: object,
    target: object,
    *,
    source_template_parameters: tuple[str, ...] = (),
    target_template_parameters: tuple[str, ...] = (),
) -> str:
    source_type = _normalize_type(source)
    target_type = _normalize_type(target)
    if source_type is None or target_type is None:
        return 'unknown'
    if source_type == target_type:
        return 'exact'
    source_base = source_type.replace('const ', '').replace(' &', '').strip()
    target_base = target_type.replace('const ', '').replace(' &', '').strip()
    if (
        source_base in source_template_parameters
        or target_base in target_template_parameters
    ):
        return 'unknown'
    if source_base == target_base or (
        ('::' not in source_base or '::' not in target_base)
        and source_base.rsplit('::', 1)[-1] == target_base.rsplit('::', 1)[-1]
    ):
        return 'implicit'
    if source_base in _INTEGER_TYPES and target_base in _INTEGER_TYPES:
        return 'implicit'
    if source_base in _FLOAT_TYPES and target_base in _FLOAT_TYPES:
        return 'implicit'
    if source_base in _INTEGER_TYPES and target_base in _FLOAT_TYPES:
        return 'implicit'
    return 'none'


def _template_specificity(
    arguments: list[dict[str, object]],
    function: dict[str, Any],
    source_template_parameters: tuple[str, ...],
) -> int:
    parameters = function.get('parameters')
    if not isinstance(parameters, list):
        return 0
    target_templates = {
        value
        for value in function.get('template_parameters', [])
        if isinstance(value, str) and value
    }
    count = 0
    for argument, parameter in zip(arguments, parameters, strict=True):
        if not isinstance(parameter, dict):
            continue
        source_type = _normalize_type(argument.get('source_type')) or ''
        target_type = _normalize_type(parameter.get('type')) or ''
        source_base = (
            source_type.replace('const ', '').replace(' &', '').strip()
        )
        target_base = (
            target_type.replace('const ', '').replace(' &', '').strip()
        )
        if (
            source_base in source_template_parameters
            and target_base in target_templates
        ):
            count += 1
    return count


def locate_calls(
    root: dict[str, Any],
    *,
    paddle_root: Path,
    function: str,
    locations: list[dict[str, object]],
) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []
    for expected in locations:
        matches = []
        for node in walk_nodes(root):
            if node.get('kind') not in _CALL_KINDS or not _matches_name(
                node, function
            ):
                continue
            if _relative_location(node, paddle_root) == expected:
                matches.append(_call_payload(node, paddle_root=paddle_root))
        if not matches:
            calls.append(
                {
                    'location': expected,
                    'status': 'unavailable',
                    'reason': '固定 AST 中没有找到该调用位置。',
                    'alternatives': [],
                }
            )
            continue
        best_quality = max(_quality(item) for item in matches)
        best = [item for item in matches if _quality(item) == best_quality]
        identities: dict[tuple[object, ...], dict[str, object]] = {}
        for item in best:
            receiver = item.get('receiver')
            receiver_text = (
                receiver.get('expression')
                if isinstance(receiver, dict)
                else None
            )
            arguments = item.get('arguments')
            argument_text = (
                tuple(
                    argument.get('expression')
                    for argument in arguments
                    if isinstance(argument, dict)
                )
                if isinstance(arguments, list)
                else ()
            )
            identities[(receiver_text, argument_text)] = item
        if len(identities) != 1:
            calls.append(
                {
                    'location': expected,
                    'status': 'ambiguous',
                    'reason': '同一源码位置存在多个不同的调用解释。',
                    'alternatives': list(identities.values()),
                }
            )
            continue
        selected = next(iter(identities.values()))
        calls.append(
            {
                **selected,
                'status': 'located',
                'equivalent_ast_nodes': len(best),
            }
        )
    return calls


def bind_call_parameters(
    call: dict[str, object],
    functions: list[dict[str, Any]],
    *,
    source_template_parameters: tuple[str, ...] = (),
) -> dict[str, object]:
    if call.get('status') != 'located':
        return call
    arguments = call.get('arguments')
    if not isinstance(arguments, list):
        raise CallBindingError('调用记录缺少参数数组')
    result_type = call.get('result_type')
    arity_matches = [
        function
        for function in functions
        if isinstance(function.get('parameters'), list)
        and len(function['parameters']) == len(arguments)
    ]
    if not arity_matches:
        return {
            **call,
            'status': 'arguments_only',
            'callee_models': [],
            'return_binding': {
                'status': 'unknown',
                'source_type': result_type,
                'return_types': [],
                'type_match': 'unknown',
            },
            'reason': '已恢复实参，但被调函数模型没有同参数数量的定义。',
        }
    typed_matches = []
    for function in arity_matches:
        parameters = function.get('parameters')
        if not isinstance(parameters, list):
            continue
        arguments_match = True
        for argument, parameter in zip(arguments, parameters, strict=True):
            if not isinstance(argument, dict) or not isinstance(
                parameter, dict
            ):
                arguments_match = False
                break
            if (
                _type_match(
                    argument.get('source_type'),
                    parameter.get('type'),
                    source_template_parameters=source_template_parameters,
                    target_template_parameters=tuple(
                        value
                        for value in function.get('template_parameters', [])
                        if isinstance(value, str) and value
                    ),
                )
                == 'none'
            ):
                arguments_match = False
                break
        if arguments_match:
            typed_matches.append(function)
    if typed_matches:
        arity_matches = typed_matches
    else:
        return {
            **call,
            'status': 'arguments_only',
            'callee_models': [],
            'return_binding': {
                'status': 'unknown',
                'source_type': result_type,
                'return_types': [
                    _model_return_type(function) for function in arity_matches
                ],
                'type_match': 'unknown',
            },
            'reason': '调用实参与函数模型参数类型不兼容。',
        }
    return_kinds = [
        _type_match(
            result_type,
            _model_return_type(function),
            source_template_parameters=source_template_parameters,
            target_template_parameters=tuple(
                value
                for value in function.get('template_parameters', [])
                if isinstance(value, str) and value
            ),
        )
        for function in arity_matches
    ]
    if result_type is not None and return_kinds:
        compatible = [
            (function, kind)
            for function, kind in zip(arity_matches, return_kinds, strict=True)
            if kind != 'none'
        ]
        if not compatible:
            return {
                **call,
                'status': 'arguments_only',
                'callee_models': [],
                'return_binding': {
                    'status': 'incompatible',
                    'source_type': result_type,
                    'return_types': [
                        _model_return_type(function)
                        for function in arity_matches
                    ],
                    'type_match': 'none',
                },
                'reason': '调用结果类型与函数模型返回类型不兼容。',
            }
        best_return_score = max(
            {'exact': 2, 'implicit': 1, 'unknown': 0}[kind]
            for _, kind in compatible
        )
        arity_matches = [
            function
            for function, kind in compatible
            if {'exact': 2, 'implicit': 1, 'unknown': 0}[kind]
            == best_return_score
        ]
        return_kinds = [
            _type_match(
                result_type,
                _model_return_type(function),
                source_template_parameters=source_template_parameters,
                target_template_parameters=tuple(
                    value
                    for value in function.get('template_parameters', [])
                    if isinstance(value, str) and value
                ),
            )
            for function in arity_matches
        ]
    if len(arity_matches) > 1 and source_template_parameters:
        specificity = [
            (
                _template_specificity(
                    arguments, function, source_template_parameters
                ),
                function,
            )
            for function in arity_matches
        ]
        best_specificity = max(item[0] for item in specificity)
        if best_specificity:
            arity_matches = [
                function
                for score, function in specificity
                if score == best_specificity
            ]
    return_kinds = [
        _type_match(
            result_type,
            _model_return_type(function),
            source_template_parameters=source_template_parameters,
            target_template_parameters=tuple(
                value
                for value in function.get('template_parameters', [])
                if isinstance(value, str) and value
            ),
        )
        for function in arity_matches
    ]
    parameter_layouts = {
        tuple(
            (
                str(parameter.get('name')),
                str(parameter.get('type')),
            )
            for parameter in function['parameters']
            if isinstance(parameter, dict)
        )
        for function in arity_matches
    }
    name_layouts = {
        tuple(item[0] for item in layout) for layout in parameter_layouts
    }
    if len(name_layouts) != 1:
        return {
            **call,
            'status': 'ambiguous',
            'callee_models': [
                function.get('model_id') for function in arity_matches
            ],
            'reason': '多个同参数数量的函数模型使用了不同参数顺序。',
        }
    names = next(iter(name_layouts))
    type_options = [
        sorted(
            {
                str(function['parameters'][index].get('type'))
                for function in arity_matches
                if isinstance(function['parameters'][index], dict)
            }
        )
        for index in range(len(arguments))
    ]
    bound_arguments = []
    for index, argument in enumerate(arguments):
        assert isinstance(argument, dict)
        match_kinds = sorted(
            {
                _type_match(
                    argument.get('source_type'),
                    function['parameters'][index].get('type'),
                    source_template_parameters=source_template_parameters,
                    target_template_parameters=tuple(
                        value
                        for value in function.get('template_parameters', [])
                        if isinstance(value, str) and value
                    ),
                )
                for function in arity_matches
                if isinstance(function['parameters'][index], dict)
            }
        )
        bound_arguments.append(
            {
                **argument,
                'parameter_name': names[index],
                'parameter_types': type_options[index],
                'type_match': (
                    match_kinds[0] if len(match_kinds) == 1 else 'ambiguous'
                ),
                'status': 'bound',
            }
        )
    return {
        **call,
        'status': 'bound',
        'arguments': bound_arguments,
        'callee_models': [
            {
                'model_id': function.get('model_id'),
                'signature': function.get('signature'),
            }
            for function in arity_matches
        ],
        'return_binding': {
            'status': (
                'unknown'
                if (
                    not isinstance(result_type, str)
                    or not result_type
                    or all(kind == 'unknown' for kind in return_kinds)
                )
                else 'ambiguous'
                if len(arity_matches) != 1
                else 'bound'
            ),
            'source_type': result_type,
            'return_types': [
                _model_return_type(function) for function in arity_matches
            ],
            'type_match': (
                'unknown'
                if return_kinds
                and all(kind == 'unknown' for kind in return_kinds)
                else return_kinds[0]
                if len(return_kinds) == 1
                else 'ambiguous'
            ),
        },
    }


def bind_argument_type_sets(
    argument_type_sets: object,
    functions: list[dict[str, Any]],
    *,
    result_type_sets: object = None,
    source_template_parameters: tuple[str, ...] = (),
) -> list[dict[str, object]]:
    """Bind persisted call argument types to candidate function models.

    Dependency artifacts intentionally persist types rather than replaying an
    AST. This keeps binding deterministic while retaining enough information
    to prove arity, parameter correspondence, and (when supplied) result
    correspondence.
    """
    if not isinstance(argument_type_sets, list):
        return []
    bindings: list[dict[str, object]] = []
    for index, values in enumerate(argument_type_sets):
        if not isinstance(values, list) or not all(
            isinstance(value, str) and value for value in values
        ):
            bindings.append(
                {
                    'call_index': index,
                    'status': 'unavailable',
                    'reason': '调用记录缺少完整实参类型。',
                }
            )
            continue
        call = {
            'status': 'located',
            'result_type': (
                result_type_sets[index]
                if isinstance(result_type_sets, list)
                and index < len(result_type_sets)
                else None
            ),
            'arguments': [
                {
                    'index': argument_index,
                    'expression': f'<argument-{argument_index}>',
                    'source_type': value,
                }
                for argument_index, value in enumerate(values)
            ],
        }
        binding = bind_call_parameters(
            call,
            functions,
            source_template_parameters=source_template_parameters,
        )
        bindings.append({'call_index': index, **binding})
    return bindings
