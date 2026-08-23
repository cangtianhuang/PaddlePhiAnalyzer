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

import hashlib
import json
import re
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..frontend.clang_ast import (
    AstNode,
    AstParseError,
    AstUnit,
    ClangAstFrontend,
)
from ..frontend.compile_db import (
    NormalizedCommand,
    load_compilation_database,
    normalize_nvcc_command,
)
from ..frontend.recipe import command_fingerprint
from .lowering import lower_ast_function

_FUNCTION_KINDS = {
    'FunctionDecl',
    'CXXMethodDecl',
    'CXXConstructorDecl',
    'CXXConversionDecl',
}
_EXTERNAL_CONTRACTS = {
    'std::ifstream::<constructor>': (
        ('path', 'const std::string &'),
        ('mode', 'std::ios::openmode'),
    ),
    'read': (
        ('buffer', 'char *'),
        ('count', 'std::streamsize'),
    ),
    'resize': (('count', 'size_type'),),
    'data': (),
}
_EXTERNAL_RETURN_TYPES = {
    'std::ifstream::<constructor>': 'std::ifstream',
    'resize': 'void',
}


class FunctionModelError(ValueError):
    """Failure while building a function model from source evidence."""


@dataclass(frozen=True)
class FunctionModelProfile:
    """The fixed toolchain values required by the function modeler."""

    profile_id: str
    fingerprint: str
    clang: Path
    clang_version: str
    cuda_version: str
    cuda_root: Path
    include_dirs: tuple[Path, ...]


@dataclass(frozen=True)
class FunctionModelContext:
    """Small, domain-neutral input required to build one function model."""

    output_directory: Path
    paddle_root: Path
    entry_source: Path
    build_directory: Path
    source_record: dict[str, Any]
    candidate_id: str
    function: str
    profile: FunctionModelProfile
    gap_prefix: str
    nested_reason: str


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stable_id(prefix: str, *values: object) -> str:
    payload = json.dumps(
        values,
        ensure_ascii=False,
        separators=(',', ':'),
    ).encode()
    return f'{prefix}-{hashlib.sha256(payload).hexdigest()[:16]}'


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )


def _source_definitions(record: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    sources = record.get('sources')
    if not isinstance(sources, list):
        raise FunctionModelError('依赖源码记录的 sources 无效')
    return tuple(
        item
        for item in sources
        if isinstance(item, dict) and item.get('role') == 'definition'
    )


def _header_context_source(
    source_record: dict[str, Any],
    *,
    header: Path,
    paddle_root: Path,
) -> Path | None:
    candidate = source_record.get('candidate')
    sites = candidate.get('sites') if isinstance(candidate, dict) else None
    if not isinstance(sites, list):
        return None
    header_relative = header.relative_to(paddle_root).as_posix()
    include_pattern = re.compile(
        rf'^\s*#\s*include\s*["<]{re.escape(header_relative)}[">]',
        re.MULTILINE,
    )
    for site in sites:
        relative = site.get('path') if isinstance(site, dict) else None
        if not isinstance(relative, str):
            continue
        path = (paddle_root / relative).resolve()
        if path.suffix not in {'.cc', '.cpp', '.cu'}:
            continue
        try:
            path.relative_to(paddle_root)
            text = path.read_text(encoding='utf-8')
        except (ValueError, FileNotFoundError, OSError, UnicodeError):
            continue
        if include_pattern.search(text):
            return path
    return None


def _derive_command(
    base: NormalizedCommand,
    *,
    source: Path,
    profile: FunctionModelProfile,
    forced_include: Path | None = None,
) -> tuple[NormalizedCommand, str]:
    arguments = list(base.arguments[:-1])
    if source.suffix in {'.cc', '.cpp'}:
        cuda_enabled = any(
            argument == '-DPADDLE_WITH_CUDA'
            or argument.startswith('-DPADDLE_WITH_CUDA=')
            for argument in arguments
        )
        language = 'c++'
        index = arguments.index('-x')
        arguments[index + 1] = language
        arguments = [
            argument
            for argument in arguments
            if argument != '--cuda-host-only'
            and argument != '-nocudalib'
            and argument != '-DPADDLE_WITH_CUDA'
            and not argument.startswith('--cuda-path=')
        ]
        if cuda_enabled:
            arguments.extend(
                (
                    '-DPADDLE_WITH_CUDA',
                    f'-I{profile.cuda_root / "include"}',
                )
            )
        policy = 'fixed-profile-host-source-v1'
    else:
        language = 'cuda'
        version = profile.cuda_version.split('.')
        while len(version) < 3:
            version.append('0')
        compatibility = (
            '-D__NVCC__',
            f'-D__CUDACC_VER_MAJOR__={version[0]}',
            f'-D__CUDACC_VER_MINOR__={version[1]}',
            f'-D__CUDACC_VER_BUILD__={version[2]}',
        )
        arguments.extend(compatibility)
        policy = 'fixed-profile-cuda-source-v1'
    if forced_include is not None:
        arguments.extend(('-include', str(forced_include)))
        policy = policy.removesuffix('-v1') + '-forced-include-v1'
    arguments.append(str(source))
    return (
        NormalizedCommand(
            directory=base.directory,
            source=source,
            arguments=tuple(arguments),
            diagnostics=(),
            profile_id=base.profile_id,
            profile_fingerprint=base.profile_fingerprint,
        ),
        policy,
    )


_CALLEE_WRAPPERS = {
    'CStyleCastExpr',
    'CXXFunctionalCastExpr',
    'CXXStaticCastExpr',
    'ExprWithCleanups',
    'ImplicitCastExpr',
    'MaterializeTemporaryExpr',
    'ParenExpr',
}


def _callee_name(node: AstNode) -> tuple[str | None, bool]:
    """Resolve a name from the callee expression, never from arguments.

    Dependent template calls commonly have a callee node with no spelling
    (``CXXDependentScopeMemberExpr``).  Walking the whole call in that case
    can mistake the first argument, such as ``dev_ctx``, for the function
    name.  Only transparent cast/wrapper nodes may be traversed here.
    """
    if node.kind in {'DeclRefExpr', 'UnresolvedLookupExpr'}:
        name = node.referenced_name or node.name
        if name:
            return name, node.kind == 'DeclRefExpr'
        return None, False
    if node.kind in {'MemberExpr', 'CXXDependentScopeMemberExpr'}:
        return node.name, node.name is not None and node.kind == 'MemberExpr'
    if node.kind in _CALLEE_WRAPPERS and len(node.children) == 1:
        return _callee_name(node.children[0])
    return None, False


def _member_name(node: AstNode) -> str | None:
    if not node.children:
        return None
    name, _ = _callee_name(node.children[0])
    return name


def _called_name(node: AstNode) -> tuple[str, bool]:
    if not node.children:
        return '<unknown>', False
    name, resolved = _callee_name(node.children[0])
    return name or '<unknown>', resolved


def _expression(node: AstNode, depth: int = 0) -> str:
    if depth >= 8:
        return f'<{node.kind}>'
    if node.kind == 'DeclRefExpr':
        return node.referenced_name or node.name or '<unnamed>'
    if node.kind == 'MemberExpr':
        base = _expression(node.children[0], depth + 1) if node.children else ''
        separator = '->' if node.type_name and '*' in node.type_name else '.'
        return f'{base}{separator}{node.name or "<member>"}'
    if node.kind.endswith('Literal'):
        return node.value if node.value is not None else node.kind
    if node.kind == 'BinaryOperator' and len(node.children) == 2:
        return (
            f'({_expression(node.children[0], depth + 1)} '
            f'{node.opcode or "?"} '
            f'{_expression(node.children[1], depth + 1)})'
        )
    if node.kind == 'UnaryOperator' and node.children:
        return (
            f'({node.opcode or "?"}{_expression(node.children[0], depth + 1)})'
        )
    if node.kind in {'CallExpr', 'CXXMemberCallExpr', 'CXXOperatorCallExpr'}:
        name, _ = _called_name(node)
        arguments = node.children[1:] if node.children else ()
        return (
            f'{name}('
            + ', '.join(_expression(child, depth + 1) for child in arguments)
            + ')'
        )
    if (
        node.kind
        in {
            'ImplicitCastExpr',
            'CXXStaticCastExpr',
            'CStyleCastExpr',
            'ParenExpr',
            'ExprWithCleanups',
            'MaterializeTemporaryExpr',
        }
        and node.children
    ):
        return _expression(node.children[0], depth + 1)
    if node.name:
        return node.name
    if len(node.children) == 1:
        return _expression(node.children[0], depth + 1)
    return f'<{node.kind}>'


def _location(node: AstNode, paddle_root: Path) -> dict[str, object]:
    location = node.location
    path = location.file if location and location.file else None
    if path:
        with suppress(ValueError):
            path = Path(path).resolve().relative_to(paddle_root).as_posix()
    return {
        'path': path,
        'line': location.line if location else None,
        'column': location.column if location else None,
    }


def _has_body(node: AstNode) -> bool:
    return any(child.kind == 'CompoundStmt' for child in node.children)


def _matching_functions(
    unit: AstUnit,
    *,
    function: str,
    definitions: tuple[dict[str, Any], ...],
    paddle_root: Path,
    argument_counts: tuple[int, ...] = (),
) -> tuple[AstNode, ...]:
    short_name = function.rsplit('::', 1)[-1]
    ranges = {
        (
            str(item.get('path')),
            int(item.get('start_line', 0)),
            int(item.get('end_line', 0)),
        )
        for item in definitions
    }
    matches = []
    seen = set()
    for node in unit.root.walk():
        if node.kind not in _FUNCTION_KINDS or node.name != short_name:
            continue
        if not _has_body(node) or node.location is None:
            continue
        parameters = sum(child.kind == 'ParmVarDecl' for child in node.children)
        if argument_counts and parameters not in argument_counts:
            continue
        path = node.location.file
        if path:
            try:
                path = Path(path).resolve().relative_to(paddle_root).as_posix()
            except ValueError:
                continue
        line = node.location.line or 0
        if not any(
            path == expected and start <= line <= end
            for expected, start, end in ranges
        ):
            continue
        key = (path, line, node.type_name)
        if key not in seen:
            matches.append(node)
            seen.add(key)
    return tuple(matches)


def _template_parameters(unit: AstUnit, node: AstNode) -> tuple[str, ...]:
    for parent in unit.root.walk():
        if parent.kind != 'FunctionTemplateDecl' or not any(
            child is node for child in parent.children
        ):
            continue
        return tuple(
            sorted(
                {
                    child.name
                    for child in parent.children
                    if child.kind
                    in {
                        'NonTypeTemplateParmDecl',
                        'TemplateTemplateParmDecl',
                        'TemplateTypeParmDecl',
                    }
                    and child.name
                }
            )
        )
    return ()


def _call_records(node: AstNode, paddle_root: Path) -> list[dict[str, object]]:
    records = []
    seen = set()
    for child in node.walk():
        if child.kind not in {
            'CallExpr',
            'CXXMemberCallExpr',
            'CXXConstructExpr',
            'CXXOperatorCallExpr',
        }:
            continue
        if child.kind == 'CXXConstructExpr':
            name = (
                f'{child.type_name}::<constructor>'
                if child.type_name
                else '<unknown>'
            )
            resolved = child.type_name is not None
            arguments = child.children
        else:
            name, resolved = _called_name(child)
            arguments = child.children[1:] if child.children else ()
        location = _location(child, paddle_root)
        receiver_type = None
        if child.kind == 'CXXMemberCallExpr' and child.children:
            member = next(
                (
                    item
                    for item in child.children[0].walk()
                    if item.kind == 'MemberExpr'
                ),
                None,
            )
            if member is not None and member.children:
                receiver_type = member.children[0].type_name
        key = (name, location['path'], location['line'], child.kind)
        if key in seen:
            continue
        seen.add(key)
        records.append(
            {
                'function': name,
                'kind': child.kind,
                'resolved': resolved,
                'location': location,
                'receiver_type': receiver_type,
                'argument_types': [item.type_name for item in arguments],
                'result_type': child.type_name,
            }
        )
    return records


_INTEGER_TYPES = {
    'short',
    'unsigned short',
    'int',
    'unsigned',
    'unsigned int',
    'long',
    'unsigned long',
    'long long',
    'unsigned long long',
    'int32_t',
    'uint32_t',
    'int64_t',
    'uint64_t',
    'size_t',
    'ptrdiff_t',
    'size_type',
    'std::ptrdiff_t',
    'std::size_t',
    'std::streamsize',
    'streamsize',
}
_FLOAT_TYPES = {'float', 'double', 'long double'}


def _normalize_type(value: object) -> str | None:
    if (
        not isinstance(value, str)
        or not value
        or value == '<unknown>'
        or (value.startswith('<') and value.endswith('>'))
    ):
        return None
    return ' '.join(value.replace('&', ' & ').split())


def _declared_return_type(type_name: object) -> str | None:
    """Extract a return type only from a Clang function type spelling."""
    if not isinstance(type_name, str) or not type_name.strip():
        return None
    marker = type_name.find('(')
    if marker <= 0:
        return None
    value = type_name[:marker].strip()
    return value or None


def _model_return_type(model: dict[str, object]) -> object:
    if 'return_type' in model:
        return model.get('return_type')
    return _declared_return_type(model.get('signature'))


def _return_records(
    node: AstNode, paddle_root: Path
) -> list[dict[str, object]]:
    records = []
    for child in node.walk():
        if child.kind != 'ReturnStmt':
            continue
        expression = child.children[0] if child.children else None
        records.append(
            {
                'has_value': expression is not None,
                'source_type': expression.type_name if expression else None,
                'location': _location(child, paddle_root),
            }
        )
    return records


def _return_binding(
    source_type: object,
    models: list[dict[str, object]],
    *,
    source_template_parameters: tuple[str, ...] = (),
) -> dict[str, object]:
    """Match one observed call result to modeled return contracts."""
    if not isinstance(source_type, str) or not source_type:
        return {
            'status': 'unknown',
            'source_type': source_type,
            'return_types': [_model_return_type(model) for model in models],
            'type_match': 'unknown',
            'reason': '调用没有可证明的结果类型。',
        }
    candidates = []
    for model in models:
        return_type = _model_return_type(model)
        kind = _type_match(
            source_type,
            return_type,
            source_template_parameters=source_template_parameters,
            target_template_parameters=tuple(
                value
                for value in model.get('template_parameters', [])
                if isinstance(value, str) and value
            ),
        )
        if kind != 'none':
            candidates.append(
                ({'exact': 2, 'implicit': 1, 'unknown': 0}[kind], model, kind)
            )
    if not candidates:
        return {
            'status': 'incompatible',
            'source_type': source_type,
            'return_types': [_model_return_type(model) for model in models],
            'type_match': 'none',
            'reason': '调用结果类型与函数模型返回类型不兼容。',
        }
    best_score = max(item[0] for item in candidates)
    best = [item for item in candidates if item[0] == best_score]
    if best_score == 0:
        return {
            'status': 'unknown',
            'source_type': source_type,
            'return_types': [_model_return_type(item[1]) for item in best],
            'type_match': 'unknown',
            'reason': '函数模型没有可证明的返回类型。',
        }
    if len(best) != 1:
        return {
            'status': 'ambiguous',
            'source_type': source_type,
            'return_types': [_model_return_type(item[1]) for item in best],
            'type_match': 'ambiguous',
            'callee_models': [
                {
                    'model_id': item[1].get('model_id'),
                    'signature': item[1].get('signature'),
                }
                for item in best
            ],
            'reason': '多个函数模型具有相同的最佳返回类型匹配。',
        }
    _, model, kind = best[0]
    return {
        'status': 'bound',
        'source_type': source_type,
        'return_types': [_model_return_type(model)],
        'type_match': kind,
        'selected_model_id': model.get('model_id'),
    }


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


def _bind_argument_type_sets(
    argument_type_sets: object,
    models: list[dict[str, object]],
    *,
    result_type_sets: object = None,
    source_template_parameters: tuple[str, ...] = (),
) -> list[dict[str, object]]:
    """Bind persisted argument and optional result types conservatively."""
    if not isinstance(argument_type_sets, list):
        return []
    bindings: list[dict[str, object]] = []
    for call_index, values in enumerate(argument_type_sets):
        if not isinstance(values, list) or not all(
            isinstance(value, str) and value for value in values
        ):
            bindings.append(
                {
                    'call_index': call_index,
                    'status': 'unavailable',
                    'reason': '调用记录缺少完整实参类型。',
                }
            )
            continue
        observed_result_type = (
            result_type_sets[call_index]
            if isinstance(result_type_sets, list)
            and call_index < len(result_type_sets)
            else None
        )
        candidates: list[tuple[int, dict[str, object], list[str], str]] = []
        for model in models:
            parameters = model.get('parameters')
            if not isinstance(parameters, list) or len(parameters) != len(
                values
            ):
                continue
            kinds = [
                _type_match(
                    source,
                    parameter.get('type')
                    if isinstance(parameter, dict)
                    else None,
                    source_template_parameters=source_template_parameters,
                    target_template_parameters=tuple(
                        value
                        for value in model.get('template_parameters', [])
                        if isinstance(value, str) and value
                    ),
                )
                for source, parameter in zip(values, parameters, strict=True)
            ]
            if 'none' in kinds:
                continue
            return_kind = _type_match(
                observed_result_type,
                _model_return_type(model),
                source_template_parameters=source_template_parameters,
                target_template_parameters=tuple(
                    value
                    for value in model.get('template_parameters', [])
                    if isinstance(value, str) and value
                ),
            )
            if observed_result_type is not None and return_kind == 'none':
                continue
            score = sum(
                {'exact': 2, 'implicit': 1, 'unknown': 0}[kind]
                for kind in kinds
            )
            score += {'exact': 2, 'implicit': 1, 'unknown': 0}[return_kind]
            candidates.append((score, model, kinds, return_kind))
        if not candidates:
            bindings.append(
                {
                    'call_index': call_index,
                    'status': 'arguments_only',
                    'argument_types': list(values),
                    'callee_models': [],
                    'reason': (
                        '没有同参数数量、参数类型和返回类型兼容的函数模型。'
                        if observed_result_type is not None
                        else '没有同参数数量且类型兼容的函数模型。'
                    ),
                }
            )
            continue
        best_score = max(item[0] for item in candidates)
        best = [item for item in candidates if item[0] == best_score]
        if len(best) > 1 and source_template_parameters:
            # A dependent call is represented by a template placeholder.  If
            # both a generic model and a concrete instantiation have the same
            # score, keep the generic model: it is the only model whose
            # parameter contract is valid for every possible instantiation.
            specificity = []
            for item in best:
                model = item[1]
                target_parameters = model.get('parameters')
                target_templates = {
                    value
                    for value in model.get('template_parameters', [])
                    if isinstance(value, str) and value
                }
                if not isinstance(target_parameters, list):
                    specificity.append((0, item))
                    continue
                count = 0
                for source, parameter in zip(
                    values, target_parameters, strict=False
                ):
                    if not isinstance(parameter, dict):
                        continue
                    source_base = (
                        (_normalize_type(source) or '')
                        .replace('const ', '')
                        .replace(' &', '')
                        .strip()
                    )
                    target_base = (
                        (_normalize_type(parameter.get('type')) or '')
                        .replace('const ', '')
                        .replace(' &', '')
                        .strip()
                    )
                    if (
                        source_base in source_template_parameters
                        and target_base in target_templates
                    ):
                        count += 1
                specificity.append((count, item))
            best_specificity = max(item[0] for item in specificity)
            if best_specificity:
                best = [
                    item
                    for score, item in specificity
                    if score == best_specificity
                ]
        models_data = [
            {
                'model_id': item[1].get('model_id'),
                'signature': item[1].get('signature'),
            }
            for item in best
        ]
        if len(best) != 1:
            bindings.append(
                {
                    'call_index': call_index,
                    'status': 'ambiguous',
                    'argument_types': list(values),
                    'callee_models': models_data,
                    'reason': '多个函数模型具有相同的最佳类型匹配。',
                }
            )
            continue
        _, selected, kinds, return_kind = best[0]
        bindings.append(
            {
                'call_index': call_index,
                'status': 'bound',
                'argument_types': list(values),
                'callee_models': models_data,
                'arguments': [
                    {'index': index, 'source_type': value, 'type_match': kind}
                    for index, (value, kind) in enumerate(
                        zip(values, kinds, strict=True)
                    )
                ],
                'selected_model_id': selected.get('model_id'),
                'return_binding': {
                    'status': (
                        'unknown' if return_kind == 'unknown' else 'bound'
                    ),
                    'source_type': observed_result_type,
                    'return_types': [_model_return_type(selected)],
                    'type_match': return_kind,
                },
            }
        )
    return bindings


def _parameter_access(
    node: AstNode,
    parameters: list[dict[str, object]],
    calls: list[dict[str, object]],
) -> list[dict[str, object]]:
    del calls
    results = []
    for parameter in parameters:
        name = str(parameter['name'])
        type_name = str(parameter['type'])
        reads = any(
            child.kind == 'DeclRefExpr' and child.referenced_name == name
            for child in node.walk()
        )
        write_reasons = []
        for child in node.walk():
            if (
                child.kind == 'BinaryOperator'
                and child.opcode == '='
                and child.children
                and any(
                    ref.kind == 'DeclRefExpr' and ref.referenced_name == name
                    for ref in child.children[0].walk()
                )
            ):
                write_reasons.append('赋值左侧')
            if child.kind == 'CXXMemberCallExpr':
                method = _member_name(child) or ''
                if (
                    method.startswith(('mutable_', 'set_'))
                    or method in {'resize', 'read', 'Alloc'}
                ) and any(
                    ref.kind == 'DeclRefExpr' and ref.referenced_name == name
                    for ref in child.walk()
                ):
                    write_reasons.append(f'可能修改对象的方法：{method}')
        if '*' in type_name and 'const ' not in type_name:
            for child in node.walk():
                if child.kind not in {'CallExpr', 'CXXMemberCallExpr'}:
                    continue
                if any(
                    ref.kind == 'DeclRefExpr' and ref.referenced_name == name
                    for argument in child.children[1:]
                    for ref in argument.walk()
                ):
                    called, _ = _called_name(child)
                    write_reasons.append(f'非 const 指针传给：{called}')
        write_reasons = list(dict.fromkeys(write_reasons))
        access = (
            'read_write'
            if reads and write_reasons
            else 'possible_write'
            if write_reasons
            else 'read'
            if reads
            else 'not_observed'
        )
        results.append(
            {
                'name': name,
                'access': access,
                'write_basis': write_reasons,
            }
        )
    return results


def _model_function(
    unit: AstUnit,
    node: AstNode,
    *,
    candidate_id: str,
    function: str,
    paddle_root: Path,
    nested_reason: str,
) -> dict[str, object]:
    lowering = lower_ast_function(unit, node)
    location = _location(node, paddle_root)
    model_id = _stable_id(
        'model', candidate_id, function, node.type_name, location
    )
    parameters = [
        {
            'name': child.name or '<unnamed>',
            'type': child.type_name or '<missing>',
        }
        for child in node.children
        if child.kind == 'ParmVarDecl'
    ]
    template_parameters = list(_template_parameters(unit, node))
    calls = _call_records(node, paddle_root)
    branches = []
    for child in node.walk():
        if child.kind not in {'IfStmt', 'WhileStmt', 'ForStmt', 'SwitchStmt'}:
            continue
        branches.append(
            {
                'kind': child.kind,
                'condition': (
                    _expression(child.children[0])
                    if child.children
                    else '<missing>'
                ),
                'location': _location(child, paddle_root),
            }
        )
    return_type = _declared_return_type(node.type_name)
    returns = _return_records(node, paddle_root)
    for result in returns:
        if not result['has_value']:
            result['type_match'] = (
                'exact' if return_type == 'void' else 'unknown'
            )
        else:
            result['type_match'] = _type_match(
                result['source_type'],
                return_type,
                source_template_parameters=tuple(template_parameters),
                target_template_parameters=tuple(template_parameters),
            )
    nested = []
    for call in calls:
        called = str(call['function'])
        if called in {'<unknown>', function, function.rsplit('::', 1)[-1]}:
            continue
        argument_types = call['argument_types']
        assert isinstance(argument_types, list)
        nested.append(
            {
                'candidate_id': _stable_id(
                    'nested', candidate_id, model_id, called, call['location']
                ),
                'function': called,
                'reason': nested_reason,
                'location': call['location'],
                'receiver_type': call['receiver_type'],
                'argument_counts': [len(argument_types)],
                'argument_types': argument_types,
                'argument_type_sets': [argument_types],
                'result_type': call['result_type'],
                'result_type_sets': [call['result_type']],
                'source_template_parameters': list(template_parameters),
            }
        )
    return {
        'model_id': model_id,
        'function': function,
        'signature': node.type_name or '<missing>',
        'location': location,
        'parameters': parameters,
        'template_parameters': template_parameters,
        'return_type': return_type or '<unknown>',
        'parameter_access': _parameter_access(node, parameters, calls),
        'branches': branches,
        'returns': returns,
        'direct_calls': calls,
        'new_dependency_candidates': nested,
        'lowering': {
            'ast_kind_counts': lowering.ast_kind_counts,
            'lowered_ast_kind_counts': lowering.lowered_ast_kind_counts,
            'opaque_ast_kind_counts': lowering.opaque_ast_kind_counts,
            'skipped_ast_kind_counts': lowering.skipped_ast_kind_counts,
            'unaccounted_ast_kind_counts': lowering.unaccounted_ast_kind_counts,
            'opaque_reasons': list(lowering.opaque_reasons),
            'skipped_reasons': list(lowering.skipped_reasons),
        },
    }


def _external_contract_model(
    *,
    source_record: dict[str, Any],
    candidate_id: str,
    function: str,
) -> dict[str, object]:
    parameters = _EXTERNAL_CONTRACTS.get(function)
    if parameters is None:
        raise FunctionModelError(f'没有可用的外部公开接口模型：{function}')
    candidate = source_record.get('candidate')
    sites = candidate.get('sites') if isinstance(candidate, dict) else None
    location = sites[0] if isinstance(sites, list) and sites else None
    signature = (
        f'public-contract ({", ".join(value for _, value in parameters)})'
    )
    model_id = _stable_id('model', candidate_id, function, signature, location)
    return {
        'model_id': model_id,
        'function': function,
        'signature': signature,
        'return_type': _EXTERNAL_RETURN_TYPES.get(function, '<unknown>'),
        'location': location,
        'parameters': [
            {'name': name, 'type': type_name} for name, type_name in parameters
        ],
        'parameter_access': [
            {'name': name, 'access': 'read', 'write_basis': []}
            for name, _ in parameters
        ],
        'branches': [],
        'returns': [],
        'direct_calls': [],
        'new_dependency_candidates': [],
        'lowering': {
            'ast_kind_counts': {},
            'lowered_ast_kind_counts': {},
            'opaque_ast_kind_counts': {},
            'skipped_ast_kind_counts': {},
            'unaccounted_ast_kind_counts': {},
            'opaque_reasons': [],
            'skipped_reasons': [],
        },
    }


def build_function_model(context: FunctionModelContext) -> dict[str, object]:
    """Build the JSON-compatible function model for one source candidate."""
    source_record = context.source_record
    profile = context.profile
    if source_record.get('resolution') == 'external_contract':
        model = _external_contract_model(
            source_record=source_record,
            candidate_id=context.candidate_id,
            function=context.function,
        )
        return {
            'resolution': 'modeled',
            'parse': {
                'status': 'public_contract',
                'base_command_sha256': None,
                'profile_id': profile.profile_id,
                'profile_fingerprint': profile.fingerprint,
                'clang_version': profile.clang_version,
                'attempts': [],
            },
            'functions': [model],
            'new_dependency_candidates': [],
            'gaps': [],
        }
    if source_record.get('resolution') != 'source_captured':
        source_gaps = source_record.get('gaps')
        gaps = source_gaps if isinstance(source_gaps, list) else []
        return {
            'resolution': 'gap_recorded',
            'parse': {
                'status': 'not_applicable',
                'base_command_sha256': None,
                'profile_id': profile.profile_id,
                'profile_fingerprint': profile.fingerprint,
                'clang_version': profile.clang_version,
                'attempts': [],
            },
            'functions': [],
            'new_dependency_candidates': [],
            'gaps': gaps,
        }

    database = load_compilation_database(context.build_directory)
    raw = database.commands.get(
        (context.paddle_root / context.entry_source).resolve()
    )
    if raw is None:
        raise FunctionModelError('build 资料缺少入口编译命令')
    normalized = normalize_nvcc_command(raw, profile=profile)
    if normalized.diagnostics:
        raise FunctionModelError('入口编译命令包含未处理参数')
    definitions = _source_definitions(source_record)
    candidate = source_record.get('candidate')
    observes_result = isinstance(candidate, dict) and (
        'result_type' in candidate or 'result_type_sets' in candidate
    )
    raw_argument_counts = (
        candidate.get('argument_counts')
        if isinstance(candidate, dict)
        else None
    )
    argument_type_sets = (
        candidate.get('argument_type_sets')
        if isinstance(candidate, dict)
        else None
    )
    observed_result_type = (
        candidate.get('result_type') if isinstance(candidate, dict) else None
    )
    result_type_sets = (
        candidate.get('result_type_sets')
        if isinstance(candidate, dict)
        else None
    )
    raw_source_template_parameters = (
        candidate.get('source_template_parameters')
        if isinstance(candidate, dict)
        else None
    )
    source_template_parameters = (
        tuple(
            sorted(
                {
                    value
                    for value in raw_source_template_parameters
                    if isinstance(value, str) and value
                }
            )
        )
        if isinstance(raw_source_template_parameters, list)
        else ()
    )
    argument_counts = (
        tuple(
            sorted(
                value
                for value in raw_argument_counts
                if isinstance(value, int) and value >= 0
            )
        )
        if isinstance(raw_argument_counts, list)
        else ()
    )
    source_paths = tuple(sorted({str(item['path']) for item in definitions}))
    attempts = []
    models: list[dict[str, object]] = []
    gaps: list[dict[str, object]] = []
    frontend = ClangAstFrontend(
        clang=profile.clang,
        cache_dir=context.output_directory / 'cache',
        timeout_seconds=120,
    )
    for index, relative in enumerate(source_paths, start=1):
        definition_source = (context.paddle_root / relative).resolve()
        is_header = definition_source.suffix in {'.h', '.hh', '.hpp', '.cuh'}
        context_source = (
            _header_context_source(
                source_record,
                header=definition_source,
                paddle_root=context.paddle_root,
            )
            if is_header
            else None
        )
        parse_source = context_source or (
            normalized.source if is_header else definition_source
        )
        command, policy = _derive_command(
            normalized,
            source=parse_source,
            profile=profile,
            forced_include=(
                definition_source
                if is_header and context_source is None
                else None
            ),
        )
        if context_source is not None:
            policy = policy.removesuffix('-v1') + '-including-source-v1'
        command_path = context.output_directory / f'command-{index:02d}.json'
        diagnostics_path = (
            context.output_directory / f'diagnostics-{index:02d}.txt'
        )
        ast_path = context.output_directory / f'ast-{index:02d}.json'
        _write_json(
            command_path,
            {
                'directory': str(command.directory),
                'source': str(command.source),
                'arguments': list(command.arguments),
                'policy': policy,
            },
        )
        attempt: dict[str, object] = {
            'definition_source': relative,
            'parse_source': parse_source.relative_to(
                context.paddle_root
            ).as_posix(),
            'language': 'c++'
            if parse_source.suffix in {'.cc', '.cpp'}
            else 'cuda',
            'policy': policy,
            'command': {
                'path': command_path.name,
                'sha256': _sha256(command_path),
                'fingerprint': command_fingerprint(command),
            },
        }
        try:
            unit = frontend.parse(
                command,
                filter_name=context.function,
                allow_diagnostics=True,
            )
        except AstParseError as error:
            diagnostics_path.write_text(error.stderr, encoding='utf-8')
            attempt.update(
                {
                    'status': 'parse_failed',
                    'returncode': error.returncode,
                    'diagnostics': {
                        'path': diagnostics_path.name,
                        'sha256': _sha256(diagnostics_path),
                    },
                    'ast': None,
                    'function_count': 0,
                }
            )
            gaps.append(
                {
                    'code': f'{context.gap_prefix}-ast-parse-failed',
                    'message': f'固定命令无法解析依赖源码：{relative}',
                }
            )
            attempts.append(attempt)
            continue
        diagnostics_path.write_text(unit.diagnostics, encoding='utf-8')
        _write_json(ast_path, unit.to_dict())
        functions = _matching_functions(
            unit,
            function=context.function,
            definitions=definitions,
            paddle_root=context.paddle_root,
            argument_counts=argument_counts,
        )
        attempt.update(
            {
                'status': (
                    'parsed_with_diagnostics'
                    if unit.returncode != 0
                    else 'parsed'
                ),
                'returncode': unit.returncode,
                'diagnostics': {
                    'path': diagnostics_path.name,
                    'sha256': _sha256(diagnostics_path),
                },
                'ast': {
                    'path': ast_path.name,
                    'sha256': _sha256(ast_path),
                    'format': 'normalized-clang-ast-v1',
                    'node_count': len(unit.root.walk()),
                },
                'function_count': len(functions),
            }
        )
        attempts.append(attempt)
        if unit.returncode != 0:
            gaps.append(
                {
                    'code': f'{context.gap_prefix}-ast-diagnostics',
                    'message': (
                        f'依赖源码 {relative} 的 AST 虽包含目标定义，'
                        '但 Clang 返回了诊断；模型不能视为无诊断完整证明。'
                    ),
                    'returncode': unit.returncode,
                }
            )
        models.extend(
            _model_function(
                unit,
                node,
                candidate_id=context.candidate_id,
                function=context.function,
                paddle_root=context.paddle_root,
                nested_reason=context.nested_reason,
            )
            for node in functions
        )

    unique_models = {str(item['model_id']): item for item in models}
    models = [unique_models[key] for key in sorted(unique_models)]
    expected_definitions = (
        len(models) if argument_counts and models else len(definitions)
    )
    if len(models) < expected_definitions:
        gaps.append(
            {
                'code': f'{context.gap_prefix}-definition-model-missing',
                'message': (
                    f'保存了 {expected_definitions} 个定义，但只建立了 '
                    f'{len(models)} 个函数模型。'
                ),
            }
        )
    for model in models:
        lowering = model['lowering']
        assert isinstance(lowering, dict)
        return_type = model.get('return_type')
        if not isinstance(return_type, str) or return_type == '<unknown>':
            gaps.append(
                {
                    'code': f'{context.gap_prefix}-return-type-unknown',
                    'message': (
                        f'函数 {model["model_id"]} 的声明返回类型无法解析。'
                    ),
                }
            )
        returns = model.get('returns')
        if isinstance(returns, list):
            for result in returns:
                if not isinstance(result, dict):
                    continue
                if result.get('type_match') in {'none', 'unknown'}:
                    gaps.append(
                        {
                            'code': f'{context.gap_prefix}-return-evidence-unknown',
                            'message': (
                                f'函数 {model["model_id"]} 的返回语句类型'
                                '无法与声明返回类型建立确定匹配。'
                            ),
                            'location': result.get('location'),
                        }
                    )
        if (
            lowering['opaque_ast_kind_counts']
            or lowering['unaccounted_ast_kind_counts']
        ):
            gaps.append(
                {
                    'code': f'{context.gap_prefix}-lowering-incomplete',
                    'message': f'函数 {model["model_id"]} 仍有未支持的语法节点。',
                }
            )
    call_bindings = _bind_argument_type_sets(
        argument_type_sets,
        models,
        result_type_sets=result_type_sets,
        source_template_parameters=source_template_parameters,
    )
    return_binding = (
        _return_binding(
            observed_result_type,
            models,
            source_template_parameters=source_template_parameters,
        )
        if observes_result
        else {
            'status': 'not_observed',
            'source_type': None,
            'return_types': [_model_return_type(model) for model in models],
            'type_match': 'unknown',
            'reason': '当前函数是根候选，未提供调用结果观察。',
        }
    )
    if observes_result and return_binding['status'] != 'bound':
        gaps.append(
            {
                'code': f'{context.gap_prefix}-return-binding-incomplete',
                'message': str(
                    return_binding.get('reason')
                    or '调用结果类型未能绑定到唯一函数返回契约。'
                ),
                'source_type': observed_result_type,
            }
        )
    for binding in call_bindings:
        if binding['status'] == 'ambiguous':
            gaps.append(
                {
                    'code': f'{context.gap_prefix}-call-binding-ambiguous',
                    'message': '调用实参类型无法唯一绑定到函数模型。',
                    'call_index': binding['call_index'],
                }
            )
        elif binding['status'] in {'arguments_only', 'unavailable'}:
            gaps.append(
                {
                    'code': f'{context.gap_prefix}-call-binding-incomplete',
                    'message': '调用实参未能绑定到可验证的函数模型。',
                    'call_index': binding['call_index'],
                }
            )
    gaps = list(
        {
            (str(item['code']), str(item['message'])): item for item in gaps
        }.values()
    )
    nested = []
    for model in models:
        value = model.get('new_dependency_candidates')
        if isinstance(value, list):
            nested.extend(value)
    unique_nested = {
        str(item['candidate_id']): item
        for item in nested
        if isinstance(item, dict)
    }
    resolution = (
        'modeled'
        if models and not gaps
        else 'modeled_with_gaps'
        if models
        else 'gap_recorded'
    )
    return {
        'resolution': resolution,
        'parse': {
            'status': 'parsed' if models else 'failed',
            'base_command_sha256': command_fingerprint(normalized),
            'profile_id': profile.profile_id,
            'profile_fingerprint': profile.fingerprint,
            'clang_version': frontend.clang_version,
            'attempts': attempts,
        },
        'functions': models,
        'argument_type_sets': argument_type_sets
        if isinstance(argument_type_sets, list)
        else [],
        'result_type_sets': result_type_sets
        if isinstance(result_type_sets, list)
        else [],
        'call_bindings': call_bindings,
        'return_binding': return_binding,
        'new_dependency_candidates': [
            unique_nested[key] for key in sorted(unique_nested)
        ],
        'gaps': gaps,
    }
