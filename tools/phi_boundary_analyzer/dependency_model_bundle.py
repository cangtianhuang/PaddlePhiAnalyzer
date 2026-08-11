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
import shutil
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .build_bundle import BuildBundle
from .clang_ast import AstNode, AstParseError, AstUnit, ClangAstFrontend
from .compile_db import (
    NormalizedCommand,
    load_compilation_database,
    normalize_nvcc_command,
)
from .dependency_source_bundle import DependencySourceBundle
from .lowering import lower_ast_function
from .profile import HeaderProfile
from .recipe import command_fingerprint
from .workspace import AnalysisTarget

DEPENDENCY_MODEL_SCHEMA_VERSION = 1
_RECORD = Path('dependency-model.json')
_MANIFEST = Path('dependency-model-manifest.json')
_FUNCTION_KINDS = {
    'FunctionDecl',
    'CXXMethodDecl',
    'CXXConstructorDecl',
    'CXXConversionDecl',
}
_MODEL_ID = re.compile(r'^model-[0-9a-f]{16}$')
_CANDIDATE_ID = re.compile(r'^dep-[0-9a-f]{16}$')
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
}
_MANIFEST_FIELDS = {
    'schema_version',
    'run_id',
    'target_id',
    'paddle_commit',
    'candidate_id',
    'source_evidence_id',
    'source_manifest_sha256',
    'build_manifest_sha256',
    'profile',
    'record',
}
_RECORD_SUMMARY_FIELDS = {
    'path',
    'sha256',
    'resolution',
    'attempt_count',
    'function_count',
    'new_candidate_count',
    'gap_count',
}


class DependencyModelBundleError(ValueError):
    pass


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


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload: Any = json.loads(path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        json.JSONDecodeError,
        OSError,
        UnicodeError,
    ) as error:
        raise DependencyModelBundleError(f'无法读取{label}：{path}') from error
    if not isinstance(payload, dict):
        raise DependencyModelBundleError(f'{label}根节点必须是对象')
    return payload


def completed_candidate_ids(directory: Path) -> tuple[str, ...]:
    if not directory.is_dir():
        return ()
    return tuple(
        sorted(
            item.name
            for item in directory.iterdir()
            if item.is_dir()
            and _CANDIDATE_ID.fullmatch(item.name)
            and (item / _MANIFEST).is_file()
        )
    )


def _source_record(bundle: DependencySourceBundle) -> dict[str, Any]:
    return _read_json(
        bundle.directory / 'dependency-source.json', '依赖源码记录'
    )


def _source_definitions(record: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    sources = record.get('sources')
    if not isinstance(sources, list):
        raise DependencyModelBundleError('依赖源码记录的 sources 无效')
    definitions = tuple(
        item
        for item in sources
        if isinstance(item, dict) and item.get('role') == 'definition'
    )
    return definitions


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
    profile: HeaderProfile,
    forced_include: Path | None = None,
) -> tuple[NormalizedCommand, str]:
    arguments = list(base.arguments[:-1])
    if source.suffix in {'.cc', '.cpp'}:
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


def _member_name(node: AstNode) -> str | None:
    for child in node.walk():
        if child.kind == 'MemberExpr' and child.name:
            return child.name
    return None


def _called_name(node: AstNode) -> tuple[str, bool]:
    if node.kind == 'CXXMemberCallExpr':
        name = _member_name(node)
        return (name or '<unknown>', name is not None)
    for child in node.children:
        if child.kind == 'DeclRefExpr' and child.referenced_name:
            return child.referenced_name, True
        if child.kind == 'UnresolvedLookupExpr' and child.name:
            return child.name, False
        name, resolved = _called_name(child)
        if name != '<unknown>':
            return name, resolved
    return '<unknown>', False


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


def _call_records(node: AstNode, paddle_root: Path) -> list[dict[str, object]]:
    records = []
    seen = set()
    for child in node.walk():
        if child.kind not in {
            'CallExpr',
            'CXXMemberCallExpr',
            'CXXOperatorCallExpr',
        }:
            continue
        name, resolved = _called_name(child)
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
        arguments = child.children[1:] if child.children else ()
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
            }
        )
    return records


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
    returns = [
        {
            'has_value': bool(child.children),
            'location': _location(child, paddle_root),
        }
        for child in node.walk()
        if child.kind == 'ReturnStmt'
    ]
    nested = []
    for call in calls:
        called = str(call['function'])
        if called in {'<unknown>', function, function.rsplit('::', 1)[-1]}:
            continue
        nested.append(
            {
                'candidate_id': _stable_id(
                    'nested', candidate_id, model_id, called, call['location']
                ),
                'function': called,
                'reason': nested_reason,
                'location': call['location'],
                'receiver_type': call['receiver_type'],
                'argument_types': call['argument_types'],
            }
        )
    return {
        'model_id': model_id,
        'function': function,
        'signature': node.type_name or '<missing>',
        'location': location,
        'parameters': parameters,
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
        raise DependencyModelBundleError(
            f'没有可用的外部公开接口模型：{function}'
        )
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


def build_function_model_details(
    *,
    output_directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    source_record: dict[str, Any],
    candidate_id: str,
    function: str,
    build_bundle: BuildBundle,
    profile: HeaderProfile,
    gap_prefix: str,
    nested_reason: str,
) -> dict[str, object]:
    if source_record.get('resolution') == 'external_contract':
        model = _external_contract_model(
            source_record=source_record,
            candidate_id=candidate_id,
            function=function,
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

    database = load_compilation_database(build_bundle.directory)
    raw = database.commands.get((paddle_root / target.source).resolve())
    if raw is None:
        raise DependencyModelBundleError('build 资料缺少入口编译命令')
    normalized = normalize_nvcc_command(raw, profile=profile)
    if normalized.diagnostics:
        raise DependencyModelBundleError('入口编译命令包含未处理参数')
    definitions = _source_definitions(source_record)
    candidate = source_record.get('candidate')
    raw_argument_counts = (
        candidate.get('argument_counts')
        if isinstance(candidate, dict)
        else None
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
        cache_dir=output_directory / 'cache',
        timeout_seconds=120,
    )
    for index, relative in enumerate(source_paths, start=1):
        definition_source = (paddle_root / relative).resolve()
        is_header = definition_source.suffix in {'.h', '.hh', '.hpp', '.cuh'}
        context_source = (
            _header_context_source(
                source_record,
                header=definition_source,
                paddle_root=paddle_root,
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
        command_path = output_directory / f'command-{index:02d}.json'
        diagnostics_path = output_directory / f'diagnostics-{index:02d}.txt'
        ast_path = output_directory / f'ast-{index:02d}.json'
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
            'parse_source': parse_source.relative_to(paddle_root).as_posix(),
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
            unit = frontend.parse(command, filter_name=function)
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
                    'code': f'{gap_prefix}-ast-parse-failed',
                    'message': f'固定命令无法解析依赖源码：{relative}',
                }
            )
            attempts.append(attempt)
            continue
        diagnostics_path.write_text(unit.diagnostics, encoding='utf-8')
        _write_json(ast_path, unit.to_dict())
        functions = _matching_functions(
            unit,
            function=function,
            definitions=definitions,
            paddle_root=paddle_root,
            argument_counts=argument_counts,
        )
        attempt.update(
            {
                'status': 'parsed',
                'returncode': 0,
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
        models.extend(
            _model_function(
                unit,
                node,
                candidate_id=candidate_id,
                function=function,
                paddle_root=paddle_root,
                nested_reason=nested_reason,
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
                'code': f'{gap_prefix}-definition-model-missing',
                'message': (
                    f'保存了 {expected_definitions} 个定义，但只建立了 '
                    f'{len(models)} 个函数模型。'
                ),
            }
        )
    for model in models:
        lowering = model['lowering']
        assert isinstance(lowering, dict)
        if (
            lowering['opaque_ast_kind_counts']
            or lowering['unaccounted_ast_kind_counts']
        ):
            gaps.append(
                {
                    'code': f'{gap_prefix}-lowering-incomplete',
                    'message': f'函数 {model["model_id"]} 仍有未支持的语法节点。',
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
        'new_dependency_candidates': [
            unique_nested[key] for key in sorted(unique_nested)
        ],
        'gaps': gaps,
    }


def _prepare_record(
    *,
    project_root: Path,
    run_id: str,
    output_directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    source_bundle: DependencySourceBundle,
    source_evidence_id: str,
    build_bundle: BuildBundle,
    profile: HeaderProfile,
) -> dict[str, object]:
    source_record = _source_record(source_bundle)
    candidate = source_record.get('candidate')
    if not isinstance(candidate, dict):
        raise DependencyModelBundleError('依赖源码记录缺少 candidate')
    candidate_id = str(candidate.get('candidate_id'))
    function = str(candidate.get('function'))
    details = build_function_model_details(
        output_directory=output_directory,
        paddle_root=paddle_root,
        target=target,
        source_record=source_record,
        candidate_id=candidate_id,
        function=function,
        build_bundle=build_bundle,
        profile=profile,
        gap_prefix='dependency',
        nested_reason='该调用位于已选依赖的函数体内，需要后续决定是否继续。',
    )
    return {
        'schema_version': DEPENDENCY_MODEL_SCHEMA_VERSION,
        'run_id': run_id,
        'target_id': target.target_id,
        'paddle_commit': paddle_commit,
        'candidate': {
            'candidate_id': candidate_id,
            'function': function,
            'kind': candidate.get('kind'),
        },
        'source_evidence': {
            'evidence_id': source_evidence_id,
            'directory': source_bundle.directory.relative_to(
                project_root
            ).as_posix(),
            'manifest_sha256': source_bundle.manifest_sha256,
            'record_sha256': source_bundle.record_sha256,
        },
        **details,
    }


@dataclass(frozen=True)
class DependencyModelBundle:
    directory: Path
    manifest: Path
    manifest_sha256: str
    record_sha256: str
    candidate_id: str
    source_evidence_id: str
    resolution: str
    attempt_count: int
    function_count: int
    new_candidate_count: int
    gap_count: int

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'record_sha256': self.record_sha256,
            'candidate_id': self.candidate_id,
            'source_evidence_id': self.source_evidence_id,
            'resolution': self.resolution,
            'attempt_count': self.attempt_count,
            'function_count': self.function_count,
            'new_candidate_count': self.new_candidate_count,
            'gap_count': self.gap_count,
        }


def prepare_dependency_model_bundle(
    *,
    project_root: Path,
    run_directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    candidate_id: str,
    source_bundle: DependencySourceBundle,
    source_evidence_id: str,
    build_bundle: BuildBundle,
    profile: HeaderProfile,
) -> DependencyModelBundle:
    if source_bundle.candidate_id != candidate_id:
        raise DependencyModelBundleError('依赖模型与源码候选编号不一致')
    directory = run_directory / 'dependency-models' / candidate_id
    if directory.exists():
        existing = _read_json(directory / _RECORD, '已有依赖模型记录')
        if existing.get('run_id') == run_directory.name:
            return load_dependency_model_bundle(
                project_root=project_root,
                directory=directory,
                paddle_root=paddle_root,
                target=target,
                paddle_commit=paddle_commit,
                candidate_id=candidate_id,
                source_bundle=source_bundle,
                source_evidence_id=source_evidence_id,
                build_bundle=build_bundle,
                profile=profile,
            )
        directory = (
            run_directory / 'dependency-model-corrections' / candidate_id
        )
        if directory.exists():
            return load_dependency_model_bundle(
                project_root=project_root,
                directory=directory,
                paddle_root=paddle_root,
                target=target,
                paddle_commit=paddle_commit,
                candidate_id=candidate_id,
                source_bundle=source_bundle,
                source_evidence_id=source_evidence_id,
                build_bundle=build_bundle,
                profile=profile,
            )
    temporary = Path(
        tempfile.mkdtemp(prefix='.dependency-model.', dir=run_directory)
    )
    try:
        record = _prepare_record(
            project_root=project_root,
            run_id=run_directory.name,
            output_directory=temporary,
            paddle_root=paddle_root,
            target=target,
            paddle_commit=paddle_commit,
            source_bundle=source_bundle,
            source_evidence_id=source_evidence_id,
            build_bundle=build_bundle,
            profile=profile,
        )
        shutil.rmtree(temporary / 'cache', ignore_errors=True)
        _write_json(temporary / _RECORD, record)
        functions = record['functions']
        nested = record['new_dependency_candidates']
        gaps = record['gaps']
        parse = record['parse']
        assert isinstance(functions, list)
        assert isinstance(nested, list)
        assert isinstance(gaps, list)
        assert isinstance(parse, dict)
        attempts = parse['attempts']
        assert isinstance(attempts, list)
        manifest = {
            'schema_version': DEPENDENCY_MODEL_SCHEMA_VERSION,
            'run_id': run_directory.name,
            'target_id': target.target_id,
            'paddle_commit': paddle_commit,
            'candidate_id': candidate_id,
            'source_evidence_id': source_evidence_id,
            'source_manifest_sha256': source_bundle.manifest_sha256,
            'build_manifest_sha256': build_bundle.manifest_sha256,
            'profile': {
                'id': profile.profile_id,
                'fingerprint': profile.fingerprint,
            },
            'record': {
                'path': _RECORD.as_posix(),
                'sha256': _sha256(temporary / _RECORD),
                'resolution': record['resolution'],
                'attempt_count': len(attempts),
                'function_count': len(functions),
                'new_candidate_count': len(nested),
                'gap_count': len(gaps),
            },
        }
        _write_json(temporary / _MANIFEST, manifest)
        directory.parent.mkdir(parents=True, exist_ok=True)
        temporary.rename(directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return load_dependency_model_bundle(
        project_root=project_root,
        directory=directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=paddle_commit,
        candidate_id=candidate_id,
        source_bundle=source_bundle,
        source_evidence_id=source_evidence_id,
        build_bundle=build_bundle,
        profile=profile,
    )


def load_dependency_model_bundle(
    *,
    project_root: Path,
    directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    candidate_id: str,
    source_bundle: DependencySourceBundle,
    source_evidence_id: str,
    build_bundle: BuildBundle,
    profile: HeaderProfile,
) -> DependencyModelBundle:
    del paddle_root
    manifest_path = directory / _MANIFEST
    manifest = _read_json(manifest_path, '依赖模型 manifest')
    if set(manifest) != _MANIFEST_FIELDS or manifest.get('schema_version') != 1:
        raise DependencyModelBundleError('依赖模型 manifest 字段或版本无效')
    expected = (
        ('run_id', directory.parent.parent.name),
        ('target_id', target.target_id),
        ('paddle_commit', paddle_commit),
        ('candidate_id', candidate_id),
        ('source_evidence_id', source_evidence_id),
        ('source_manifest_sha256', source_bundle.manifest_sha256),
        ('build_manifest_sha256', build_bundle.manifest_sha256),
    )
    for field, value in expected:
        if manifest.get(field) != value:
            raise DependencyModelBundleError(
                f'依赖模型 manifest 的 {field} 不一致'
            )
    profile_data = manifest.get('profile')
    if profile_data != {
        'id': profile.profile_id,
        'fingerprint': profile.fingerprint,
    }:
        raise DependencyModelBundleError('依赖模型使用的固定 profile 不一致')
    summary = manifest.get('record')
    if not isinstance(summary, dict) or set(summary) != _RECORD_SUMMARY_FIELDS:
        raise DependencyModelBundleError('依赖模型 record 摘要无效')
    if summary.get('path') != _RECORD.as_posix():
        raise DependencyModelBundleError('依赖模型 record 路径无效')
    record_path = directory / _RECORD
    if _sha256(record_path) != summary.get('sha256'):
        raise DependencyModelBundleError('依赖模型 record 哈希不一致')
    record = _read_json(record_path, '依赖模型记录')
    record_run_id = record.get('run_id')
    if record_run_id != directory.parent.parent.name:
        is_legacy_identity_bug = (
            record_run_id == 'runs'
            and directory.parent.name == 'dependency-models'
        )
        if not is_legacy_identity_bug:
            raise DependencyModelBundleError('依赖模型记录的 run_id 不一致')
    if record.get('target_id') != target.target_id:
        raise DependencyModelBundleError('依赖模型记录的 target_id 不一致')
    if record.get('paddle_commit') != paddle_commit:
        raise DependencyModelBundleError('依赖模型记录的 commit 不一致')
    candidate = record.get('candidate')
    source_evidence = record.get('source_evidence')
    if (
        not isinstance(candidate, dict)
        or candidate.get('candidate_id') != candidate_id
    ):
        raise DependencyModelBundleError('依赖模型记录的 candidate 不一致')
    if (
        not isinstance(source_evidence, dict)
        or source_evidence.get('evidence_id') != source_evidence_id
    ):
        raise DependencyModelBundleError('依赖模型绑定的源码证据不一致')
    parse = record.get('parse')
    functions = record.get('functions')
    nested = record.get('new_dependency_candidates')
    gaps = record.get('gaps')
    if not isinstance(parse, dict) or not isinstance(
        parse.get('attempts'), list
    ):
        raise DependencyModelBundleError('依赖模型 parse 记录无效')
    if (
        not isinstance(functions, list)
        or not isinstance(nested, list)
        or not isinstance(gaps, list)
    ):
        raise DependencyModelBundleError('依赖模型记录的数组字段无效')
    counts = (
        ('attempt_count', len(parse['attempts'])),
        ('function_count', len(functions)),
        ('new_candidate_count', len(nested)),
        ('gap_count', len(gaps)),
    )
    for field, count in counts:
        if summary.get(field) != count:
            raise DependencyModelBundleError(f'依赖模型摘要的 {field} 不一致')
    for model in functions:
        if (
            not isinstance(model, dict)
            or _MODEL_ID.fullmatch(str(model.get('model_id'))) is None
        ):
            raise DependencyModelBundleError('依赖模型函数编号无效')
    for attempt in parse['attempts']:
        if not isinstance(attempt, dict):
            raise DependencyModelBundleError('依赖模型解析尝试无效')
        for field in ('command', 'diagnostics'):
            item = attempt.get(field)
            if not isinstance(item, dict):
                raise DependencyModelBundleError(f'依赖模型尝试缺少 {field}')
            path = directory / str(item.get('path'))
            if _sha256(path) != item.get('sha256'):
                raise DependencyModelBundleError(
                    f'依赖模型尝试的 {field} 哈希不一致'
                )
        ast = attempt.get('ast')
        if ast is not None:
            if not isinstance(ast, dict):
                raise DependencyModelBundleError('依赖模型 AST 记录无效')
            if _sha256(directory / str(ast.get('path'))) != ast.get('sha256'):
                raise DependencyModelBundleError('依赖模型 AST 哈希不一致')
    try:
        directory.relative_to(project_root)
    except ValueError as error:
        raise DependencyModelBundleError('依赖模型目录不在项目内') from error
    return DependencyModelBundle(
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        record_sha256=_sha256(record_path),
        candidate_id=candidate_id,
        source_evidence_id=source_evidence_id,
        resolution=str(summary['resolution']),
        attempt_count=int(summary['attempt_count']),
        function_count=int(summary['function_count']),
        new_candidate_count=int(summary['new_candidate_count']),
        gap_count=int(summary['gap_count']),
    )
