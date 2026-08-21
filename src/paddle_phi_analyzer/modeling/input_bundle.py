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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..frontend.entry_ast import (
    EntryAstError,
    expression_text,
    load_entry_ast,
    node_location,
    referenced_names,
    walk_nodes,
)
from ..frontend.source_bundle import SourceBundle
from ..frontend.workspace import AnalysisTarget

INPUT_BUNDLE_SCHEMA_VERSION = 1
_MODEL = Path('input-model.json')
_MANIFEST = Path('input-manifest.json')
_MANIFEST_FIELDS = {
    'schema_version',
    'run_id',
    'target_id',
    'paddle_commit',
    'entry',
    'source_manifest_sha256',
    'model',
}
_MODEL_SUMMARY_FIELDS = {
    'path',
    'sha256',
    'parameter_count',
    'boundary_parameter_count',
    'condition_count',
    'unresolved_parameter_count',
}
_ROLE_BY_NAME = {
    'dev_ctx': ('execution_context', False),
    'file_path': ('file_path', True),
    'seek': ('file_offset', True),
    'shape': ('shape', True),
    'load_as_fp16': ('conversion_flag', True),
    'out': ('output_tensor', True),
}
_ENFORCE_PATTERN = re.compile(
    r'PADDLE_ENFORCE_(NOT_NULL|GE|GT|LE|LT|EQ|NE)\s*\('
)
_COMPARE_OPERATORS = {
    'GE': '>=',
    'GT': '>',
    'LE': '<=',
    'LT': '<',
    'EQ': '==',
    'NE': '!=',
}


class InputBundleError(ValueError):
    pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(',', ':'), sort_keys=True
    ).encode()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )


def _condition_id(payload: dict[str, object]) -> str:
    return 'cond-' + hashlib.sha256(_canonical_json(payload)).hexdigest()[:16]


def _parameter_role(name: str) -> tuple[str, bool]:
    return _ROLE_BY_NAME.get(name, ('value', True))


def _split_arguments(value: str) -> tuple[str, ...]:
    arguments = []
    start = 0
    depth = 0
    quote: str | None = None
    escaped = False
    for index, character in enumerate(value):
        if quote is not None:
            if escaped:
                escaped = False
            elif character == '\\':
                escaped = True
            elif character == quote:
                quote = None
            continue
        if character in {'"', "'"}:
            quote = character
        elif character in '([{<':
            depth += 1
        elif character in ')]}>':
            depth -= 1
        elif character == ',' and depth == 0:
            arguments.append(value[start:index].strip())
            start = index + 1
    arguments.append(value[start:].strip())
    return tuple(arguments)


def _enforce_calls(
    source: Path,
    *,
    first_line: int,
    last_line: int,
) -> tuple[tuple[str, tuple[str, ...], int], ...]:
    text = source.read_text(encoding='utf-8')
    calls = []
    for match in _ENFORCE_PATTERN.finditer(text):
        start = match.end()
        depth = 1
        quote: str | None = None
        escaped = False
        end = start
        while end < len(text) and depth:
            character = text[end]
            if quote is not None:
                if escaped:
                    escaped = False
                elif character == '\\':
                    escaped = True
                elif character == quote:
                    quote = None
            elif character in {'"', "'"}:
                quote = character
            elif character == '(':
                depth += 1
            elif character == ')':
                depth -= 1
            end += 1
        if depth != 0:
            raise InputBundleError(
                f'无法读取检查语句：{source}:{text.count(chr(10), 0, match.start()) + 1}'
            )
        line = text.count('\n', 0, match.start()) + 1
        if line < first_line or line > last_line:
            continue
        calls.append(
            (match.group(1), _split_arguments(text[start : end - 1]), line)
        )
    return tuple(calls)


def _source_condition(
    *,
    macro: str,
    arguments: tuple[str, ...],
    parameter: str,
    location: dict[str, object],
) -> dict[str, object] | None:
    if not arguments or arguments[0] != parameter:
        return None
    if macro == 'NOT_NULL':
        expression = f'{parameter} != null'
        kind = 'non_null'
    elif macro in _COMPARE_OPERATORS and len(arguments) >= 2:
        expression = f'{parameter} {_COMPARE_OPERATORS[macro]} {arguments[1]}'
        kind = 'comparison'
    else:
        return None
    payload = {
        'kind': kind,
        'expression': expression,
        'source_type': 'function_check',
        'location': location,
    }
    return {'condition_id': _condition_id(payload), **payload}


def _make_model(
    *,
    run_id: str,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    source_bundle: SourceBundle,
) -> dict[str, object]:
    try:
        function = load_entry_ast(
            source_bundle.directory / 'ast.json', target.entry
        )
        entry_location = node_location(function, paddle_root=paddle_root)
    except EntryAstError as error:
        raise InputBundleError(str(error)) from error
    if entry_location is None:
        raise InputBundleError('入口函数缺少固定 Paddle 源码位置')
    implementation = paddle_root / str(entry_location['path'])
    parameters = [
        child
        for child in function.get('children', ())
        if isinstance(child, dict) and child.get('kind') == 'ParmVarDecl'
    ]
    if not parameters:
        raise InputBundleError('入口 AST 没有参数，无法建立输入描述')
    names = []
    for parameter in parameters:
        name = parameter.get('name')
        if not isinstance(name, str) or not name:
            raise InputBundleError('入口参数缺少名称')
        if name in names:
            raise InputBundleError(f'入口参数名称重复：{name}')
        names.append(name)
    function_lines = [
        int(location['line'])
        for node in walk_nodes(function)
        if (location := node_location(node, paddle_root=paddle_root))
        is not None
        and location['path'] == entry_location['path']
    ]
    if not function_lines:
        raise InputBundleError('入口函数没有可用的源码行范围')

    uses: dict[str, dict[tuple[str, int, int], dict[str, object]]] = {
        name: {} for name in names
    }
    branch_conditions: dict[str, list[dict[str, object]]] = {
        name: [] for name in names
    }
    for node in walk_nodes(function):
        refs = set(referenced_names(node))
        location = node_location(node, paddle_root=paddle_root)
        if location is not None and node.get('kind') == 'DeclRefExpr':
            for name in refs & set(names):
                key = (
                    str(location['path']),
                    int(location['line']),
                    int(location['column']),
                )
                uses[name][key] = location
        if node.get('kind') != 'IfStmt':
            continue
        children = node.get('children')
        if not isinstance(children, list) or not children:
            continue
        for candidate in walk_nodes(children[0]):
            if candidate.get('kind') != 'BinaryOperator':
                continue
            expression = expression_text(candidate)
            candidate_refs = set(referenced_names(candidate)) & set(names)
            condition_location = node_location(
                candidate, paddle_root=paddle_root
            )
            if expression is None or condition_location is None:
                continue
            for name in sorted(candidate_refs):
                payload = {
                    'kind': 'branch',
                    'expression': expression,
                    'source_type': 'function_branch',
                    'location': condition_location,
                }
                branch_conditions[name].append(
                    {'condition_id': _condition_id(payload), **payload}
                )

    source_checks: dict[str, list[dict[str, object]]] = {
        name: [] for name in names
    }
    for macro, arguments, line in _enforce_calls(
        implementation,
        first_line=min(function_lines),
        last_line=max(function_lines),
    ):
        for name in names:
            condition = _source_condition(
                macro=macro,
                arguments=arguments,
                parameter=name,
                location={
                    'path': str(entry_location['path']),
                    'line': line,
                    'column': 1,
                },
            )
            if condition is not None:
                source_checks[name].append(condition)

    model_parameters = []
    unresolved = []
    for parameter in parameters:
        name = str(parameter['name'])
        type_name = parameter.get('type_name')
        if not isinstance(type_name, str) or not type_name:
            raise InputBundleError(f'入口参数缺少类型：{name}')
        declaration = node_location(parameter, paddle_root=paddle_root)
        if declaration is None:
            raise InputBundleError(f'入口参数缺少源码位置：{name}')
        role, boundary_relevant = _parameter_role(name)
        interface_payload = {
            'kind': 'type',
            'expression': type_name,
            'source_type': 'interface_definition',
            'location': declaration,
        }
        conditions = [
            {
                'condition_id': _condition_id(interface_payload),
                **interface_payload,
            },
            *branch_conditions[name],
            *source_checks[name],
        ]
        conditions = list(
            {str(item['condition_id']): item for item in conditions}.values()
        )
        function_conditions = [
            item
            for item in conditions
            if item['source_type'] != 'interface_definition'
        ]
        model_parameters.append(
            {
                'parameter_id': f'param-{name}',
                'name': name,
                'type': type_name,
                'role': role,
                'boundary_relevant': boundary_relevant,
                'declaration': declaration,
                'conditions': conditions,
                'uses': list(uses[name].values()),
                'condition_status': (
                    'has_function_condition'
                    if function_conditions
                    else 'type_only'
                ),
            }
        )
        if boundary_relevant and not function_conditions and not uses[name]:
            unresolved.append(
                {
                    'parameter_id': f'param-{name}',
                    'reason': (
                        '入口中没有发现该参数的条件或用途，无法判断它是否影响边界。'
                    ),
                }
            )
    return {
        'schema_version': INPUT_BUNDLE_SCHEMA_VERSION,
        'run_id': run_id,
        'target_id': target.target_id,
        'paddle_commit': paddle_commit,
        'entry': target.entry,
        'entry_location': entry_location,
        'parameters': model_parameters,
        'unresolved_conditions': unresolved,
        'human_confirmations': [],
    }


@dataclass(frozen=True)
class InputBundle:
    directory: Path
    manifest: Path
    manifest_sha256: str
    model_sha256: str
    source_manifest_sha256: str
    parameter_count: int
    boundary_parameter_count: int
    condition_count: int
    unresolved_parameter_count: int

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'model_sha256': self.model_sha256,
            'source_manifest_sha256': self.source_manifest_sha256,
            'parameter_count': self.parameter_count,
            'boundary_parameter_count': self.boundary_parameter_count,
            'condition_count': self.condition_count,
            'unresolved_parameter_count': self.unresolved_parameter_count,
        }


def prepare_input_bundle(
    *,
    project_root: Path,
    run_directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    source_bundle: SourceBundle,
) -> InputBundle:
    directory = run_directory / 'input-model'
    if directory.exists():
        return load_input_bundle(
            project_root=project_root,
            directory=directory,
            paddle_root=paddle_root,
            target=target,
            paddle_commit=paddle_commit,
            source_bundle=source_bundle,
        )
    model = _make_model(
        run_id=run_directory.name,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=paddle_commit,
        source_bundle=source_bundle,
    )
    parameters = model['parameters']
    unresolved = model['unresolved_conditions']
    assert isinstance(parameters, list) and isinstance(unresolved, list)
    temporary = Path(
        tempfile.mkdtemp(prefix='.input-model.', dir=run_directory)
    )
    try:
        model_path = temporary / _MODEL
        _write_json(model_path, model)
        manifest = {
            'schema_version': INPUT_BUNDLE_SCHEMA_VERSION,
            'run_id': run_directory.name,
            'target_id': target.target_id,
            'paddle_commit': paddle_commit,
            'entry': target.entry,
            'source_manifest_sha256': source_bundle.manifest_sha256,
            'model': {
                'path': _MODEL.as_posix(),
                'sha256': _sha256(model_path),
                'parameter_count': len(parameters),
                'boundary_parameter_count': sum(
                    item.get('boundary_relevant') is True for item in parameters
                ),
                'condition_count': sum(
                    len(item.get('conditions', ())) for item in parameters
                ),
                'unresolved_parameter_count': len(unresolved),
            },
        }
        _write_json(temporary / _MANIFEST, manifest)
        temporary.rename(directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return load_input_bundle(
        project_root=project_root,
        directory=directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=paddle_commit,
        source_bundle=source_bundle,
    )


def load_input_bundle(
    *,
    project_root: Path,
    directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    source_bundle: SourceBundle,
) -> InputBundle:
    manifest_path = directory / _MANIFEST
    model_path = directory / _MODEL
    try:
        manifest: Any = json.loads(manifest_path.read_text(encoding='utf-8'))
        model: Any = json.loads(model_path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        json.JSONDecodeError,
        OSError,
        UnicodeError,
    ) as error:
        raise InputBundleError(f'输入描述资料无法读取：{directory}') from error
    if not isinstance(manifest, dict) or set(manifest) != _MANIFEST_FIELDS:
        raise InputBundleError('input manifest 字段集合无效')
    expected = (
        ('schema_version', INPUT_BUNDLE_SCHEMA_VERSION),
        ('run_id', directory.parent.name),
        ('target_id', target.target_id),
        ('paddle_commit', paddle_commit),
        ('entry', target.entry),
        ('source_manifest_sha256', source_bundle.manifest_sha256),
    )
    for field, value in expected:
        if manifest.get(field) != value:
            raise InputBundleError(f'input manifest 的 {field} 不一致')
    summary = manifest.get('model')
    if not isinstance(summary, dict) or set(summary) != _MODEL_SUMMARY_FIELDS:
        raise InputBundleError('input manifest 的 model 字段集合无效')
    if summary.get('path') != _MODEL.as_posix():
        raise InputBundleError('input manifest 的 model 路径无效')
    model_sha256 = summary.get('sha256')
    if not isinstance(model_sha256, str) or not re.fullmatch(
        r'[0-9a-f]{64}', model_sha256
    ):
        raise InputBundleError('input manifest 的 model.sha256 无效')
    if _sha256(model_path) != model_sha256:
        raise InputBundleError('输入描述文件缺失或发生变化')
    expected_model = _make_model(
        run_id=directory.parent.name,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=paddle_commit,
        source_bundle=source_bundle,
    )
    if model != expected_model:
        raise InputBundleError('输入描述与固定源码不一致')
    parameters = model.get('parameters')
    unresolved = model.get('unresolved_conditions')
    assert isinstance(parameters, list) and isinstance(unresolved, list)
    counts = {
        'parameter_count': len(parameters),
        'boundary_parameter_count': sum(
            item.get('boundary_relevant') is True for item in parameters
        ),
        'condition_count': sum(
            len(item.get('conditions', ())) for item in parameters
        ),
        'unresolved_parameter_count': len(unresolved),
    }
    for field, value in counts.items():
        if summary.get(field) != value:
            raise InputBundleError(f'input manifest 的 {field} 不一致')
    return InputBundle(
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        model_sha256=model_sha256,
        source_manifest_sha256=source_bundle.manifest_sha256,
        **counts,
    )
