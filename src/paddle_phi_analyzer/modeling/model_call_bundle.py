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

from ..frontend.workspace import AnalysisTarget

MODEL_CALL_SCHEMA_VERSION = 1
_RECORD = Path('model-call-candidates.json')
_MANIFEST = Path('model-call-manifest.json')
_CALL_ID = re.compile(r'^mcall-[0-9a-f]{16}$')
_CANDIDATE_ID = re.compile(r'^dep-[0-9a-f]{16}$')
_SHA256 = re.compile(r'^[0-9a-f]{64}$')
_MANIFEST_FIELDS = {
    'schema_version',
    'run_id',
    'target_id',
    'paddle_commit',
    'model_inputs_sha256',
    'record',
}
_RECORD_SUMMARY_FIELDS = {
    'path',
    'sha256',
    'raw_call_count',
    'candidate_count',
    'filtered_group_count',
    'filtered_call_count',
}
_RECORD_FIELDS = {
    'schema_version',
    'run_id',
    'target_id',
    'paddle_commit',
    'model_inputs',
    'policy',
    'selection_status',
    'raw_call_count',
    'candidates',
    'filtered_calls',
}
_MODEL_INPUT_FIELDS = {
    'candidate_id',
    'evidence_id',
    'directory',
    'manifest_sha256',
    'record_sha256',
}
_FILTERS = {
    '__builtin_expect': (
        'compiler_builtin',
        '编译器分支提示不改变边界数据，不继续读取实现。',
    ),
    'move': (
        'language_utility',
        '对象移动只传递已有值，不继续读取运行库实现。',
    ),
    'forward': (
        'language_utility',
        '参数转发只传递已有值，不继续读取运行库实现。',
    ),
}
_DIAGNOSTIC_HELPERS = {
    'Convert': '错误文字参数转换不决定保护条件是否成立。',
    'InvalidArgument': '错误对象构造不决定保护条件是否成立。',
    'Sprintf': '错误文字格式化不决定保护条件是否成立。',
    'code': '读取错误码不改变当前边界数据。',
    'error_message': '读取错误文字不改变当前边界数据。',
}


class ModelCallBundleError(ValueError):
    pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(',', ':'), sort_keys=True
    ).encode()


def _stable_id(prefix: str, *values: object) -> str:
    digest = hashlib.sha256(_canonical_json(values)).hexdigest()[:16]
    return f'{prefix}-{digest}'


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
        raise ModelCallBundleError(f'无法读取{label}：{path}') from error
    if not isinstance(payload, dict):
        raise ModelCallBundleError(f'{label}根节点必须是对象')
    return payload


@dataclass(frozen=True)
class DependencyModelInput:
    candidate_id: str
    evidence_id: str
    directory: Path
    manifest_sha256: str
    record_sha256: str

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'candidate_id': self.candidate_id,
            'evidence_id': self.evidence_id,
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'record_sha256': self.record_sha256,
        }


def _normalized_inputs(
    inputs: tuple[DependencyModelInput, ...],
    project_root: Path,
) -> list[dict[str, object]]:
    candidate_ids = [item.candidate_id for item in inputs]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ModelCallBundleError('依赖模型输入包含重复候选')
    for item in inputs:
        if _CANDIDATE_ID.fullmatch(item.candidate_id) is None:
            raise ModelCallBundleError('依赖模型输入候选编号无效')
        if _SHA256.fullmatch(item.evidence_id) is None:
            raise ModelCallBundleError('依赖模型输入证据编号无效')
        if _SHA256.fullmatch(item.manifest_sha256) is None:
            raise ModelCallBundleError('依赖模型 manifest 哈希无效')
        if _SHA256.fullmatch(item.record_sha256) is None:
            raise ModelCallBundleError('依赖模型记录哈希无效')
    return [
        item.to_dict(project_root)
        for item in sorted(inputs, key=lambda value: value.candidate_id)
    ]


def _read_model_record(
    item: DependencyModelInput,
    *,
    run_directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
) -> dict[str, Any]:
    try:
        item.directory.relative_to(run_directory)
    except ValueError as error:
        raise ModelCallBundleError('依赖模型目录不属于当前运行') from error
    manifest_path = item.directory / 'dependency-model-manifest.json'
    record_path = item.directory / 'dependency-model.json'
    if (
        not manifest_path.is_file()
        or _sha256(manifest_path) != item.manifest_sha256
    ):
        raise ModelCallBundleError('依赖模型 manifest 缺失或发生变化')
    if not record_path.is_file() or _sha256(record_path) != item.record_sha256:
        raise ModelCallBundleError('依赖模型记录缺失或发生变化')
    manifest = _read_json(manifest_path, '依赖模型 manifest')
    record = _read_json(record_path, '依赖模型记录')
    expected = (
        ('run_id', run_directory.name),
        ('target_id', target.target_id),
        ('paddle_commit', paddle_commit),
    )
    for field, value in expected:
        if manifest.get(field) != value or record.get(field) != value:
            raise ModelCallBundleError(f'依赖模型的 {field} 不一致')
    candidate = record.get('candidate')
    if (
        manifest.get('candidate_id') != item.candidate_id
        or not isinstance(candidate, dict)
        or candidate.get('candidate_id') != item.candidate_id
    ):
        raise ModelCallBundleError('依赖模型的 candidate_id 不一致')
    summary = manifest.get('record')
    if not isinstance(summary, dict):
        raise ModelCallBundleError('依赖模型 manifest 缺少记录摘要')
    if summary.get('sha256') != item.record_sha256:
        raise ModelCallBundleError('依赖模型 manifest 与记录哈希不一致')
    return record


def _location(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        return {'path': None, 'line': None, 'column': None}
    return {
        'path': value.get('path')
        if isinstance(value.get('path'), str)
        else None,
        'line': value.get('line')
        if isinstance(value.get('line'), int)
        else None,
        'column': (
            value.get('column')
            if isinstance(value.get('column'), int)
            else None
        ),
    }


def _filter(
    function: str,
    items: list[dict[str, object]],
    diagnostic_lines: set[tuple[str, str, object]],
) -> tuple[str, str] | None:
    if function.startswith('operator'):
        return (
            'language_operator',
            '语言运算符本身不作为独立源码依赖；其数据关系保留在父模型中。',
        )
    if function.startswith('__builtin_'):
        return (
            'compiler_builtin',
            '编译器内建调用没有可跟进的 Paddle 实现。',
        )
    if function in _DIAGNOSTIC_HELPERS and all(
        (
            str(item['parent_candidate_id']),
            str(item['model_id']),
            item['location'].get('line')
            if isinstance(item['location'], dict)
            else None,
        )
        in diagnostic_lines
        for item in items
    ):
        return (
            'diagnostic_helper',
            _DIAGNOSTIC_HELPERS[function],
        )
    return _FILTERS.get(function)


def _model_occurrences(
    record: dict[str, Any],
    model_input: DependencyModelInput,
) -> list[dict[str, object]]:
    candidate = record.get('candidate')
    parent_function = (
        candidate.get('function') if isinstance(candidate, dict) else None
    )
    if not isinstance(parent_function, str) or not parent_function:
        raise ModelCallBundleError('依赖模型缺少父函数')
    models = record.get('functions')
    if not isinstance(models, list):
        raise ModelCallBundleError('依赖模型 functions 无效')
    occurrences = []
    for model in models:
        if not isinstance(model, dict):
            raise ModelCallBundleError('依赖函数模型无效')
        model_id = model.get('model_id')
        nested = model.get('new_dependency_candidates')
        calls = model.get('direct_calls')
        if not isinstance(model_id, str) or not isinstance(nested, list):
            raise ModelCallBundleError('依赖函数模型缺少调用候选')
        if not isinstance(calls, list):
            raise ModelCallBundleError('依赖函数模型缺少直接调用')
        for value in nested:
            if not isinstance(value, dict):
                raise ModelCallBundleError('模型调用候选无效')
            function = value.get('function')
            if not isinstance(function, str) or not function:
                raise ModelCallBundleError('模型调用候选缺少函数名')
            location = _location(value.get('location'))
            matching = next(
                (
                    call
                    for call in calls
                    if isinstance(call, dict)
                    and call.get('function') == function
                    and _location(call.get('location')) == location
                ),
                None,
            )
            occurrences.append(
                {
                    'parent_candidate_id': model_input.candidate_id,
                    'parent_function': parent_function,
                    'model_id': model_id,
                    'function': function,
                    'kind': (
                        matching.get('kind')
                        if isinstance(matching, dict)
                        and isinstance(matching.get('kind'), str)
                        else 'unknown'
                    ),
                    'resolved': (
                        matching.get('resolved') is True
                        if isinstance(matching, dict)
                        else False
                    ),
                    'location': location,
                    'receiver_type': value.get('receiver_type'),
                    'argument_types': value.get('argument_types'),
                    'source_template_parameters': value.get(
                        'source_template_parameters'
                    ),
                }
            )
    return occurrences


def _group_calls(
    occurrences: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for item in occurrences:
        key = (str(item['parent_candidate_id']), str(item['function']))
        groups.setdefault(key, []).append(item)
    diagnostic_lines = {
        (
            str(item['parent_candidate_id']),
            str(item['model_id']),
            item['location'].get('line')
            if isinstance(item['location'], dict)
            else None,
        )
        for item in occurrences
        if item['function'] == '__builtin_expect'
    }
    candidates = []
    filtered = []
    for (parent_id, function), items in sorted(groups.items()):
        unique = {
            (
                str(item['model_id']),
                str(item['kind']),
                bool(item['resolved']),
                json.dumps(item['location'], sort_keys=True),
            ): item
            for item in items
        }
        values = [unique[key] for key in sorted(unique)]
        locations = []
        seen_locations = set()
        for item in values:
            encoded = json.dumps(item['location'], sort_keys=True)
            if encoded not in seen_locations:
                locations.append(item['location'])
                seen_locations.add(encoded)
        base = {
            'function': function,
            'parent_candidate_id': parent_id,
            'parent_function': str(values[0]['parent_function']),
            'model_ids': sorted({str(item['model_id']) for item in values}),
            'kinds': sorted({str(item['kind']) for item in values}),
            'resolved_call_count': sum(
                bool(item['resolved']) for item in values
            ),
            'call_count': len(values),
            'locations': locations,
            'receiver_types': sorted(
                {
                    str(item['receiver_type'])
                    for item in values
                    if isinstance(item.get('receiver_type'), str)
                }
            ),
            'argument_type_sets': sorted(
                {
                    tuple(
                        str(value) if value is not None else '<unknown>'
                        for value in item['argument_types']
                    )
                    for item in values
                    if isinstance(item.get('argument_types'), list)
                }
            ),
            'source_template_parameters': sorted(
                {
                    str(value)
                    for item in values
                    if isinstance(item.get('source_template_parameters'), list)
                    for value in item['source_template_parameters']
                    if isinstance(value, str) and value
                }
            ),
        }
        filter_result = _filter(function, values, diagnostic_lines)
        if filter_result is not None:
            category, reason = filter_result
            filtered.append(
                {**base, 'filter_category': category, 'filter_reason': reason}
            )
            continue
        candidates.append(
            {
                'candidate_id': _stable_id('mcall', parent_id, function),
                **base,
                'relevance': 'unreviewed',
                'reason': (
                    '该调用位于已建模依赖中，需要外部 Agent 决定是否与当前'
                    '边界分析有关。'
                ),
            }
        )
    return candidates, filtered


def _prepare_record(
    *,
    project_root: Path,
    run_directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    model_inputs: tuple[DependencyModelInput, ...],
) -> dict[str, object]:
    normalized_inputs = _normalized_inputs(model_inputs, project_root)
    occurrences = []
    for item in sorted(model_inputs, key=lambda value: value.candidate_id):
        record = _read_model_record(
            item,
            run_directory=run_directory,
            target=target,
            paddle_commit=paddle_commit,
        )
        occurrences.extend(_model_occurrences(record, item))
    candidates, filtered = _group_calls(occurrences)
    return {
        'schema_version': MODEL_CALL_SCHEMA_VERSION,
        'run_id': run_directory.name,
        'target_id': target.target_id,
        'paddle_commit': paddle_commit,
        'model_inputs': normalized_inputs,
        'policy': {
            'id': 'model-call-scope-v1',
            'grouping': 'parent-candidate-and-function',
            'filter_categories': sorted(
                {
                    'compiler_builtin',
                    'diagnostic_helper',
                    'language_operator',
                    'language_utility',
                }
            ),
        },
        'selection_status': 'awaiting_agent_selection',
        'raw_call_count': len(occurrences),
        'candidates': candidates,
        'filtered_calls': filtered,
    }


@dataclass(frozen=True)
class ModelCallBundle:
    directory: Path
    manifest: Path
    manifest_sha256: str
    record_sha256: str
    model_inputs_sha256: str
    raw_call_count: int
    candidate_count: int
    filtered_group_count: int
    filtered_call_count: int

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'record_sha256': self.record_sha256,
            'model_inputs_sha256': self.model_inputs_sha256,
            'raw_call_count': self.raw_call_count,
            'candidate_count': self.candidate_count,
            'filtered_group_count': self.filtered_group_count,
            'filtered_call_count': self.filtered_call_count,
            'selection_status': 'awaiting_agent_selection',
        }


def prepare_model_call_bundle(
    *,
    project_root: Path,
    run_directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    model_inputs: tuple[DependencyModelInput, ...],
) -> ModelCallBundle:
    directory = run_directory / 'model-calls'
    if directory.exists():
        return load_model_call_bundle(
            project_root=project_root,
            directory=directory,
            run_directory=run_directory,
            target=target,
            paddle_commit=paddle_commit,
            model_inputs=model_inputs,
        )
    temporary = Path(
        tempfile.mkdtemp(prefix='.model-calls.', dir=run_directory)
    )
    try:
        record = _prepare_record(
            project_root=project_root,
            run_directory=run_directory,
            target=target,
            paddle_commit=paddle_commit,
            model_inputs=model_inputs,
        )
        record_path = temporary / _RECORD
        _write_json(record_path, record)
        normalized_inputs = record['model_inputs']
        assert isinstance(normalized_inputs, list)
        candidates = record['candidates']
        filtered = record['filtered_calls']
        assert isinstance(candidates, list)
        assert isinstance(filtered, list)
        manifest = {
            'schema_version': MODEL_CALL_SCHEMA_VERSION,
            'run_id': run_directory.name,
            'target_id': target.target_id,
            'paddle_commit': paddle_commit,
            'model_inputs_sha256': hashlib.sha256(
                _canonical_json(normalized_inputs)
            ).hexdigest(),
            'record': {
                'path': _RECORD.as_posix(),
                'sha256': _sha256(record_path),
                'raw_call_count': record['raw_call_count'],
                'candidate_count': len(candidates),
                'filtered_group_count': len(filtered),
                'filtered_call_count': sum(
                    int(item['call_count']) for item in filtered
                ),
            },
        }
        _write_json(temporary / _MANIFEST, manifest)
        temporary.rename(directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return load_model_call_bundle(
        project_root=project_root,
        directory=directory,
        run_directory=run_directory,
        target=target,
        paddle_commit=paddle_commit,
        model_inputs=model_inputs,
    )


def load_model_call_bundle(
    *,
    project_root: Path,
    directory: Path,
    run_directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    model_inputs: tuple[DependencyModelInput, ...],
) -> ModelCallBundle:
    manifest_path = directory / _MANIFEST
    record_path = directory / _RECORD
    manifest = _read_json(manifest_path, '模型调用 manifest')
    record = _read_json(record_path, '模型调用候选')
    if set(manifest) != _MANIFEST_FIELDS or manifest.get('schema_version') != 1:
        raise ModelCallBundleError('模型调用 manifest 字段或版本无效')
    expected_identity = (
        ('run_id', run_directory.name),
        ('target_id', target.target_id),
        ('paddle_commit', paddle_commit),
    )
    for field, value in expected_identity:
        if manifest.get(field) != value:
            raise ModelCallBundleError(f'模型调用 manifest 的 {field} 不一致')
    summary = manifest.get('record')
    if not isinstance(summary, dict) or set(summary) != _RECORD_SUMMARY_FIELDS:
        raise ModelCallBundleError('模型调用 manifest 的记录摘要无效')
    if summary.get('path') != _RECORD.as_posix():
        raise ModelCallBundleError('模型调用记录路径无效')
    record_sha256 = summary.get('sha256')
    if (
        not isinstance(record_sha256, str)
        or _SHA256.fullmatch(record_sha256) is None
    ):
        raise ModelCallBundleError('模型调用记录哈希无效')
    if _sha256(record_path) != record_sha256:
        raise ModelCallBundleError('模型调用记录缺失或发生变化')
    if set(record) != _RECORD_FIELDS or record.get('schema_version') != 1:
        raise ModelCallBundleError('模型调用记录字段或版本无效')
    for field, value in expected_identity:
        if record.get(field) != value:
            raise ModelCallBundleError(f'模型调用记录的 {field} 不一致')
    normalized_inputs = _normalized_inputs(model_inputs, project_root)
    if record.get('model_inputs') != normalized_inputs:
        raise ModelCallBundleError('模型调用记录未绑定当前依赖模型')
    model_inputs_sha256 = hashlib.sha256(
        _canonical_json(normalized_inputs)
    ).hexdigest()
    if manifest.get('model_inputs_sha256') != model_inputs_sha256:
        raise ModelCallBundleError('模型调用输入指纹不一致')
    for item in model_inputs:
        _read_model_record(
            item,
            run_directory=run_directory,
            target=target,
            paddle_commit=paddle_commit,
        )
    if record.get('selection_status') != 'awaiting_agent_selection':
        raise ModelCallBundleError('模型调用候选状态无效')
    candidates = record.get('candidates')
    filtered = record.get('filtered_calls')
    if not isinstance(candidates, list) or not isinstance(filtered, list):
        raise ModelCallBundleError('模型调用候选或过滤记录无效')
    candidate_ids = []
    for candidate in candidates:
        candidate_id = (
            candidate.get('candidate_id')
            if isinstance(candidate, dict)
            else None
        )
        if (
            not isinstance(candidate_id, str)
            or _CALL_ID.fullmatch(candidate_id) is None
        ):
            raise ModelCallBundleError('模型调用候选编号无效')
        candidate_ids.append(candidate_id)
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ModelCallBundleError('模型调用候选编号重复')
    counts = {
        'raw_call_count': record.get('raw_call_count'),
        'candidate_count': len(candidates),
        'filtered_group_count': len(filtered),
        'filtered_call_count': sum(
            int(item.get('call_count', -1))
            for item in filtered
            if isinstance(item, dict)
        ),
    }
    if any(
        not isinstance(value, int) or value < 0 for value in counts.values()
    ):
        raise ModelCallBundleError('模型调用数量无效')
    for field, value in counts.items():
        if summary.get(field) != value:
            raise ModelCallBundleError(f'模型调用 manifest 的 {field} 不一致')
    return ModelCallBundle(
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        record_sha256=record_sha256,
        model_inputs_sha256=model_inputs_sha256,
        **counts,
    )


def model_call_candidate_ids(bundle: ModelCallBundle) -> tuple[str, ...]:
    record = read_model_call_record(bundle)
    candidates = record.get('candidates')
    if not isinstance(candidates, list):
        raise ModelCallBundleError('模型调用候选无效')
    return tuple(
        str(item['candidate_id'])
        for item in candidates
        if isinstance(item, dict) and isinstance(item.get('candidate_id'), str)
    )


def read_model_call_record(bundle: ModelCallBundle) -> dict[str, Any]:
    return _read_json(bundle.directory / _RECORD, '模型调用候选')


def model_call_candidate(
    bundle: ModelCallBundle,
    candidate_id: str,
) -> dict[str, Any]:
    record = read_model_call_record(bundle)
    candidates = record.get('candidates')
    if not isinstance(candidates, list):
        raise ModelCallBundleError('模型调用候选无效')
    matches = [
        item
        for item in candidates
        if isinstance(item, dict) and item.get('candidate_id') == candidate_id
    ]
    if len(matches) != 1:
        raise ModelCallBundleError(f'模型调用候选不存在：{candidate_id}')
    return matches[0]
