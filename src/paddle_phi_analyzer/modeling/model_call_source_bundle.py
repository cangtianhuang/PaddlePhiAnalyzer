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

from ..frontend.source_lookup import (
    companion_paths,
    extract_symbols,
    relevant_include_paths,
    symbol_owner_matches,
)
from ..frontend.workspace import AnalysisTarget
from .model_call_bundle import ModelCallBundle, model_call_candidate
from .model_call_selection import (
    ModelCallSelectionBundle,
    model_call_follow_reason,
)

MODEL_CALL_SOURCE_SCHEMA_VERSION = 1
_RECORD = Path('model-call-source.json')
_MANIFEST = Path('model-call-source-manifest.json')
_CALL_ID = re.compile(r'^mcall-[0-9a-f]{16}$')
_MANIFEST_FIELDS = {
    'schema_version',
    'run_id',
    'target_id',
    'paddle_commit',
    'candidate_id',
    'model_call_manifest_sha256',
    'selection_manifest_sha256',
    'record',
}
_RECORD_SUMMARY_FIELDS = {
    'path',
    'sha256',
    'resolution',
    'source_count',
    'definition_count',
    'gap_count',
}
_MAX_EXPANDED_LINES = 12
_LOOKUP_METHOD = 'bounded-model-call-source-v2'
_COMMON_EXTERNAL_MEMBERS = {'data', 'read', 'resize'}


class ModelCallSourceBundleError(ValueError):
    pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
        raise ModelCallSourceBundleError(f'无法读取{label}：{path}') from error
    if not isinstance(payload, dict):
        raise ModelCallSourceBundleError(f'{label}根节点必须是对象')
    return payload


def completed_model_call_source_ids(directory: Path) -> tuple[str, ...]:
    if not directory.is_dir():
        return ()
    return tuple(
        sorted(
            item.name
            for item in directory.iterdir()
            if item.is_dir()
            and _CALL_ID.fullmatch(item.name)
            and (item / _MANIFEST).is_file()
        )
    )


def _sites(candidate: dict[str, Any]) -> list[dict[str, object]]:
    locations = candidate.get('locations')
    if not isinstance(locations, list):
        raise ModelCallSourceBundleError('模型调用候选缺少位置')
    result = []
    for location in locations:
        if not isinstance(location, dict):
            raise ModelCallSourceBundleError('模型调用候选位置无效')
        path = location.get('path')
        line = location.get('line')
        column = location.get('column')
        if path is not None and not isinstance(path, str):
            raise ModelCallSourceBundleError('模型调用候选路径无效')
        if line is not None and not isinstance(line, int):
            raise ModelCallSourceBundleError('模型调用候选行号无效')
        if column is not None and not isinstance(column, int):
            raise ModelCallSourceBundleError('模型调用候选列号无效')
        result.append({'path': path, 'line': line, 'column': column})
    return result


def _argument_type_sets(candidate: dict[str, Any]) -> list[list[str]]:
    values = candidate.get('argument_type_sets')
    if not isinstance(values, list):
        raise ModelCallSourceBundleError(
            '模型调用候选的 argument_type_sets 无效'
        )
    normalized = {
        tuple(
            value if isinstance(value, str) and value else '<unknown>'
            for value in item
        )
        for item in values
        if isinstance(item, list)
    }
    return [list(item) for item in sorted(normalized)]


def _is_probable_external_member(candidate: dict[str, Any]) -> bool:
    function = candidate.get('function')
    kinds = candidate.get('kinds')
    if (
        function not in _COMMON_EXTERNAL_MEMBERS
        or not isinstance(kinds, list)
        or not kinds
        or set(kinds) != {'CXXMemberCallExpr'}
    ):
        return False
    if function != 'data':
        return True
    receiver_types = candidate.get('receiver_types')
    if not isinstance(receiver_types, list) or len(receiver_types) != 1:
        return False
    receiver = str(receiver_types[0]).replace('const ', '').strip()
    return receiver.startswith(
        ('std::vector<', 'std::array<', 'std::basic_string<')
    )


def _candidate_search_paths(
    *,
    paddle_root: Path,
    target: AnalysisTarget,
    candidate: dict[str, Any],
) -> tuple[Path, ...]:
    function = candidate.get('function')
    if not isinstance(function, str) or not function:
        raise ModelCallSourceBundleError('模型调用候选缺少函数名')
    seeds = {target.source}
    for site in _sites(candidate):
        if isinstance(site['path'], str):
            seeds.add(Path(site['path']))
    receiver_types = candidate.get('receiver_types')
    type_name = None
    if isinstance(receiver_types, list) and len(receiver_types) == 1:
        type_name = re.sub(
            r'\b(?:const|volatile)\b|[&*]', '', str(receiver_types[0])
        ).strip()
        type_name = type_name.rsplit('::', 1)[-1]
    relevant = relevant_include_paths(
        paddle_root,
        seeds,
        function=function,
        type_name=type_name,
    )
    return companion_paths(paddle_root, relevant, target.backend)


def _source_matches(
    *,
    paddle_root: Path,
    candidate: dict[str, Any],
    search_paths: tuple[Path, ...],
    output_directory: Path,
) -> list[dict[str, object]]:
    function = candidate.get('function')
    if not isinstance(function, str) or not function:
        raise ModelCallSourceBundleError('模型调用候选缺少函数名')
    matches: list[dict[str, object]] = []
    receiver_types = candidate.get('receiver_types')
    type_name = None
    if isinstance(receiver_types, list) and len(receiver_types) == 1:
        type_name = str(receiver_types[0])
    for relative in search_paths:
        absolute = (paddle_root / relative).resolve()
        try:
            absolute.relative_to(paddle_root.resolve())
            text = absolute.read_text(encoding='utf-8')
        except (ValueError, FileNotFoundError, OSError, UnicodeError):
            continue
        for start_line, end_line, role in extract_symbols(text, function):
            if not symbol_owner_matches(
                text,
                start_line=start_line,
                end_line=end_line,
                function=function,
                type_name=type_name,
            ):
                continue
            excerpt = (
                '\n'.join(text.splitlines()[start_line - 1 : end_line]) + '\n'
            )
            excerpt_name = f'source-{len(matches) + 1:02d}.txt'
            excerpt_path = output_directory / excerpt_name
            excerpt_path.write_text(excerpt, encoding='utf-8')
            matches.append(
                {
                    'role': role,
                    'path': relative.as_posix(),
                    'start_line': start_line,
                    'end_line': end_line,
                    'source_file_sha256': _sha256(absolute),
                    'excerpt_path': excerpt_name,
                    'excerpt_sha256': _sha256(excerpt_path),
                    'extraction': 'bounded-text-signature-v1',
                }
            )
    matches.sort(
        key=lambda item: (
            str(item['path']),
            int(item['start_line']),
            str(item['role']),
        )
    )
    return matches


def _record_payload(
    *,
    run_directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    candidate: dict[str, Any],
    selection_reason: str,
    output_directory: Path,
) -> dict[str, object]:
    candidate_id = candidate.get('candidate_id')
    function = candidate.get('function')
    parent_candidate_id = candidate.get('parent_candidate_id')
    parent_function = candidate.get('parent_function')
    if not all(
        isinstance(value, str) and value
        for value in (
            candidate_id,
            function,
            parent_candidate_id,
            parent_function,
        )
    ):
        raise ModelCallSourceBundleError('模型调用候选身份无效')
    candidate_record: dict[str, object] = {
        'candidate_id': candidate_id,
        'function': function,
        'parent_candidate_id': parent_candidate_id,
        'parent_function': parent_function,
        'selection_reason': selection_reason,
        'sites': _sites(candidate),
        'receiver_types': candidate.get('receiver_types', []),
        'argument_counts': sorted(
            {
                len(item)
                for item in candidate.get('argument_type_sets', [])
                if isinstance(item, list)
            }
        ),
    }
    if 'argument_type_sets' in candidate:
        candidate_record['argument_type_sets'] = _argument_type_sets(candidate)
    if 'source_template_parameters' in candidate:
        candidate_record['source_template_parameters'] = sorted(
            {
                value
                for value in candidate.get('source_template_parameters', [])
                if isinstance(value, str) and value
            }
        )
    base = {
        'schema_version': MODEL_CALL_SOURCE_SCHEMA_VERSION,
        'run_id': run_directory.name,
        'target_id': target.target_id,
        'paddle_commit': paddle_commit,
        'candidate': candidate_record,
    }
    search_paths = _candidate_search_paths(
        paddle_root=paddle_root,
        target=target,
        candidate=candidate,
    )
    external_member = _is_probable_external_member(candidate)
    matches = (
        []
        if external_member
        else _source_matches(
            paddle_root=paddle_root,
            candidate=candidate,
            search_paths=search_paths,
            output_directory=output_directory,
        )
    )
    definitions = [item for item in matches if item['role'] == 'definition']
    if definitions:
        resolution = 'source_captured'
        definition_lines = sum(
            int(item['end_line']) - int(item['start_line']) + 1
            for item in definitions
        )
        if len(definitions) == 1 and definition_lines <= _MAX_EXPANDED_LINES:
            expansion = {
                'mode': 'inline_allowed',
                'reason': '定义较小，可以在当前调用分析中有限展开。',
            }
            gaps = []
        else:
            expansion = {
                'mode': 'separate_analysis_required',
                'reason': '定义较长或包含多个重载，需要后续单独建模。',
            }
            gaps = [
                {
                    'code': 'separate-analysis-required',
                    'message': '源码已固定保存，但尚未提取内部条件和调用。',
                }
            ]
    elif external_member:
        resolution = 'external_contract'
        expansion = {
            'mode': 'public_contract',
            'reason': '该成员按 C++ 标准库公开接口建模，不展开运行库内部实现。',
        }
        gaps = []
    else:
        resolution = 'unresolved'
        expansion = {
            'mode': 'not_available',
            'reason': '已检查受限源码范围，但没有找到可保存的函数定义。',
        }
        gaps = [
            {
                'code': 'definition-not-found',
                'message': '需要补充明确的实现位置后才能继续分析该调用。',
            }
        ]
    return {
        **base,
        'resolution': resolution,
        'lookup': {
            'method': _LOOKUP_METHOD,
            'searched_paths': [path.as_posix() for path in search_paths],
        },
        'sources': matches,
        'expansion': expansion,
        'gaps': gaps,
    }


@dataclass(frozen=True)
class ModelCallSourceBundle:
    directory: Path
    manifest: Path
    manifest_sha256: str
    record_sha256: str
    candidate_id: str
    resolution: str
    source_count: int
    definition_count: int
    gap_count: int

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'record_sha256': self.record_sha256,
            'candidate_id': self.candidate_id,
            'resolution': self.resolution,
            'source_count': self.source_count,
            'definition_count': self.definition_count,
            'gap_count': self.gap_count,
        }


def prepare_model_call_source_bundle(
    *,
    project_root: Path,
    run_directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    candidate_id: str,
    model_call_bundle: ModelCallBundle,
    selection_bundle: ModelCallSelectionBundle,
) -> ModelCallSourceBundle:
    if paddle_commit != target.paddle_commit:
        raise ModelCallSourceBundleError('目标与运行 commit 不一致')
    if _CALL_ID.fullmatch(candidate_id) is None:
        raise ModelCallSourceBundleError('模型调用候选编号无效')
    candidate = model_call_candidate(model_call_bundle, candidate_id)
    selection_reason = model_call_follow_reason(selection_bundle, candidate_id)
    root = run_directory / 'model-call-sources'
    directory = root / candidate_id
    if directory.exists():
        existing = _read_json(directory / _RECORD, '已有模型调用源码记录')
        lookup = existing.get('lookup')
        if isinstance(lookup, dict) and lookup.get('method') == _LOOKUP_METHOD:
            return load_model_call_source_bundle(
                project_root=project_root,
                directory=directory,
                run_directory=run_directory,
                paddle_root=paddle_root,
                target=target,
                paddle_commit=paddle_commit,
                candidate_id=candidate_id,
                model_call_bundle=model_call_bundle,
                selection_bundle=selection_bundle,
            )
        root = run_directory / 'model-call-source-corrections'
        directory = root / candidate_id
    if directory.exists():
        return load_model_call_source_bundle(
            project_root=project_root,
            directory=directory,
            run_directory=run_directory,
            paddle_root=paddle_root,
            target=target,
            paddle_commit=paddle_commit,
            candidate_id=candidate_id,
            model_call_bundle=model_call_bundle,
            selection_bundle=selection_bundle,
        )
    root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f'.{candidate_id}.', dir=root))
    try:
        record = _record_payload(
            run_directory=run_directory,
            paddle_root=paddle_root,
            target=target,
            paddle_commit=paddle_commit,
            candidate=candidate,
            selection_reason=selection_reason,
            output_directory=temporary,
        )
        record_path = temporary / _RECORD
        _write_json(record_path, record)
        sources = record['sources']
        gaps = record['gaps']
        assert isinstance(sources, list) and isinstance(gaps, list)
        manifest = {
            'schema_version': MODEL_CALL_SOURCE_SCHEMA_VERSION,
            'run_id': run_directory.name,
            'target_id': target.target_id,
            'paddle_commit': paddle_commit,
            'candidate_id': candidate_id,
            'model_call_manifest_sha256': model_call_bundle.manifest_sha256,
            'selection_manifest_sha256': selection_bundle.manifest_sha256,
            'record': {
                'path': _RECORD.as_posix(),
                'sha256': _sha256(record_path),
                'resolution': record['resolution'],
                'source_count': len(sources),
                'definition_count': sum(
                    item.get('role') == 'definition' for item in sources
                ),
                'gap_count': len(gaps),
            },
        }
        _write_json(temporary / _MANIFEST, manifest)
        temporary.rename(directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return load_model_call_source_bundle(
        project_root=project_root,
        directory=directory,
        run_directory=run_directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=paddle_commit,
        candidate_id=candidate_id,
        model_call_bundle=model_call_bundle,
        selection_bundle=selection_bundle,
    )


def load_model_call_source_bundle(
    *,
    project_root: Path,
    directory: Path,
    run_directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    candidate_id: str,
    model_call_bundle: ModelCallBundle,
    selection_bundle: ModelCallSelectionBundle,
) -> ModelCallSourceBundle:
    manifest_path = directory / _MANIFEST
    record_path = directory / _RECORD
    manifest = _read_json(manifest_path, '模型调用源码 manifest')
    record = _read_json(record_path, '模型调用源码记录')
    if set(manifest) != _MANIFEST_FIELDS:
        raise ModelCallSourceBundleError('模型调用源码 manifest 字段集合无效')
    expected = (
        ('schema_version', MODEL_CALL_SOURCE_SCHEMA_VERSION),
        ('run_id', run_directory.name),
        ('target_id', target.target_id),
        ('paddle_commit', paddle_commit),
        ('candidate_id', candidate_id),
        ('model_call_manifest_sha256', model_call_bundle.manifest_sha256),
        ('selection_manifest_sha256', selection_bundle.manifest_sha256),
    )
    for field, value in expected:
        if manifest.get(field) != value:
            raise ModelCallSourceBundleError(
                f'模型调用源码 manifest 的 {field} 不一致'
            )
    summary = manifest.get('record')
    if not isinstance(summary, dict) or set(summary) != _RECORD_SUMMARY_FIELDS:
        raise ModelCallSourceBundleError('模型调用源码记录摘要无效')
    if summary.get('path') != _RECORD.as_posix():
        raise ModelCallSourceBundleError('模型调用源码记录路径无效')
    if not record_path.is_file() or summary.get('sha256') != _sha256(
        record_path
    ):
        raise ModelCallSourceBundleError('模型调用源码记录缺失或发生变化')
    candidate = model_call_candidate(model_call_bundle, candidate_id)
    selection_reason = model_call_follow_reason(selection_bundle, candidate_id)
    expected_candidate: dict[str, object] = {
        'candidate_id': candidate_id,
        'function': candidate.get('function'),
        'parent_candidate_id': candidate.get('parent_candidate_id'),
        'parent_function': candidate.get('parent_function'),
        'selection_reason': selection_reason,
        'sites': _sites(candidate),
        'receiver_types': candidate.get('receiver_types', []),
        'argument_counts': sorted(
            {
                len(item)
                for item in candidate.get('argument_type_sets', [])
                if isinstance(item, list)
            }
        ),
    }
    if 'argument_type_sets' in candidate:
        expected_candidate['argument_type_sets'] = _argument_type_sets(
            candidate
        )
    if 'source_template_parameters' in candidate:
        expected_candidate['source_template_parameters'] = sorted(
            {
                value
                for value in candidate.get('source_template_parameters', [])
                if isinstance(value, str) and value
            }
        )
    if record.get('candidate') != expected_candidate:
        raise ModelCallSourceBundleError('模型调用源码与候选或选择不一致')
    identity = (
        ('schema_version', MODEL_CALL_SOURCE_SCHEMA_VERSION),
        ('run_id', run_directory.name),
        ('target_id', target.target_id),
        ('paddle_commit', paddle_commit),
    )
    for field, value in identity:
        if record.get(field) != value:
            raise ModelCallSourceBundleError(f'模型调用源码的 {field} 不一致')
    sources = record.get('sources')
    gaps = record.get('gaps')
    if not isinstance(sources, list) or not isinstance(gaps, list):
        raise ModelCallSourceBundleError('模型调用源码记录结构无效')
    for source in sources:
        if not isinstance(source, dict):
            raise ModelCallSourceBundleError('模型调用源码片段无效')
        excerpt_name = source.get('excerpt_path')
        excerpt_sha256 = source.get('excerpt_sha256')
        if not isinstance(excerpt_name, str) or not isinstance(
            excerpt_sha256, str
        ):
            raise ModelCallSourceBundleError('模型调用源码片段缺少哈希')
        excerpt = directory / excerpt_name
        if not excerpt.is_file() or _sha256(excerpt) != excerpt_sha256:
            raise ModelCallSourceBundleError('模型调用源码片段缺失或发生变化')
        source_name = source.get('path')
        source_sha256 = source.get('source_file_sha256')
        if not isinstance(source_name, str) or not isinstance(
            source_sha256, str
        ):
            raise ModelCallSourceBundleError('模型调用源码缺少原文件哈希')
        original = (paddle_root / source_name).resolve()
        try:
            original.relative_to(paddle_root.resolve())
        except ValueError as error:
            raise ModelCallSourceBundleError(
                '模型调用源码路径越出 Paddle'
            ) from error
        if not original.is_file() or _sha256(original) != source_sha256:
            raise ModelCallSourceBundleError('模型调用原始源码缺失或发生变化')
    counts = {
        'source_count': len(sources),
        'definition_count': sum(
            item.get('role') == 'definition' for item in sources
        ),
        'gap_count': len(gaps),
    }
    for field, value in counts.items():
        if summary.get(field) != value:
            raise ModelCallSourceBundleError(
                f'模型调用源码 manifest 的 {field} 不一致'
            )
    resolution = record.get('resolution')
    if resolution not in {
        'source_captured',
        'external_contract',
        'external_boundary',
        'unresolved',
    }:
        raise ModelCallSourceBundleError('模型调用源码 resolution 无效')
    if summary.get('resolution') != resolution:
        raise ModelCallSourceBundleError('模型调用源码 resolution 不一致')
    return ModelCallSourceBundle(
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        record_sha256=_sha256(record_path),
        candidate_id=candidate_id,
        resolution=resolution,
        **counts,
    )
