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

from .dependency_bundle import DependencyBundle
from .dependency_selection import DependencySelectionBundle
from .input_bundle import InputBundle
from .workspace import AnalysisTarget

DEPENDENCY_SOURCE_SCHEMA_VERSION = 1
_RECORD = Path('dependency-source.json')
_MANIFEST = Path('dependency-source-manifest.json')
_MANIFEST_FIELDS = {
    'schema_version',
    'run_id',
    'target_id',
    'paddle_commit',
    'candidate_id',
    'dependency_manifest_sha256',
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
_INCLUDE = re.compile(r'^\s*#\s*include\s*["<]([^">]+)[">]', re.MULTILINE)
_SOURCE_SUFFIXES = {'.h', '.hh', '.hpp', '.cc', '.cpp', '.cu', '.cuh'}
_MAX_INCLUDE_FILES = 64
_MAX_INCLUDE_DEPTH = 4
_MAX_EXPANDED_LINES = 12
_LOOKUP_METHOD = 'bounded-include-and-companion-v2'


class DependencySourceBundleError(ValueError):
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
        raise DependencySourceBundleError(f'无法读取{label}：{path}') from error
    if not isinstance(payload, dict):
        raise DependencySourceBundleError(f'{label}根节点必须是对象')
    return payload


def _candidate(bundle: DependencyBundle, candidate_id: str) -> dict[str, Any]:
    payload = _read_json(
        bundle.directory / 'dependency-candidates.json', '依赖候选'
    )
    candidates = payload.get('candidates')
    if not isinstance(candidates, list):
        raise DependencySourceBundleError('依赖候选结构无效')
    matches = [
        item
        for item in candidates
        if isinstance(item, dict) and item.get('candidate_id') == candidate_id
    ]
    if len(matches) != 1:
        raise DependencySourceBundleError(f'依赖候选不存在：{candidate_id}')
    return matches[0]


def _follow_reason(bundle: DependencySelectionBundle, candidate_id: str) -> str:
    payload = _read_json(
        bundle.directory / 'dependency-selection.json', '依赖选择'
    )
    decisions = payload.get('decisions')
    if not isinstance(decisions, list):
        raise DependencySourceBundleError('依赖选择结构无效')
    matches = [
        item
        for item in decisions
        if isinstance(item, dict) and item.get('candidate_id') == candidate_id
    ]
    if len(matches) != 1:
        raise DependencySourceBundleError(f'依赖选择不存在：{candidate_id}')
    decision = matches[0]
    if decision.get('decision') != 'follow':
        raise DependencySourceBundleError(
            f'只能读取选择为 follow 的依赖：{candidate_id}'
        )
    reason = decision.get('reason')
    if not isinstance(reason, str) or not reason:
        raise DependencySourceBundleError('依赖选择缺少理由')
    return reason


def followed_candidate_ids(
    bundle: DependencySelectionBundle,
) -> tuple[str, ...]:
    payload = _read_json(
        bundle.directory / 'dependency-selection.json', '依赖选择'
    )
    decisions = payload.get('decisions')
    if not isinstance(decisions, list):
        raise DependencySourceBundleError('依赖选择结构无效')
    result = []
    for item in decisions:
        if not isinstance(item, dict):
            raise DependencySourceBundleError('依赖选择内容无效')
        if item.get('decision') != 'follow':
            continue
        candidate_id = item.get('candidate_id')
        if not isinstance(candidate_id, str):
            raise DependencySourceBundleError('依赖选择缺少候选编号')
        result.append(candidate_id)
    return tuple(sorted(result))


def completed_candidate_ids(directory: Path) -> tuple[str, ...]:
    if not directory.exists():
        return ()
    return tuple(
        sorted(
            item.name
            for item in directory.iterdir()
            if item.is_dir()
            and (item / _MANIFEST).is_file()
            and re.fullmatch(r'dep-[0-9a-f]{16}', item.name)
        )
    )


def _input_type(input_bundle: InputBundle, names: object) -> str | None:
    if not isinstance(names, list) or len(names) != 1:
        return None
    payload = _read_json(
        input_bundle.directory / 'input-model.json', '输入资料'
    )
    parameters = payload.get('parameters')
    if not isinstance(parameters, list):
        return None
    for parameter in parameters:
        if isinstance(parameter, dict) and parameter.get('name') == names[0]:
            value = parameter.get('type')
            return value if isinstance(value, str) else None
    return None


def _contains_type_definition(text: str, type_name: str) -> bool:
    return (
        re.search(
            rf'\bclass\s+(?:[A-Z_][A-Z0-9_]*\s+)*'
            rf'{re.escape(type_name)}\b[^;{{]*{{',
            text,
        )
        is not None
    )


def _relevant_include_paths(
    paddle_root: Path,
    seeds: set[Path],
    *,
    function: str,
    type_name: str | None,
) -> tuple[Path, ...]:
    root = paddle_root.resolve()
    queue = [(path, 0) for path in sorted(seeds)]
    seen: set[Path] = set()
    matches: list[tuple[Path, int]] = []
    while queue and len(seen) < _MAX_INCLUDE_FILES:
        relative, depth = queue.pop(0)
        if relative in seen or relative.suffix not in _SOURCE_SUFFIXES:
            continue
        absolute = (root / relative).resolve()
        try:
            absolute.relative_to(root)
            text = absolute.read_text(encoding='utf-8')
        except (ValueError, FileNotFoundError, OSError, UnicodeError):
            continue
        seen.add(relative)
        symbols = _extract_symbols(text, function)
        if symbols and (
            type_name is None or _contains_type_definition(text, type_name)
        ):
            matches.append((relative, depth))
            if not queue or queue[0][1] > depth:
                return tuple(sorted(path for path, _ in matches))
        if depth >= _MAX_INCLUDE_DEPTH:
            continue
        for value in sorted(set(_INCLUDE.findall(text))):
            included = Path(value)
            if (root / included).is_file() and included not in seen:
                queue.append((included, depth + 1))
    return tuple(sorted(path for path, _ in matches))


def _companion_paths(
    paddle_root: Path,
    paths: tuple[Path, ...],
    backend: str,
) -> tuple[Path, ...]:
    result = set(paths)
    backend_name = backend.lower()
    for path in paths:
        if path.suffix not in {'.h', '.hh', '.hpp'}:
            continue
        for suffix in ('.cc', '.cpp', '.cu'):
            sibling = path.with_suffix(suffix)
            if (paddle_root / sibling).is_file():
                result.add(sibling)
        parts = path.parts
        if parts[:3] == ('paddle', 'phi', 'kernels') and len(parts) == 4:
            for suffix in ('.cc', '.cu'):
                backend_path = (
                    Path('paddle/phi/kernels')
                    / backend_name
                    / path.with_suffix(suffix).name
                )
                if (paddle_root / backend_path).is_file():
                    result.add(backend_path)
    return tuple(sorted(result))


def _matching_paren(text: str, opening: int) -> int | None:
    depth = 0
    for index in range(opening, len(text)):
        if text[index] == '(':
            depth += 1
        elif text[index] == ')':
            depth -= 1
            if depth == 0:
                return index
    return None


def _matching_brace(text: str, opening: int) -> int | None:
    depth = 0
    state = 'code'
    index = opening
    while index < len(text):
        char = text[index]
        following = text[index + 1] if index + 1 < len(text) else ''
        if state == 'code':
            if char == '/' and following == '/':
                state = 'line_comment'
                index += 1
            elif char == '/' and following == '*':
                state = 'block_comment'
                index += 1
            elif char == '"':
                state = 'string'
            elif char == "'":
                state = 'character'
            elif char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if depth == 0:
                    return index
        elif state == 'line_comment' and char == '\n':
            state = 'code'
        elif state == 'block_comment' and char == '*' and following == '/':
            state = 'code'
            index += 1
        elif state in {'string', 'character'}:
            if char == '\\':
                index += 1
            elif (state == 'string' and char == '"') or (
                state == 'character' and char == "'"
            ):
                state = 'code'
        index += 1
    return None


def _declaration_prefix(text: str, name_start: int) -> tuple[int, str]:
    line_start = text.rfind('\n', 0, name_start) + 1
    prefix = text[line_start:name_start]
    if re.search(r'(?:->|\.|\breturn\s+)\s*$', prefix):
        return line_start, ''
    signature_prefix = re.sub(r'(?:[A-Za-z_][A-Za-z0-9_]*::)+$', '', prefix)
    if not re.search(r'[A-Za-z_][A-Za-z0-9_:<>*&\s]*\s+$', signature_prefix):
        return line_start, ''
    start = line_start
    previous_start = text.rfind('\n', 0, max(0, line_start - 1)) + 1
    previous = text[previous_start:line_start].strip()
    if previous.startswith('template <'):
        start = previous_start
    return start, prefix


def _extract_symbols(text: str, function: str) -> list[tuple[int, int, str]]:
    short_name = function.rsplit('::', 1)[-1]
    pattern = re.compile(
        rf'\b{re.escape(short_name)}\s*(?:<[^;{{}}()]*>)?\s*\('
    )
    records = []
    for match in pattern.finditer(text):
        start, prefix = _declaration_prefix(text, match.start())
        if not prefix:
            continue
        opening = text.find('(', match.start(), match.end())
        closing = _matching_paren(text, opening)
        if closing is None:
            continue
        tail = closing + 1
        while tail < len(text) and text[tail] not in '{;':
            if text[tail] == '\n' and text[tail : tail + 2] == '\n\n':
                break
            tail += 1
        if tail >= len(text) or text[tail] not in '{;':
            continue
        role = 'declaration'
        end = tail
        if text[tail] == '{':
            matched = _matching_brace(text, tail)
            if matched is None:
                continue
            role = 'definition'
            end = matched
        start_line = text.count('\n', 0, start) + 1
        end_line = text.count('\n', 0, end) + 1
        records.append((start_line, end_line, role))
    return records


def _record_payload(
    *,
    paddle_root: Path,
    target: AnalysisTarget,
    candidate: dict[str, Any],
    reason: str,
    input_bundle: InputBundle,
    output_directory: Path,
) -> dict[str, object]:
    candidate_id = str(candidate['candidate_id'])
    function = str(candidate['function'])
    kind = str(candidate['kind'])
    base = {
        'schema_version': DEPENDENCY_SOURCE_SCHEMA_VERSION,
        'run_id': output_directory.parent.parent.name,
        'target_id': target.target_id,
        'paddle_commit': target.paddle_commit,
        'candidate': {
            'candidate_id': candidate_id,
            'function': function,
            'kind': kind,
            'selection_reason': reason,
            'sites': candidate.get('sites', []),
            'argument_counts': candidate.get('argument_counts', []),
        },
    }
    if function.startswith('std::'):
        return {
            **base,
            'resolution': 'external_contract',
            'lookup': {
                'method': 'namespace-boundary-v1',
                'searched_paths': [],
            },
            'sources': [],
            'expansion': {
                'mode': 'public_contract',
                'reason': '该调用按 C++ 标准库公开接口建模，不展开运行库内部实现。',
            },
            'gaps': [],
        }

    sites = candidate.get('sites')
    seeds = {target.source}
    if isinstance(sites, list):
        for site in sites:
            if isinstance(site, dict) and isinstance(site.get('path'), str):
                seeds.add(Path(site['path']))
    member_type = _input_type(input_bundle, candidate.get('parameter_names'))
    type_name = None
    if kind == 'member_call' and member_type:
        names = re.findall(r'[A-Za-z_][A-Za-z0-9_]*', member_type)
        type_name = names[-1] if names else None
    relevant = _relevant_include_paths(
        paddle_root,
        seeds,
        function=function,
        type_name=type_name,
    )
    search_paths = _companion_paths(paddle_root, relevant, target.backend)

    matches: list[dict[str, object]] = []
    for relative in search_paths:
        absolute = paddle_root / relative
        try:
            text = absolute.read_text(encoding='utf-8')
        except (FileNotFoundError, OSError, UnicodeError):
            continue
        if type_name and not _contains_type_definition(text, type_name):
            continue
        for start_line, end_line, role in _extract_symbols(text, function):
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
    definitions = [item for item in matches if item['role'] == 'definition']
    if not definitions:
        resolution = 'unresolved'
        expansion_mode = 'not_available'
        expansion_reason = '已检查受限源码范围，但没有找到可保存的函数定义。'
        gaps = [
            {
                'code': 'definition-not-found',
                'message': '需要补充明确的实现位置后才能继续分析该依赖。',
            }
        ]
    else:
        resolution = 'source_captured'
        definition_lines = sum(
            int(item['end_line']) - int(item['start_line']) + 1
            for item in definitions
        )
        if len(definitions) == 1 and definition_lines <= _MAX_EXPANDED_LINES:
            expansion_mode = 'inline_allowed'
            expansion_reason = '定义较小，可以在当前依赖分析中有限展开。'
            gaps = []
        else:
            expansion_mode = 'separate_analysis_required'
            expansion_reason = (
                '定义较长或包含多个重载，不能直接当作入口函数的一部分。'
            )
            gaps = [
                {
                    'code': 'separate-analysis-required',
                    'message': '源码已固定保存，但仍需后续工具单独提取条件和调用。',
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
        'expansion': {'mode': expansion_mode, 'reason': expansion_reason},
        'gaps': gaps,
    }


@dataclass(frozen=True)
class DependencySourceBundle:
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


def prepare_dependency_source_bundle(
    *,
    project_root: Path,
    run_directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    candidate_id: str,
    dependency_bundle: DependencyBundle,
    selection_bundle: DependencySelectionBundle,
    input_bundle: InputBundle,
) -> DependencySourceBundle:
    if paddle_commit != target.paddle_commit:
        raise DependencySourceBundleError('目标与运行 commit 不一致')
    candidate = _candidate(dependency_bundle, candidate_id)
    reason = _follow_reason(selection_bundle, candidate_id)
    root = run_directory / 'dependency-sources'
    directory = root / candidate_id
    if directory.exists():
        existing = _read_json(directory / _RECORD, '已有依赖源码记录')
        lookup = existing.get('lookup')
        if isinstance(lookup, dict) and lookup.get('method') in {
            _LOOKUP_METHOD,
            'namespace-boundary-v1',
        }:
            return load_dependency_source_bundle(
                project_root=project_root,
                directory=directory,
                paddle_root=paddle_root,
                target=target,
                paddle_commit=paddle_commit,
                candidate_id=candidate_id,
                dependency_bundle=dependency_bundle,
                selection_bundle=selection_bundle,
                input_bundle=input_bundle,
            )
        root = run_directory / 'dependency-source-corrections'
        directory = root / candidate_id
    if directory.exists():
        return load_dependency_source_bundle(
            project_root=project_root,
            directory=directory,
            paddle_root=paddle_root,
            target=target,
            paddle_commit=paddle_commit,
            candidate_id=candidate_id,
            dependency_bundle=dependency_bundle,
            selection_bundle=selection_bundle,
            input_bundle=input_bundle,
        )
    root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f'.{candidate_id}.', dir=root))
    try:
        record = _record_payload(
            paddle_root=paddle_root,
            target=target,
            candidate=candidate,
            reason=reason,
            input_bundle=input_bundle,
            output_directory=temporary,
        )
        record_path = temporary / _RECORD
        _write_json(record_path, record)
        sources = record['sources']
        gaps = record['gaps']
        assert isinstance(sources, list) and isinstance(gaps, list)
        manifest = {
            'schema_version': DEPENDENCY_SOURCE_SCHEMA_VERSION,
            'run_id': run_directory.name,
            'target_id': target.target_id,
            'paddle_commit': paddle_commit,
            'candidate_id': candidate_id,
            'dependency_manifest_sha256': dependency_bundle.manifest_sha256,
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
    return load_dependency_source_bundle(
        project_root=project_root,
        directory=directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=paddle_commit,
        candidate_id=candidate_id,
        dependency_bundle=dependency_bundle,
        selection_bundle=selection_bundle,
        input_bundle=input_bundle,
    )


def load_dependency_source_bundle(
    *,
    project_root: Path,
    directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    candidate_id: str,
    dependency_bundle: DependencyBundle,
    selection_bundle: DependencySelectionBundle,
    input_bundle: InputBundle,
) -> DependencySourceBundle:
    manifest_path = directory / _MANIFEST
    record_path = directory / _RECORD
    manifest = _read_json(manifest_path, '依赖源码 manifest')
    record = _read_json(record_path, '依赖源码记录')
    if set(manifest) != _MANIFEST_FIELDS:
        raise DependencySourceBundleError('依赖源码 manifest 字段集合无效')
    expected = (
        ('schema_version', DEPENDENCY_SOURCE_SCHEMA_VERSION),
        ('run_id', directory.parent.parent.name),
        ('target_id', target.target_id),
        ('paddle_commit', paddle_commit),
        ('candidate_id', candidate_id),
        ('dependency_manifest_sha256', dependency_bundle.manifest_sha256),
        ('selection_manifest_sha256', selection_bundle.manifest_sha256),
    )
    for field, value in expected:
        if manifest.get(field) != value:
            raise DependencySourceBundleError(
                f'依赖源码 manifest 的 {field} 不一致'
            )
    summary = manifest.get('record')
    if not isinstance(summary, dict) or set(summary) != _RECORD_SUMMARY_FIELDS:
        raise DependencySourceBundleError('依赖源码 manifest 的 record 无效')
    if summary.get('path') != _RECORD.as_posix():
        raise DependencySourceBundleError('依赖源码记录路径无效')
    if summary.get('sha256') != _sha256(record_path):
        raise DependencySourceBundleError('依赖源码记录缺失或发生变化')
    candidate = _candidate(dependency_bundle, candidate_id)
    reason = _follow_reason(selection_bundle, candidate_id)
    record_candidate = record.get('candidate')
    if not isinstance(record_candidate, dict) or record_candidate != {
        'candidate_id': candidate_id,
        'function': candidate.get('function'),
        'kind': candidate.get('kind'),
        'selection_reason': reason,
        'sites': candidate.get('sites', []),
        'argument_counts': candidate.get('argument_counts', []),
    }:
        raise DependencySourceBundleError('依赖源码记录与候选或选择不一致')
    sources = record.get('sources')
    gaps = record.get('gaps')
    if not isinstance(sources, list) or not isinstance(gaps, list):
        raise DependencySourceBundleError('依赖源码记录结构无效')
    for source in sources:
        if not isinstance(source, dict):
            raise DependencySourceBundleError('依赖源码片段结构无效')
        relative = source.get('excerpt_path')
        expected_hash = source.get('excerpt_sha256')
        if not isinstance(relative, str) or not isinstance(expected_hash, str):
            raise DependencySourceBundleError('依赖源码片段缺少哈希')
        excerpt = directory / relative
        if not excerpt.is_file() or _sha256(excerpt) != expected_hash:
            raise DependencySourceBundleError('依赖源码片段缺失或发生变化')
        source_path = source.get('path')
        source_hash = source.get('source_file_sha256')
        if not isinstance(source_path, str) or not isinstance(source_hash, str):
            raise DependencySourceBundleError('依赖源码片段缺少原文件哈希')
        original = (paddle_root / source_path).resolve()
        try:
            original.relative_to(paddle_root.resolve())
        except ValueError as error:
            raise DependencySourceBundleError(
                '依赖源码路径越出 Paddle'
            ) from error
        if not original.is_file() or _sha256(original) != source_hash:
            raise DependencySourceBundleError('依赖原始源码缺失或发生变化')
    counts = {
        'source_count': len(sources),
        'definition_count': sum(
            item.get('role') == 'definition' for item in sources
        ),
        'gap_count': len(gaps),
    }
    for field, value in counts.items():
        if summary.get(field) != value:
            raise DependencySourceBundleError(
                f'依赖源码 manifest 的 {field} 不一致'
            )
    resolution = record.get('resolution')
    if resolution not in {
        'source_captured',
        'external_contract',
        'external_boundary',
        'unresolved',
    }:
        raise DependencySourceBundleError('依赖源码 resolution 无效')
    if summary.get('resolution') != resolution:
        raise DependencySourceBundleError('依赖源码 resolution 不一致')
    return DependencySourceBundle(
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        record_sha256=_sha256(record_path),
        candidate_id=candidate_id,
        resolution=resolution,
        **counts,
    )
