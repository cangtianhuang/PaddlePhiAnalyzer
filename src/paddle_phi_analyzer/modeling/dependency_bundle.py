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
    called_target,
    load_entry_ast,
    node_location,
    referenced_names,
    walk_nodes,
)
from ..frontend.source_bundle import SourceBundle
from ..frontend.workspace import AnalysisTarget
from .input_bundle import InputBundle

DEPENDENCY_BUNDLE_SCHEMA_VERSION = 1
_CANDIDATES = Path('dependency-candidates.json')
_MANIFEST = Path('dependency-manifest.json')
_MANIFEST_FIELDS = {
    'schema_version',
    'run_id',
    'target_id',
    'paddle_commit',
    'entry',
    'source_manifest_sha256',
    'input_manifest_sha256',
    'candidates',
}
_CANDIDATE_SUMMARY_FIELDS = {'path', 'sha256', 'candidate_count', 'site_count'}


class DependencyBundleError(ValueError):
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


def _candidate_id(kind: str, function: str) -> str:
    payload = {'kind': kind, 'function': function}
    return 'dep-' + hashlib.sha256(_canonical_json(payload)).hexdigest()[:16]


def _source_line(paddle_root: Path, location: dict[str, object]) -> str:
    path = paddle_root / str(location['path'])
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
        return lines[int(location['line']) - 1].strip()
    except (FileNotFoundError, IndexError, OSError, UnicodeError) as error:
        raise DependencyBundleError(f'无法读取调用位置：{path}') from error


def _make_candidates(
    *,
    run_id: str,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    source_bundle: SourceBundle,
    input_bundle: InputBundle,
) -> dict[str, object]:
    try:
        function = load_entry_ast(
            source_bundle.directory / 'ast.json', target.entry
        )
    except EntryAstError as error:
        raise DependencyBundleError(str(error)) from error
    parameters = {
        str(child.get('name'))
        for child in function.get('children', ())
        if isinstance(child, dict)
        and child.get('kind') == 'ParmVarDecl'
        and isinstance(child.get('name'), str)
    }
    grouped: dict[tuple[str, str], dict[str, object]] = {}
    for node in walk_nodes(function):
        kind = node.get('kind')
        if kind not in {'CallExpr', 'CXXMemberCallExpr', 'CXXConstructExpr'}:
            continue
        location = node_location(node, paddle_root=paddle_root)
        if location is None:
            continue
        if _source_line(paddle_root, location).startswith('PADDLE_ENFORCE_'):
            continue
        if kind == 'CXXConstructExpr':
            type_name = node.get('type_name')
            if not isinstance(type_name, str) or not type_name:
                continue
            function_name = f'{type_name}::<constructor>'
            candidate_kind = 'constructor'
            resolved = True
        else:
            function_name, resolved = called_target(node)
            if function_name is None:
                continue
            candidate_kind = (
                'member_call' if kind == 'CXXMemberCallExpr' else 'call'
            )
        key = (candidate_kind, function_name)
        candidate = grouped.setdefault(
            key,
            {
                'candidate_id': _candidate_id(candidate_kind, function_name),
                'function': function_name,
                'kind': candidate_kind,
                'relevance': 'unreviewed',
                'reason_required': True,
                'sites': [],
                'parameter_names': [],
                'argument_counts': [],
                'argument_type_sets': [],
                'resolution': [],
            },
        )
        sites = candidate['sites']
        assert isinstance(sites, list)
        if location not in sites:
            sites.append(location)
        names = candidate['parameter_names']
        assert isinstance(names, list)
        for name in sorted(set(referenced_names(node)) & parameters):
            if name not in names:
                names.append(name)
        resolutions = candidate['resolution']
        assert isinstance(resolutions, list)
        resolution = 'resolved' if resolved else 'dependent'
        if resolution not in resolutions:
            resolutions.append(resolution)
        argument_counts = candidate['argument_counts']
        assert isinstance(argument_counts, list)
        children = node.get('children')
        if isinstance(children, list):
            argument_count = (
                len(children)
                if kind == 'CXXConstructExpr'
                else max(0, len(children) - 1)
            )
            if argument_count not in argument_counts:
                argument_counts.append(argument_count)
            arguments = children if kind == 'CXXConstructExpr' else children[1:]
            argument_types = [
                value.get('type_name') if isinstance(value, dict) else None
                for value in arguments
            ]
            argument_types = [
                value if isinstance(value, str) and value else '<unknown>'
                for value in argument_types
            ]
            type_sets = candidate['argument_type_sets']
            assert isinstance(type_sets, list)
            if argument_types not in type_sets:
                type_sets.append(argument_types)
    candidates = sorted(
        grouped.values(), key=lambda item: str(item['candidate_id'])
    )
    return {
        'schema_version': DEPENDENCY_BUNDLE_SCHEMA_VERSION,
        'run_id': run_id,
        'target_id': target.target_id,
        'paddle_commit': paddle_commit,
        'entry': target.entry,
        'source_manifest_sha256': source_bundle.manifest_sha256,
        'input_manifest_sha256': input_bundle.manifest_sha256,
        'candidates': candidates,
        'selection_status': 'awaiting_agent_selection',
    }


@dataclass(frozen=True)
class DependencyBundle:
    directory: Path
    manifest: Path
    manifest_sha256: str
    candidates_sha256: str
    source_manifest_sha256: str
    input_manifest_sha256: str
    candidate_count: int
    site_count: int

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'candidates_sha256': self.candidates_sha256,
            'source_manifest_sha256': self.source_manifest_sha256,
            'input_manifest_sha256': self.input_manifest_sha256,
            'candidate_count': self.candidate_count,
            'site_count': self.site_count,
            'selection_status': 'awaiting_agent_selection',
        }


def prepare_dependency_bundle(
    *,
    project_root: Path,
    run_directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    source_bundle: SourceBundle,
    input_bundle: InputBundle,
) -> DependencyBundle:
    directory = run_directory / 'dependencies'
    if directory.exists():
        return load_dependency_bundle(
            project_root=project_root,
            directory=directory,
            paddle_root=paddle_root,
            target=target,
            paddle_commit=paddle_commit,
            source_bundle=source_bundle,
            input_bundle=input_bundle,
        )
    payload = _make_candidates(
        run_id=run_directory.name,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=paddle_commit,
        source_bundle=source_bundle,
        input_bundle=input_bundle,
    )
    candidates = payload['candidates']
    assert isinstance(candidates, list)
    temporary = Path(
        tempfile.mkdtemp(prefix='.dependencies.', dir=run_directory)
    )
    try:
        candidates_path = temporary / _CANDIDATES
        _write_json(candidates_path, payload)
        manifest = {
            'schema_version': DEPENDENCY_BUNDLE_SCHEMA_VERSION,
            'run_id': run_directory.name,
            'target_id': target.target_id,
            'paddle_commit': paddle_commit,
            'entry': target.entry,
            'source_manifest_sha256': source_bundle.manifest_sha256,
            'input_manifest_sha256': input_bundle.manifest_sha256,
            'candidates': {
                'path': _CANDIDATES.as_posix(),
                'sha256': _sha256(candidates_path),
                'candidate_count': len(candidates),
                'site_count': sum(len(item['sites']) for item in candidates),
            },
        }
        _write_json(temporary / _MANIFEST, manifest)
        temporary.rename(directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return load_dependency_bundle(
        project_root=project_root,
        directory=directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=paddle_commit,
        source_bundle=source_bundle,
        input_bundle=input_bundle,
    )


def load_dependency_bundle(
    *,
    project_root: Path,
    directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    source_bundle: SourceBundle,
    input_bundle: InputBundle,
) -> DependencyBundle:
    manifest_path = directory / _MANIFEST
    candidates_path = directory / _CANDIDATES
    try:
        manifest: Any = json.loads(manifest_path.read_text(encoding='utf-8'))
        payload: Any = json.loads(candidates_path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        json.JSONDecodeError,
        OSError,
        UnicodeError,
    ) as error:
        raise DependencyBundleError(
            f'依赖候选资料无法读取：{directory}'
        ) from error
    if not isinstance(manifest, dict) or set(manifest) != _MANIFEST_FIELDS:
        raise DependencyBundleError('dependency manifest 字段集合无效')
    expected = (
        ('schema_version', DEPENDENCY_BUNDLE_SCHEMA_VERSION),
        ('run_id', directory.parent.name),
        ('target_id', target.target_id),
        ('paddle_commit', paddle_commit),
        ('entry', target.entry),
        ('source_manifest_sha256', source_bundle.manifest_sha256),
        ('input_manifest_sha256', input_bundle.manifest_sha256),
    )
    for field, value in expected:
        if manifest.get(field) != value:
            raise DependencyBundleError(
                f'dependency manifest 的 {field} 不一致'
            )
    summary = manifest.get('candidates')
    if (
        not isinstance(summary, dict)
        or set(summary) != _CANDIDATE_SUMMARY_FIELDS
    ):
        raise DependencyBundleError(
            'dependency manifest 的 candidates 字段无效'
        )
    if summary.get('path') != _CANDIDATES.as_posix():
        raise DependencyBundleError(
            'dependency manifest 的 candidates 路径无效'
        )
    candidates_sha256 = summary.get('sha256')
    if (
        not isinstance(candidates_sha256, str)
        or re.fullmatch(r'[0-9a-f]{64}', candidates_sha256) is None
    ):
        raise DependencyBundleError(
            'dependency manifest 的 candidates.sha256 无效'
        )
    if _sha256(candidates_path) != candidates_sha256:
        raise DependencyBundleError('依赖候选文件缺失或发生变化')
    expected_payload = _make_candidates(
        run_id=directory.parent.name,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=paddle_commit,
        source_bundle=source_bundle,
        input_bundle=input_bundle,
    )
    if payload != expected_payload:
        raise DependencyBundleError('依赖候选与固定源码不一致')
    candidates = payload.get('candidates')
    assert isinstance(candidates, list)
    counts = {
        'candidate_count': len(candidates),
        'site_count': sum(len(item['sites']) for item in candidates),
    }
    for field, value in counts.items():
        if summary.get(field) != value:
            raise DependencyBundleError(
                f'dependency manifest 的 {field} 不一致'
            )
    return DependencyBundle(
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        candidates_sha256=candidates_sha256,
        source_manifest_sha256=source_bundle.manifest_sha256,
        input_manifest_sha256=input_bundle.manifest_sha256,
        **counts,
    )
