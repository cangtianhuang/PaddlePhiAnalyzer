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
from .workspace import AnalysisTarget

DEPENDENCY_SELECTION_SCHEMA_VERSION = 1
_SELECTION = Path('dependency-selection.json')
_MANIFEST = Path('selection-manifest.json')
_REQUEST_FIELDS = {
    'schema_version',
    'run_id',
    'target_id',
    'paddle_commit',
    'dependency_evidence_id',
    'dependency_manifest_sha256',
    'decisions',
}
_DECISION_FIELDS = {'candidate_id', 'decision', 'reason'}
_MANIFEST_FIELDS = {
    'schema_version',
    'run_id',
    'target_id',
    'paddle_commit',
    'dependency_evidence_id',
    'dependency_manifest_sha256',
    'request_sha256',
    'selection',
}
_SELECTION_SUMMARY_FIELDS = {
    'path',
    'sha256',
    'decision_count',
    'follow_count',
    'exclude_count',
}


class DependencySelectionError(ValueError):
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


def _read_candidates(bundle: DependencyBundle) -> tuple[str, ...]:
    path = bundle.directory / 'dependency-candidates.json'
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        json.JSONDecodeError,
        OSError,
        UnicodeError,
    ) as error:
        raise DependencySelectionError(f'无法读取依赖候选：{path}') from error
    candidates = (
        payload.get('candidates') if isinstance(payload, dict) else None
    )
    if not isinstance(candidates, list):
        raise DependencySelectionError('依赖候选结构无效')
    result = []
    for candidate in candidates:
        candidate_id = (
            candidate.get('candidate_id')
            if isinstance(candidate, dict)
            else None
        )
        if not isinstance(candidate_id, str) or not candidate_id:
            raise DependencySelectionError('依赖候选缺少编号')
        result.append(candidate_id)
    if len(result) != len(set(result)):
        raise DependencySelectionError('依赖候选编号重复')
    return tuple(result)


def _load_request(
    path: Path,
    *,
    run_id: str,
    target: AnalysisTarget,
    paddle_commit: str,
    dependency_bundle: DependencyBundle,
    dependency_evidence_id: str,
) -> tuple[dict[str, object], str]:
    try:
        payload: Any = json.loads(path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        json.JSONDecodeError,
        OSError,
        UnicodeError,
    ) as error:
        raise DependencySelectionError(
            f'依赖选择请求无法读取：{path}'
        ) from error
    if not isinstance(payload, dict) or set(payload) != _REQUEST_FIELDS:
        raise DependencySelectionError('依赖选择请求字段集合无效')
    expected = (
        ('schema_version', DEPENDENCY_SELECTION_SCHEMA_VERSION),
        ('run_id', run_id),
        ('target_id', target.target_id),
        ('paddle_commit', paddle_commit),
        ('dependency_evidence_id', dependency_evidence_id),
        ('dependency_manifest_sha256', dependency_bundle.manifest_sha256),
    )
    for field, value in expected:
        if payload.get(field) != value:
            raise DependencySelectionError(f'依赖选择请求的 {field} 不一致')
    decisions = payload.get('decisions')
    if not isinstance(decisions, list):
        raise DependencySelectionError('依赖选择请求的 decisions 必须是数组')
    normalized = []
    seen = set()
    for decision in decisions:
        if not isinstance(decision, dict) or set(decision) != _DECISION_FIELDS:
            raise DependencySelectionError('依赖选择决定字段集合无效')
        candidate_id = decision.get('candidate_id')
        value = decision.get('decision')
        reason = decision.get('reason')
        if not isinstance(candidate_id, str) or not candidate_id:
            raise DependencySelectionError('依赖选择决定缺少候选编号')
        if candidate_id in seen:
            raise DependencySelectionError(
                f'依赖候选被重复选择：{candidate_id}'
            )
        if value not in {'follow', 'exclude'}:
            raise DependencySelectionError(f'依赖选择值无效：{candidate_id}')
        if not isinstance(reason, str) or not reason.strip():
            raise DependencySelectionError(f'依赖选择缺少理由：{candidate_id}')
        seen.add(candidate_id)
        normalized.append(
            {
                'candidate_id': candidate_id,
                'decision': value,
                'reason': reason.strip(),
            }
        )
    candidates = set(_read_candidates(dependency_bundle))
    if seen != candidates:
        missing = ', '.join(sorted(candidates - seen)) or '无'
        unknown = ', '.join(sorted(seen - candidates)) or '无'
        raise DependencySelectionError(
            f'依赖选择必须覆盖全部候选；缺少：{missing}；未知：{unknown}'
        )
    normalized.sort(key=lambda item: str(item['candidate_id']))
    result = {
        'schema_version': DEPENDENCY_SELECTION_SCHEMA_VERSION,
        'run_id': run_id,
        'target_id': target.target_id,
        'paddle_commit': paddle_commit,
        'dependency_evidence_id': dependency_evidence_id,
        'dependency_manifest_sha256': dependency_bundle.manifest_sha256,
        'decisions': normalized,
    }
    return result, hashlib.sha256(_canonical_json(payload)).hexdigest()


@dataclass(frozen=True)
class DependencySelectionBundle:
    directory: Path
    manifest: Path
    manifest_sha256: str
    selection_sha256: str
    dependency_manifest_sha256: str
    dependency_evidence_id: str
    request_sha256: str
    decision_count: int
    follow_count: int
    exclude_count: int

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'selection_sha256': self.selection_sha256,
            'dependency_manifest_sha256': self.dependency_manifest_sha256,
            'dependency_evidence_id': self.dependency_evidence_id,
            'request_sha256': self.request_sha256,
            'decision_count': self.decision_count,
            'follow_count': self.follow_count,
            'exclude_count': self.exclude_count,
        }


def prepare_dependency_selection(
    *,
    project_root: Path,
    run_directory: Path,
    request_path: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    dependency_bundle: DependencyBundle,
    dependency_evidence_id: str,
) -> DependencySelectionBundle:
    directory = run_directory / 'dependency-selection'
    selection, request_sha256 = _load_request(
        request_path,
        run_id=run_directory.name,
        target=target,
        paddle_commit=paddle_commit,
        dependency_bundle=dependency_bundle,
        dependency_evidence_id=dependency_evidence_id,
    )
    if directory.exists():
        return load_dependency_selection(
            project_root=project_root,
            directory=directory,
            target=target,
            paddle_commit=paddle_commit,
            dependency_bundle=dependency_bundle,
            dependency_evidence_id=dependency_evidence_id,
            expected_selection=selection,
            expected_request_sha256=request_sha256,
        )
    decisions = selection['decisions']
    assert isinstance(decisions, list)
    temporary = Path(
        tempfile.mkdtemp(prefix='.dependency-selection.', dir=run_directory)
    )
    try:
        selection_path = temporary / _SELECTION
        _write_json(selection_path, selection)
        follow_count = sum(item['decision'] == 'follow' for item in decisions)
        manifest = {
            'schema_version': DEPENDENCY_SELECTION_SCHEMA_VERSION,
            'run_id': run_directory.name,
            'target_id': target.target_id,
            'paddle_commit': paddle_commit,
            'dependency_evidence_id': dependency_evidence_id,
            'dependency_manifest_sha256': dependency_bundle.manifest_sha256,
            'request_sha256': request_sha256,
            'selection': {
                'path': _SELECTION.as_posix(),
                'sha256': _sha256(selection_path),
                'decision_count': len(decisions),
                'follow_count': follow_count,
                'exclude_count': len(decisions) - follow_count,
            },
        }
        _write_json(temporary / _MANIFEST, manifest)
        temporary.rename(directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return load_dependency_selection(
        project_root=project_root,
        directory=directory,
        target=target,
        paddle_commit=paddle_commit,
        dependency_bundle=dependency_bundle,
        dependency_evidence_id=dependency_evidence_id,
        expected_selection=selection,
        expected_request_sha256=request_sha256,
    )


def load_dependency_selection(
    *,
    project_root: Path,
    directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    dependency_bundle: DependencyBundle,
    dependency_evidence_id: str,
    expected_selection: dict[str, object] | None = None,
    expected_request_sha256: str | None = None,
) -> DependencySelectionBundle:
    manifest_path = directory / _MANIFEST
    selection_path = directory / _SELECTION
    try:
        manifest: Any = json.loads(manifest_path.read_text(encoding='utf-8'))
        selection: Any = json.loads(selection_path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        json.JSONDecodeError,
        OSError,
        UnicodeError,
    ) as error:
        raise DependencySelectionError(
            f'依赖选择资料无法读取：{directory}'
        ) from error
    if not isinstance(manifest, dict) or set(manifest) != _MANIFEST_FIELDS:
        raise DependencySelectionError('selection manifest 字段集合无效')
    expected = (
        ('schema_version', DEPENDENCY_SELECTION_SCHEMA_VERSION),
        ('run_id', directory.parent.name),
        ('target_id', target.target_id),
        ('paddle_commit', paddle_commit),
        ('dependency_evidence_id', dependency_evidence_id),
        ('dependency_manifest_sha256', dependency_bundle.manifest_sha256),
    )
    for field, value in expected:
        if manifest.get(field) != value:
            raise DependencySelectionError(
                f'selection manifest 的 {field} 不一致'
            )
    summary = manifest.get('selection')
    if (
        not isinstance(summary, dict)
        or set(summary) != _SELECTION_SUMMARY_FIELDS
    ):
        raise DependencySelectionError(
            'selection manifest 的 selection 字段无效'
        )
    if summary.get('path') != _SELECTION.as_posix():
        raise DependencySelectionError(
            'selection manifest 的 selection 路径无效'
        )
    selection_sha256 = summary.get('sha256')
    if (
        not isinstance(selection_sha256, str)
        or re.fullmatch(r'[0-9a-f]{64}', selection_sha256) is None
    ):
        raise DependencySelectionError(
            'selection manifest 的 selection.sha256 无效'
        )
    if _sha256(selection_path) != selection_sha256:
        raise DependencySelectionError('依赖选择文件缺失或发生变化')
    if not isinstance(selection, dict) or set(selection) != _REQUEST_FIELDS:
        raise DependencySelectionError('依赖选择内容字段集合无效')
    selection_expected = (
        ('schema_version', DEPENDENCY_SELECTION_SCHEMA_VERSION),
        ('run_id', directory.parent.name),
        ('target_id', target.target_id),
        ('paddle_commit', paddle_commit),
        ('dependency_evidence_id', dependency_evidence_id),
        ('dependency_manifest_sha256', dependency_bundle.manifest_sha256),
    )
    for field, value in selection_expected:
        if selection.get(field) != value:
            raise DependencySelectionError(f'依赖选择内容的 {field} 不一致')
    if expected_selection is not None and selection != expected_selection:
        raise DependencySelectionError('已有依赖选择与本次请求不一致')
    request_sha256 = manifest.get('request_sha256')
    if (
        not isinstance(request_sha256, str)
        or re.fullmatch(r'[0-9a-f]{64}', request_sha256) is None
    ):
        raise DependencySelectionError(
            'selection manifest 的 request_sha256 无效'
        )
    if (
        expected_request_sha256 is not None
        and request_sha256 != expected_request_sha256
    ):
        raise DependencySelectionError('已有依赖选择与本次请求哈希不一致')
    decisions = selection.get('decisions')
    if not isinstance(decisions, list):
        raise DependencySelectionError('依赖选择内容无效')
    selected_ids = []
    for decision in decisions:
        if not isinstance(decision, dict) or set(decision) != _DECISION_FIELDS:
            raise DependencySelectionError('依赖选择决定字段集合无效')
        candidate_id = decision.get('candidate_id')
        value = decision.get('decision')
        reason = decision.get('reason')
        if not isinstance(candidate_id, str) or not candidate_id:
            raise DependencySelectionError('依赖选择决定缺少候选编号')
        if value not in {'follow', 'exclude'}:
            raise DependencySelectionError(f'依赖选择值无效：{candidate_id}')
        if not isinstance(reason, str) or not reason.strip():
            raise DependencySelectionError(f'依赖选择缺少理由：{candidate_id}')
        selected_ids.append(candidate_id)
    if len(selected_ids) != len(set(selected_ids)):
        raise DependencySelectionError('依赖选择包含重复候选')
    if set(_read_candidates(dependency_bundle)) != set(selected_ids):
        raise DependencySelectionError('依赖选择与当前候选不一致')
    counts = {
        'decision_count': len(decisions),
        'follow_count': sum(
            item.get('decision') == 'follow' for item in decisions
        ),
        'exclude_count': sum(
            item.get('decision') == 'exclude' for item in decisions
        ),
    }
    for field, value in counts.items():
        if summary.get(field) != value:
            raise DependencySelectionError(
                f'selection manifest 的 {field} 不一致'
            )
    return DependencySelectionBundle(
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        selection_sha256=selection_sha256,
        dependency_manifest_sha256=dependency_bundle.manifest_sha256,
        dependency_evidence_id=dependency_evidence_id,
        request_sha256=request_sha256,
        **counts,
    )
