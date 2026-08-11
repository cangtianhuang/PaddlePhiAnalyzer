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

from .model_call_bundle import ModelCallBundle, model_call_candidate_ids
from .workspace import AnalysisTarget

MODEL_CALL_SELECTION_SCHEMA_VERSION = 1
_SELECTION = Path('model-call-selection.json')
_MANIFEST = Path('model-call-selection-manifest.json')
_REQUEST_FIELDS = {
    'schema_version',
    'run_id',
    'target_id',
    'paddle_commit',
    'model_call_evidence_id',
    'model_call_manifest_sha256',
    'decisions',
}
_DECISION_FIELDS = {'candidate_id', 'decision', 'reason'}
_MANIFEST_FIELDS = {
    'schema_version',
    'run_id',
    'target_id',
    'paddle_commit',
    'model_call_evidence_id',
    'model_call_manifest_sha256',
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
_SHA256 = re.compile(r'^[0-9a-f]{64}$')


class ModelCallSelectionError(ValueError):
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


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload: Any = json.loads(path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        json.JSONDecodeError,
        OSError,
        UnicodeError,
    ) as error:
        raise ModelCallSelectionError(f'无法读取{label}：{path}') from error
    if not isinstance(payload, dict):
        raise ModelCallSelectionError(f'{label}根节点必须是对象')
    return payload


def _load_request(
    path: Path,
    *,
    run_id: str,
    target: AnalysisTarget,
    paddle_commit: str,
    model_call_bundle: ModelCallBundle,
    model_call_evidence_id: str,
) -> tuple[dict[str, object], str]:
    payload = _read_json(path, '模型调用选择请求')
    if set(payload) != _REQUEST_FIELDS:
        raise ModelCallSelectionError('模型调用选择请求字段集合无效')
    expected = (
        ('schema_version', MODEL_CALL_SELECTION_SCHEMA_VERSION),
        ('run_id', run_id),
        ('target_id', target.target_id),
        ('paddle_commit', paddle_commit),
        ('model_call_evidence_id', model_call_evidence_id),
        ('model_call_manifest_sha256', model_call_bundle.manifest_sha256),
    )
    for field, value in expected:
        if payload.get(field) != value:
            raise ModelCallSelectionError(f'模型调用选择请求的 {field} 不一致')
    decisions = payload.get('decisions')
    if not isinstance(decisions, list):
        raise ModelCallSelectionError('模型调用选择请求 decisions 必须是数组')
    normalized = []
    seen = set()
    for item in decisions:
        if not isinstance(item, dict) or set(item) != _DECISION_FIELDS:
            raise ModelCallSelectionError('模型调用选择决定字段集合无效')
        candidate_id = item.get('candidate_id')
        decision = item.get('decision')
        reason = item.get('reason')
        if not isinstance(candidate_id, str) or not candidate_id:
            raise ModelCallSelectionError('模型调用选择缺少候选编号')
        if candidate_id in seen:
            raise ModelCallSelectionError(
                f'模型调用候选被重复选择：{candidate_id}'
            )
        if decision not in {'follow', 'exclude'}:
            raise ModelCallSelectionError(f'模型调用选择值无效：{candidate_id}')
        if not isinstance(reason, str) or not reason.strip():
            raise ModelCallSelectionError(
                f'模型调用选择缺少理由：{candidate_id}'
            )
        seen.add(candidate_id)
        normalized.append(
            {
                'candidate_id': candidate_id,
                'decision': decision,
                'reason': reason.strip(),
            }
        )
    candidates = set(model_call_candidate_ids(model_call_bundle))
    if seen != candidates:
        missing = ', '.join(sorted(candidates - seen)) or '无'
        unknown = ', '.join(sorted(seen - candidates)) or '无'
        raise ModelCallSelectionError(
            f'模型调用选择必须覆盖全部候选；缺少：{missing}；未知：{unknown}'
        )
    normalized.sort(key=lambda item: str(item['candidate_id']))
    selection = {
        'schema_version': MODEL_CALL_SELECTION_SCHEMA_VERSION,
        'run_id': run_id,
        'target_id': target.target_id,
        'paddle_commit': paddle_commit,
        'model_call_evidence_id': model_call_evidence_id,
        'model_call_manifest_sha256': model_call_bundle.manifest_sha256,
        'decisions': normalized,
    }
    return selection, hashlib.sha256(_canonical_json(payload)).hexdigest()


@dataclass(frozen=True)
class ModelCallSelectionBundle:
    directory: Path
    manifest: Path
    manifest_sha256: str
    selection_sha256: str
    model_call_manifest_sha256: str
    model_call_evidence_id: str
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
            'model_call_manifest_sha256': self.model_call_manifest_sha256,
            'model_call_evidence_id': self.model_call_evidence_id,
            'request_sha256': self.request_sha256,
            'decision_count': self.decision_count,
            'follow_count': self.follow_count,
            'exclude_count': self.exclude_count,
        }


def prepare_model_call_selection(
    *,
    project_root: Path,
    run_directory: Path,
    request_path: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    model_call_bundle: ModelCallBundle,
    model_call_evidence_id: str,
) -> ModelCallSelectionBundle:
    directory = run_directory / 'model-call-selection'
    selection, request_sha256 = _load_request(
        request_path,
        run_id=run_directory.name,
        target=target,
        paddle_commit=paddle_commit,
        model_call_bundle=model_call_bundle,
        model_call_evidence_id=model_call_evidence_id,
    )
    if directory.exists():
        return load_model_call_selection(
            project_root=project_root,
            directory=directory,
            target=target,
            paddle_commit=paddle_commit,
            model_call_bundle=model_call_bundle,
            model_call_evidence_id=model_call_evidence_id,
            expected_selection=selection,
            expected_request_sha256=request_sha256,
        )
    decisions = selection['decisions']
    assert isinstance(decisions, list)
    temporary = Path(
        tempfile.mkdtemp(prefix='.model-call-selection.', dir=run_directory)
    )
    try:
        selection_path = temporary / _SELECTION
        _write_json(selection_path, selection)
        follow_count = sum(item['decision'] == 'follow' for item in decisions)
        manifest = {
            'schema_version': MODEL_CALL_SELECTION_SCHEMA_VERSION,
            'run_id': run_directory.name,
            'target_id': target.target_id,
            'paddle_commit': paddle_commit,
            'model_call_evidence_id': model_call_evidence_id,
            'model_call_manifest_sha256': model_call_bundle.manifest_sha256,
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
    return load_model_call_selection(
        project_root=project_root,
        directory=directory,
        target=target,
        paddle_commit=paddle_commit,
        model_call_bundle=model_call_bundle,
        model_call_evidence_id=model_call_evidence_id,
        expected_selection=selection,
        expected_request_sha256=request_sha256,
    )


def load_model_call_selection(
    *,
    project_root: Path,
    directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    model_call_bundle: ModelCallBundle,
    model_call_evidence_id: str,
    expected_selection: dict[str, object] | None = None,
    expected_request_sha256: str | None = None,
) -> ModelCallSelectionBundle:
    manifest_path = directory / _MANIFEST
    selection_path = directory / _SELECTION
    manifest = _read_json(manifest_path, '模型调用选择 manifest')
    selection = _read_json(selection_path, '模型调用选择')
    if set(manifest) != _MANIFEST_FIELDS:
        raise ModelCallSelectionError('模型调用选择 manifest 字段集合无效')
    expected = (
        ('schema_version', MODEL_CALL_SELECTION_SCHEMA_VERSION),
        ('run_id', directory.parent.name),
        ('target_id', target.target_id),
        ('paddle_commit', paddle_commit),
        ('model_call_evidence_id', model_call_evidence_id),
        ('model_call_manifest_sha256', model_call_bundle.manifest_sha256),
    )
    for field, value in expected:
        if manifest.get(field) != value:
            raise ModelCallSelectionError(
                f'模型调用选择 manifest 的 {field} 不一致'
            )
    summary = manifest.get('selection')
    if (
        not isinstance(summary, dict)
        or set(summary) != _SELECTION_SUMMARY_FIELDS
    ):
        raise ModelCallSelectionError('模型调用选择摘要无效')
    if summary.get('path') != _SELECTION.as_posix():
        raise ModelCallSelectionError('模型调用选择路径无效')
    selection_sha256 = summary.get('sha256')
    if (
        not isinstance(selection_sha256, str)
        or _SHA256.fullmatch(selection_sha256) is None
    ):
        raise ModelCallSelectionError('模型调用选择哈希无效')
    if _sha256(selection_path) != selection_sha256:
        raise ModelCallSelectionError('模型调用选择文件缺失或发生变化')
    if set(selection) != _REQUEST_FIELDS:
        raise ModelCallSelectionError('模型调用选择内容字段集合无效')
    for field, value in expected:
        if selection.get(field) != value:
            raise ModelCallSelectionError(f'模型调用选择内容的 {field} 不一致')
    if expected_selection is not None and selection != expected_selection:
        raise ModelCallSelectionError('已有模型调用选择与本次请求不一致')
    request_sha256 = manifest.get('request_sha256')
    if (
        not isinstance(request_sha256, str)
        or _SHA256.fullmatch(request_sha256) is None
    ):
        raise ModelCallSelectionError('模型调用选择请求哈希无效')
    if (
        expected_request_sha256 is not None
        and request_sha256 != expected_request_sha256
    ):
        raise ModelCallSelectionError('已有模型调用选择与本次请求哈希不一致')
    decisions = selection.get('decisions')
    if not isinstance(decisions, list):
        raise ModelCallSelectionError('模型调用选择内容无效')
    ids = []
    for item in decisions:
        if not isinstance(item, dict) or set(item) != _DECISION_FIELDS:
            raise ModelCallSelectionError('模型调用选择决定字段集合无效')
        candidate_id = item.get('candidate_id')
        if not isinstance(candidate_id, str):
            raise ModelCallSelectionError('模型调用选择决定缺少候选编号')
        if item.get('decision') not in {'follow', 'exclude'}:
            raise ModelCallSelectionError(f'模型调用选择值无效：{candidate_id}')
        reason = item.get('reason')
        if not isinstance(reason, str) or not reason.strip():
            raise ModelCallSelectionError(
                f'模型调用选择缺少理由：{candidate_id}'
            )
        ids.append(candidate_id)
    if len(ids) != len(set(ids)):
        raise ModelCallSelectionError('模型调用选择包含重复候选')
    if set(ids) != set(model_call_candidate_ids(model_call_bundle)):
        raise ModelCallSelectionError('模型调用选择与当前候选不一致')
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
            raise ModelCallSelectionError(
                f'模型调用选择 manifest 的 {field} 不一致'
            )
    return ModelCallSelectionBundle(
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        selection_sha256=selection_sha256,
        model_call_manifest_sha256=model_call_bundle.manifest_sha256,
        model_call_evidence_id=model_call_evidence_id,
        request_sha256=request_sha256,
        **counts,
    )


def followed_model_call_ids(
    bundle: ModelCallSelectionBundle,
) -> tuple[str, ...]:
    payload = _read_json(
        bundle.directory / _SELECTION,
        '模型调用选择',
    )
    decisions = payload.get('decisions')
    if not isinstance(decisions, list):
        raise ModelCallSelectionError('模型调用选择结构无效')
    result = []
    for item in decisions:
        if not isinstance(item, dict):
            raise ModelCallSelectionError('模型调用选择内容无效')
        if item.get('decision') != 'follow':
            continue
        candidate_id = item.get('candidate_id')
        if not isinstance(candidate_id, str):
            raise ModelCallSelectionError('模型调用选择缺少候选编号')
        result.append(candidate_id)
    return tuple(sorted(result))


def model_call_follow_reason(
    bundle: ModelCallSelectionBundle,
    candidate_id: str,
) -> str:
    payload = _read_json(
        bundle.directory / _SELECTION,
        '模型调用选择',
    )
    decisions = payload.get('decisions')
    if not isinstance(decisions, list):
        raise ModelCallSelectionError('模型调用选择结构无效')
    matches = [
        item
        for item in decisions
        if isinstance(item, dict) and item.get('candidate_id') == candidate_id
    ]
    if len(matches) != 1:
        raise ModelCallSelectionError(f'模型调用选择不存在：{candidate_id}')
    decision = matches[0]
    if decision.get('decision') != 'follow':
        raise ModelCallSelectionError(
            f'只能读取选择为 follow 的模型调用：{candidate_id}'
        )
    reason = decision.get('reason')
    if not isinstance(reason, str) or not reason:
        raise ModelCallSelectionError('模型调用选择缺少理由')
    return reason
