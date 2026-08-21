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

"""Shared decision validation and artifact persistence for selections.

The dependency and model-call selection modules provide domain metadata and
candidate extraction.  This module owns the invariant that every candidate
has exactly one reasoned decision and that the persisted request/manifest pair
can be reloaded without ambiguity.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class SelectionError(ValueError):
    """A request or persisted selection violates a shared invariant."""


@dataclass(frozen=True)
class SelectionFormat:
    """Stable on-disk names and domain fields for one selection artifact."""

    schema_version: int
    selection_filename: str
    manifest_filename: str
    evidence_field: str
    source_manifest_field: str
    label: str

    @property
    def request_fields(self) -> frozenset[str]:
        return frozenset(
            {
                'schema_version',
                'run_id',
                'target_id',
                'paddle_commit',
                self.evidence_field,
                self.source_manifest_field,
                'decisions',
            }
        )

    @property
    def manifest_fields(self) -> frozenset[str]:
        return frozenset(
            {
                'schema_version',
                'run_id',
                'target_id',
                'paddle_commit',
                self.evidence_field,
                self.source_manifest_field,
                'request_sha256',
                'selection',
            }
        )


@dataclass(frozen=True)
class SelectionContext:
    """Identity and candidate universe shared by request and artifact checks."""

    run_id: str
    target_id: str
    paddle_commit: str
    evidence_id: str
    source_manifest_sha256: str
    candidate_ids: tuple[str, ...]


@dataclass(frozen=True)
class SelectionArtifact:
    """Persisted selection metadata independent of either selection domain."""

    directory: Path
    manifest: Path
    manifest_sha256: str
    selection_sha256: str
    source_manifest_sha256: str
    evidence_id: str
    request_sha256: str
    decision_count: int
    follow_count: int
    exclude_count: int


_DECISION_FIELDS = frozenset({'candidate_id', 'decision', 'reason'})
_SUMMARY_FIELDS = frozenset(
    {'path', 'sha256', 'decision_count', 'follow_count', 'exclude_count'}
)
_SHA256 = re.compile(r'^[0-9a-f]{64}$')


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
        raise SelectionError(f'无法读取{label}：{path}') from error
    if not isinstance(payload, dict):
        raise SelectionError(f'{label}根节点必须是对象')
    return payload


def _header(
    format: SelectionFormat,
    context: SelectionContext,
    *,
    run_id: str | None = None,
) -> dict[str, object]:
    return {
        'schema_version': format.schema_version,
        'run_id': context.run_id if run_id is None else run_id,
        'target_id': context.target_id,
        'paddle_commit': context.paddle_commit,
        format.evidence_field: context.evidence_id,
        format.source_manifest_field: context.source_manifest_sha256,
    }


def _validate_candidates(
    format: SelectionFormat, context: SelectionContext
) -> set[str]:
    candidates = context.candidate_ids
    if any(
        not isinstance(candidate_id, str) or not candidate_id
        for candidate_id in candidates
    ):
        raise SelectionError(f'{format.label}候选缺少编号')
    if len(candidates) != len(set(candidates)):
        raise SelectionError(f'{format.label}候选编号重复')
    return set(candidates)


def _validate_decisions(
    format: SelectionFormat,
    decisions: object,
    candidates: set[str],
    *,
    normalize_reasons: bool,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    if not isinstance(decisions, list):
        raise SelectionError(f'{format.label}选择请求的 decisions 必须是数组')
    normalized: list[dict[str, object]] = []
    seen: set[str] = set()
    for item in decisions:
        if not isinstance(item, dict) or set(item) != _DECISION_FIELDS:
            raise SelectionError(f'{format.label}选择决定字段集合无效')
        candidate_id = item.get('candidate_id')
        decision = item.get('decision')
        reason = item.get('reason')
        if not isinstance(candidate_id, str) or not candidate_id:
            raise SelectionError(f'{format.label}选择决定缺少候选编号')
        if candidate_id in seen:
            raise SelectionError(
                f'{format.label}候选被重复选择：{candidate_id}'
            )
        if decision not in {'follow', 'exclude'}:
            raise SelectionError(f'{format.label}选择值无效：{candidate_id}')
        if not isinstance(reason, str) or not reason.strip():
            raise SelectionError(f'{format.label}选择缺少理由：{candidate_id}')
        seen.add(candidate_id)
        normalized.append(
            {
                'candidate_id': candidate_id,
                'decision': decision,
                'reason': reason.strip() if normalize_reasons else reason,
            }
        )
    if seen != candidates:
        missing = ', '.join(sorted(candidates - seen)) or '无'
        unknown = ', '.join(sorted(seen - candidates)) or '无'
        raise SelectionError(
            f'{format.label}选择必须覆盖全部候选；缺少：{missing}；未知：{unknown}'
        )
    counts = {
        'decision_count': len(normalized),
        'follow_count': sum(
            item['decision'] == 'follow' for item in normalized
        ),
        'exclude_count': sum(
            item['decision'] == 'exclude' for item in normalized
        ),
    }
    return normalized, counts


def _validate_header(
    payload: dict[str, Any],
    format: SelectionFormat,
    context: SelectionContext,
    *,
    run_id: str,
    kind: str,
) -> None:
    expected = _header(format, context, run_id=run_id)
    for field, value in expected.items():
        if payload.get(field) != value:
            raise SelectionError(f'{format.label}{kind}的 {field} 不一致')


def normalize_selection_request(
    path: Path,
    *,
    format: SelectionFormat,
    context: SelectionContext,
) -> tuple[dict[str, object], str]:
    """Validate and normalize a submitted request, retaining its raw hash."""

    payload = _read_json(path, f'{format.label}选择请求')
    if set(payload) != format.request_fields:
        raise SelectionError(f'{format.label}选择请求字段集合无效')
    _validate_header(
        payload,
        format,
        context,
        run_id=context.run_id,
        kind='选择请求',
    )
    candidates = _validate_candidates(format, context)
    decisions, _ = _validate_decisions(
        format,
        payload.get('decisions'),
        candidates,
        normalize_reasons=True,
    )
    decisions.sort(key=lambda item: str(item['candidate_id']))
    selection = {
        **_header(format, context),
        'decisions': decisions,
    }
    return selection, hashlib.sha256(_canonical_json(payload)).hexdigest()


def prepare_selection(
    *,
    run_directory: Path,
    request_path: Path,
    directory: Path,
    temporary_prefix: str,
    format: SelectionFormat,
    context: SelectionContext,
) -> SelectionArtifact:
    """Normalize, atomically persist, and reload one selection artifact."""

    selection, request_sha256 = normalize_selection_request(
        request_path,
        format=format,
        context=context,
    )
    if directory.exists():
        return load_selection(
            directory=directory,
            format=format,
            context=context,
            expected_selection=selection,
            expected_request_sha256=request_sha256,
        )
    decisions = selection['decisions']
    assert isinstance(decisions, list)
    temporary = Path(
        tempfile.mkdtemp(prefix=temporary_prefix, dir=run_directory)
    )
    try:
        selection_path = temporary / format.selection_filename
        _write_json(selection_path, selection)
        follow_count = sum(item['decision'] == 'follow' for item in decisions)
        manifest = {
            **_header(format, context),
            'request_sha256': request_sha256,
            'selection': {
                'path': format.selection_filename,
                'sha256': _sha256(selection_path),
                'decision_count': len(decisions),
                'follow_count': follow_count,
                'exclude_count': len(decisions) - follow_count,
            },
        }
        _write_json(temporary / format.manifest_filename, manifest)
        temporary.rename(directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return load_selection(
        directory=directory,
        format=format,
        context=context,
        expected_selection=selection,
        expected_request_sha256=request_sha256,
    )


def load_selection(
    *,
    directory: Path,
    format: SelectionFormat,
    context: SelectionContext,
    expected_selection: dict[str, object] | None = None,
    expected_request_sha256: str | None = None,
) -> SelectionArtifact:
    """Reload and verify both selection files and all recorded counts."""

    manifest_path = directory / format.manifest_filename
    selection_path = directory / format.selection_filename
    manifest = _read_json(manifest_path, f'{format.label}选择 manifest')
    selection = _read_json(selection_path, format.label + '选择')
    if set(manifest) != format.manifest_fields:
        raise SelectionError(f'{format.label}选择 manifest 字段集合无效')
    _validate_header(
        manifest,
        format,
        context,
        run_id=directory.parent.name,
        kind='选择 manifest',
    )
    summary = manifest.get('selection')
    if not isinstance(summary, dict) or set(summary) != _SUMMARY_FIELDS:
        raise SelectionError(f'{format.label}选择摘要无效')
    if summary.get('path') != format.selection_filename:
        raise SelectionError(f'{format.label}选择路径无效')
    selection_sha256 = summary.get('sha256')
    if (
        not isinstance(selection_sha256, str)
        or _SHA256.fullmatch(selection_sha256) is None
    ):
        raise SelectionError(f'{format.label}选择哈希无效')
    if _sha256(selection_path) != selection_sha256:
        raise SelectionError(f'{format.label}选择文件缺失或发生变化')
    if set(selection) != format.request_fields:
        raise SelectionError(f'{format.label}选择内容字段集合无效')
    _validate_header(
        selection,
        format,
        context,
        run_id=directory.parent.name,
        kind='选择内容',
    )
    if expected_selection is not None and selection != expected_selection:
        raise SelectionError(f'已有{format.label}选择与本次请求不一致')
    request_sha256 = manifest.get('request_sha256')
    if (
        not isinstance(request_sha256, str)
        or _SHA256.fullmatch(request_sha256) is None
    ):
        raise SelectionError(f'{format.label}选择请求哈希无效')
    if (
        expected_request_sha256 is not None
        and request_sha256 != expected_request_sha256
    ):
        raise SelectionError(f'已有{format.label}选择与本次请求哈希不一致')
    candidates = _validate_candidates(format, context)
    _, counts = _validate_decisions(
        format,
        selection.get('decisions'),
        candidates,
        normalize_reasons=False,
    )
    for field, value in counts.items():
        if summary.get(field) != value:
            raise SelectionError(
                f'{format.label}选择 manifest 的 {field} 不一致'
            )
    return SelectionArtifact(
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        selection_sha256=selection_sha256,
        source_manifest_sha256=context.source_manifest_sha256,
        evidence_id=context.evidence_id,
        request_sha256=request_sha256,
        **counts,
    )


def followed_ids(
    directory: Path,
    *,
    format: SelectionFormat,
) -> tuple[str, ...]:
    """Return sorted follow IDs from a verified selection's decision file."""

    payload = _read_json(
        directory / format.selection_filename, format.label + '选择'
    )
    decisions = payload.get('decisions')
    if not isinstance(decisions, list):
        raise SelectionError(f'{format.label}选择结构无效')
    result = []
    for item in decisions:
        if not isinstance(item, dict):
            raise SelectionError(f'{format.label}选择内容无效')
        if item.get('decision') != 'follow':
            continue
        candidate_id = item.get('candidate_id')
        if not isinstance(candidate_id, str) or not candidate_id:
            raise SelectionError(f'{format.label}选择缺少候选编号')
        result.append(candidate_id)
    return tuple(sorted(result))


def follow_reason(
    directory: Path,
    candidate_id: str,
    *,
    format: SelectionFormat,
) -> str:
    """Return the non-empty reason for one follow decision."""

    payload = _read_json(
        directory / format.selection_filename, format.label + '选择'
    )
    decisions = payload.get('decisions')
    if not isinstance(decisions, list):
        raise SelectionError(f'{format.label}选择结构无效')
    matches = [
        item
        for item in decisions
        if isinstance(item, dict) and item.get('candidate_id') == candidate_id
    ]
    if len(matches) != 1:
        raise SelectionError(f'{format.label}选择不存在：{candidate_id}')
    decision = matches[0]
    if decision.get('decision') != 'follow':
        raise SelectionError(
            f'只能读取选择为 follow 的{format.label}：{candidate_id}'
        )
    reason = decision.get('reason')
    if not isinstance(reason, str) or not reason:
        raise SelectionError(f'{format.label}选择缺少理由')
    return reason
