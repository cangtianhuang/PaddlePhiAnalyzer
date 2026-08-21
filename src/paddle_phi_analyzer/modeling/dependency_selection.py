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

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..frontend.workspace import AnalysisTarget
from .dependency_bundle import DependencyBundle
from .selection import (
    SelectionArtifact,
    SelectionContext,
    SelectionError,
    SelectionFormat,
    follow_reason,
    followed_ids,
    load_selection,
    prepare_selection,
)

DEPENDENCY_SELECTION_SCHEMA_VERSION = 1
_SELECTION = Path('dependency-selection.json')
_MANIFEST = Path('selection-manifest.json')
_FORMAT = SelectionFormat(
    schema_version=DEPENDENCY_SELECTION_SCHEMA_VERSION,
    selection_filename=_SELECTION.as_posix(),
    manifest_filename=_MANIFEST.as_posix(),
    evidence_field='dependency_evidence_id',
    source_manifest_field='dependency_manifest_sha256',
    label='依赖',
)


class DependencySelectionError(ValueError):
    pass


def _read_candidates(bundle: DependencyBundle) -> tuple[str, ...]:
    path = bundle.directory / 'dependency-candidates.json'
    try:
        payload: Any = json.loads(path.read_text(encoding='utf-8'))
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


def _context(
    *,
    run_id: str,
    target: AnalysisTarget,
    paddle_commit: str,
    dependency_bundle: DependencyBundle,
    dependency_evidence_id: str,
) -> SelectionContext:
    return SelectionContext(
        run_id=run_id,
        target_id=target.target_id,
        paddle_commit=paddle_commit,
        evidence_id=dependency_evidence_id,
        source_manifest_sha256=dependency_bundle.manifest_sha256,
        candidate_ids=_read_candidates(dependency_bundle),
    )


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


def _bundle(artifact: SelectionArtifact) -> DependencySelectionBundle:
    return DependencySelectionBundle(
        directory=artifact.directory,
        manifest=artifact.manifest,
        manifest_sha256=artifact.manifest_sha256,
        selection_sha256=artifact.selection_sha256,
        dependency_manifest_sha256=artifact.source_manifest_sha256,
        dependency_evidence_id=artifact.evidence_id,
        request_sha256=artifact.request_sha256,
        decision_count=artifact.decision_count,
        follow_count=artifact.follow_count,
        exclude_count=artifact.exclude_count,
    )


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
    del project_root
    context = _context(
        run_id=run_directory.name,
        target=target,
        paddle_commit=paddle_commit,
        dependency_bundle=dependency_bundle,
        dependency_evidence_id=dependency_evidence_id,
    )
    try:
        artifact = prepare_selection(
            run_directory=run_directory,
            request_path=request_path,
            directory=run_directory / 'dependency-selection',
            temporary_prefix='.dependency-selection.',
            format=_FORMAT,
            context=context,
        )
    except SelectionError as error:
        raise DependencySelectionError(str(error)) from error
    return _bundle(artifact)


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
    del project_root
    context = _context(
        run_id=directory.parent.name,
        target=target,
        paddle_commit=paddle_commit,
        dependency_bundle=dependency_bundle,
        dependency_evidence_id=dependency_evidence_id,
    )
    try:
        artifact = load_selection(
            directory=directory,
            format=_FORMAT,
            context=context,
            expected_selection=expected_selection,
            expected_request_sha256=expected_request_sha256,
        )
    except SelectionError as error:
        raise DependencySelectionError(str(error)) from error
    return _bundle(artifact)


def followed_dependency_ids(
    bundle: DependencySelectionBundle,
) -> tuple[str, ...]:
    try:
        return followed_ids(bundle.directory, format=_FORMAT)
    except SelectionError as error:
        raise DependencySelectionError(str(error)) from error


def dependency_follow_reason(
    bundle: DependencySelectionBundle,
    candidate_id: str,
) -> str:
    try:
        return follow_reason(bundle.directory, candidate_id, format=_FORMAT)
    except SelectionError as error:
        raise DependencySelectionError(str(error)) from error
