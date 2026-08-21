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

from dataclasses import dataclass
from pathlib import Path

from ..frontend.workspace import AnalysisTarget
from .model_call_bundle import ModelCallBundle, model_call_candidate_ids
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

MODEL_CALL_SELECTION_SCHEMA_VERSION = 1
_SELECTION = Path('model-call-selection.json')
_MANIFEST = Path('model-call-selection-manifest.json')
_FORMAT = SelectionFormat(
    schema_version=MODEL_CALL_SELECTION_SCHEMA_VERSION,
    selection_filename=_SELECTION.as_posix(),
    manifest_filename=_MANIFEST.as_posix(),
    evidence_field='model_call_evidence_id',
    source_manifest_field='model_call_manifest_sha256',
    label='模型调用',
)


class ModelCallSelectionError(ValueError):
    pass


def _context(
    *,
    run_id: str,
    target: AnalysisTarget,
    paddle_commit: str,
    model_call_bundle: ModelCallBundle,
    model_call_evidence_id: str,
) -> SelectionContext:
    return SelectionContext(
        run_id=run_id,
        target_id=target.target_id,
        paddle_commit=paddle_commit,
        evidence_id=model_call_evidence_id,
        source_manifest_sha256=model_call_bundle.manifest_sha256,
        candidate_ids=model_call_candidate_ids(model_call_bundle),
    )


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


def _bundle(artifact: SelectionArtifact) -> ModelCallSelectionBundle:
    return ModelCallSelectionBundle(
        directory=artifact.directory,
        manifest=artifact.manifest,
        manifest_sha256=artifact.manifest_sha256,
        selection_sha256=artifact.selection_sha256,
        model_call_manifest_sha256=artifact.source_manifest_sha256,
        model_call_evidence_id=artifact.evidence_id,
        request_sha256=artifact.request_sha256,
        decision_count=artifact.decision_count,
        follow_count=artifact.follow_count,
        exclude_count=artifact.exclude_count,
    )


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
    del project_root
    context = _context(
        run_id=run_directory.name,
        target=target,
        paddle_commit=paddle_commit,
        model_call_bundle=model_call_bundle,
        model_call_evidence_id=model_call_evidence_id,
    )
    try:
        artifact = prepare_selection(
            run_directory=run_directory,
            request_path=request_path,
            directory=run_directory / 'model-call-selection',
            temporary_prefix='.model-call-selection.',
            format=_FORMAT,
            context=context,
        )
    except SelectionError as error:
        raise ModelCallSelectionError(str(error)) from error
    return _bundle(artifact)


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
    del project_root
    context = _context(
        run_id=directory.parent.name,
        target=target,
        paddle_commit=paddle_commit,
        model_call_bundle=model_call_bundle,
        model_call_evidence_id=model_call_evidence_id,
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
        raise ModelCallSelectionError(str(error)) from error
    return _bundle(artifact)


def followed_model_call_ids(
    bundle: ModelCallSelectionBundle,
) -> tuple[str, ...]:
    try:
        return followed_ids(bundle.directory, format=_FORMAT)
    except SelectionError as error:
        raise ModelCallSelectionError(str(error)) from error


def model_call_follow_reason(
    bundle: ModelCallSelectionBundle,
    candidate_id: str,
) -> str:
    try:
        return follow_reason(bundle.directory, candidate_id, format=_FORMAT)
    except SelectionError as error:
        raise ModelCallSelectionError(str(error)) from error
