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

import fcntl
import hashlib
import json
import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .. import __version__
from ..analysis.boundary_bundle import (
    BoundaryModelInput,
    load_boundary_bundle,
)
from ..analysis.boundary_condition_bundle import (
    load_boundary_condition_bundle,
)
from ..analysis.classification_bundle import (
    load_classification_bundle,
)
from ..analysis.path_bundle import load_path_bundle
from ..frontend.build_bundle import load_build_bundle
from ..frontend.profile import load_locked_header_profile
from ..frontend.source_bundle import load_source_bundle
from ..frontend.workspace import (
    AnalysisTarget,
    PaddleSourceLock,
    load_analysis_target,
    load_source_lock,
)
from ..modeling.dependency_bundle import (
    load_dependency_bundle,
)
from ..modeling.dependency_model_bundle import (
    completed_candidate_ids as completed_model_candidate_ids,
)
from ..modeling.dependency_model_bundle import (
    load_dependency_model_bundle,
)
from ..modeling.dependency_selection import (
    load_dependency_selection,
)
from ..modeling.dependency_source_bundle import (
    completed_candidate_ids,
    followed_candidate_ids,
    load_dependency_source_bundle,
)
from ..modeling.input_bundle import load_input_bundle
from ..modeling.model_call_bundle import (
    DependencyModelInput,
    load_model_call_bundle,
)
from ..modeling.model_call_model_bundle import (
    completed_model_call_model_ids,
    load_model_call_model_bundle,
)
from ..modeling.model_call_selection import (
    followed_model_call_ids,
    load_model_call_selection,
)
from ..modeling.model_call_source_bundle import (
    completed_model_call_source_ids,
    load_model_call_source_bundle,
)
from ..modeling.semantic_artifact import prepare_semantic_artifact
from ..reporting.report_bundle import load_report_bundle
from .artifacts import canonical_json, sha256_file, write_json
from .contracts import (
    EVENT_KEYS as _EVENT_KEYS,
)
from .contracts import (
    EVIDENCE_KEYS as _EVIDENCE_KEYS,
)
from .contracts import (
    TOOL_SCHEMA_VERSION,
    RunRecord,
    RunStateError,
    ToolResult,
)
from .contracts import (
    project_relative as _project_relative,
)
from .contracts import (
    read_json_object as _read_json_object,
)
from .contracts import (
    require_exact_keys as _require_exact_keys,
)
from .contracts import (
    required_string as _required_string,
)
from .contracts import (
    validate_id as _validate_id,
)
from .contracts import (
    validate_sha256 as _validate_sha256,
)
from .contracts import (
    validate_target_id as _validate_target_id,
)
from .generic_artifacts import (
    contract_records_for_source,
    prepare_generic_paths,
    prepare_generic_proof_artifacts,
    prepare_generic_report_artifacts,
)
from .ledger import EvidenceLedger, LedgerError
from .stages import StageOperations
from .state import RunState, next_allowed_tools
from .transitions import TransitionError, validate_event_transition


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


class RunStore(StageOperations):
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.runs_root = self.project_root / '.workspace' / 'runs'

    def _run_directory(self, run_id: str) -> Path:
        return self.runs_root / _validate_id(run_id, 'run_id')

    def _record_path(self, run_id: str) -> Path:
        return self._run_directory(run_id) / 'run.json'

    @contextmanager
    def _runs_lock(self) -> Iterator[None]:
        self.runs_root.mkdir(parents=True, exist_ok=True)
        with (self.runs_root / '.lock').open('a+', encoding='utf-8') as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def _lock(self, run_id: str) -> Iterator[None]:
        run_directory = self._run_directory(run_id)
        if not run_directory.is_dir():
            raise RunStateError(f'运行不存在：{run_id}')
        lock_path = run_directory / '.lock'
        try:
            stream = lock_path.open('a+', encoding='utf-8')
        except FileNotFoundError as error:
            raise RunStateError(f'运行不存在：{run_id}') from error
        with stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _load_unlocked(self, run_id: str) -> RunRecord:
        path = self._record_path(run_id)
        try:
            payload = _read_json_object(path, '运行记录')
        except RunStateError as error:
            if not path.exists():
                raise RunStateError(f'运行不存在：{run_id}') from error
            raise
        record = RunRecord.from_dict(payload)
        if record.run_id != run_id:
            raise RunStateError('运行目录与运行记录的 run_id 不一致')
        return record

    def load(self, run_id: str) -> RunRecord:
        with self._lock(run_id):
            return self._load_unlocked(run_id)

    def _load_and_audit(
        self, run_id: str
    ) -> tuple[RunRecord, dict[str, object]]:
        with self._lock(run_id):
            record = self._load_unlocked(run_id)
            return record, self._audit_unlocked(record)

    def _audit_unlocked(self, record: RunRecord) -> dict[str, object]:
        lock_path, target_path = self._verified_config_paths(record)
        lock = load_source_lock(lock_path)
        target = load_analysis_target(target_path)
        if lock.commit != record.paddle_commit:
            raise RunStateError('运行记录与 Paddle 版本锁的 commit 不一致')
        if target.paddle_commit != record.paddle_commit:
            raise RunStateError('运行记录与目标配置的 commit 不一致')
        if target.target_id != record.target_id:
            raise RunStateError('运行记录与目标配置的 target_id 不一致')

        evidence_by_id = self._audit_evidence(record)
        event_count = self._audit_events(record, evidence_by_id)
        tool_versions = {
            str(item.get('tool_version')) for item in evidence_by_id.values()
        }
        if tool_versions != {__version__}:
            versions = ', '.join(sorted(tool_versions))
            raise RunStateError(
                f'运行证据使用不兼容的工具版本：{versions}；'
                '请清理旧运行后重新创建'
            )
        if record.state == RunState.BUILD_READY:
            self._audit_build_state(record, evidence_by_id)
        if record.state in {
            RunState.SOURCE_READY,
            RunState.INPUT_MODEL_READY,
            RunState.DEPENDENCIES_LISTED,
            RunState.DEPENDENCIES_SELECTED,
            RunState.DEPENDENCY_SOURCES_READY,
            RunState.DEPENDENCY_MODELS_READY,
            RunState.MODEL_CALLS_LISTED,
            RunState.MODEL_CALLS_SELECTED,
            RunState.MODEL_CALL_SOURCES_READY,
            RunState.MODEL_CALL_MODELS_READY,
            RunState.IR_READY,
            RunState.BOUNDARY_CONDITIONS_READY,
            RunState.PATHS_CHECKED,
            RunState.CLASSIFIED,
        }:
            self._audit_build_state(record, evidence_by_id)
            self._audit_source_state(record, evidence_by_id)
        if record.state in {
            RunState.INPUT_MODEL_READY,
            RunState.DEPENDENCIES_LISTED,
            RunState.DEPENDENCIES_SELECTED,
            RunState.DEPENDENCY_SOURCES_READY,
            RunState.DEPENDENCY_MODELS_READY,
            RunState.MODEL_CALLS_LISTED,
            RunState.MODEL_CALLS_SELECTED,
            RunState.MODEL_CALL_SOURCES_READY,
            RunState.MODEL_CALL_MODELS_READY,
            RunState.IR_READY,
            RunState.BOUNDARY_CONDITIONS_READY,
            RunState.PATHS_CHECKED,
            RunState.CLASSIFIED,
        }:
            self._audit_input_state(record, evidence_by_id)
            if record.state != RunState.INPUT_MODEL_READY or any(
                evidence_by_id[item].get('tool') == 'run-dependency-list'
                for item in record.evidence_ids
            ):
                self._audit_dependency_state(record, evidence_by_id)
        if record.state in {
            RunState.DEPENDENCIES_SELECTED,
            RunState.DEPENDENCY_SOURCES_READY,
            RunState.DEPENDENCY_MODELS_READY,
            RunState.MODEL_CALLS_LISTED,
            RunState.MODEL_CALLS_SELECTED,
            RunState.MODEL_CALL_SOURCES_READY,
            RunState.MODEL_CALL_MODELS_READY,
            RunState.IR_READY,
            RunState.BOUNDARY_CONDITIONS_READY,
            RunState.PATHS_CHECKED,
            RunState.CLASSIFIED,
        }:
            self._audit_selection_state(record, evidence_by_id)
            if record.state in {
                RunState.DEPENDENCY_SOURCES_READY,
                RunState.DEPENDENCY_MODELS_READY,
                RunState.MODEL_CALLS_LISTED,
                RunState.MODEL_CALLS_SELECTED,
                RunState.MODEL_CALL_SOURCES_READY,
                RunState.MODEL_CALL_MODELS_READY,
                RunState.IR_READY,
                RunState.BOUNDARY_CONDITIONS_READY,
                RunState.PATHS_CHECKED,
                RunState.CLASSIFIED,
            } or any(
                evidence_by_id[item].get('tool') == 'run-dependency-source-read'
                for item in record.evidence_ids
            ):
                self._audit_dependency_source_state(record, evidence_by_id)
        if record.state in {
            RunState.DEPENDENCY_MODELS_READY,
            RunState.MODEL_CALLS_LISTED,
            RunState.MODEL_CALLS_SELECTED,
            RunState.MODEL_CALL_SOURCES_READY,
            RunState.MODEL_CALL_MODELS_READY,
            RunState.IR_READY,
            RunState.BOUNDARY_CONDITIONS_READY,
            RunState.PATHS_CHECKED,
            RunState.CLASSIFIED,
        } or any(
            evidence_by_id[item].get('tool') == 'run-dependency-model'
            for item in record.evidence_ids
        ):
            self._audit_dependency_model_state(record, evidence_by_id)
        if record.state in {
            RunState.MODEL_CALLS_LISTED,
            RunState.MODEL_CALLS_SELECTED,
            RunState.MODEL_CALL_SOURCES_READY,
            RunState.MODEL_CALL_MODELS_READY,
            RunState.IR_READY,
            RunState.BOUNDARY_CONDITIONS_READY,
            RunState.PATHS_CHECKED,
            RunState.CLASSIFIED,
        } or any(
            evidence_by_id[item].get('tool') == 'run-model-call-list'
            for item in record.evidence_ids
        ):
            self._audit_model_call_state(record, evidence_by_id)
        if record.state in {
            RunState.MODEL_CALLS_SELECTED,
            RunState.MODEL_CALL_SOURCES_READY,
            RunState.MODEL_CALL_MODELS_READY,
            RunState.IR_READY,
            RunState.BOUNDARY_CONDITIONS_READY,
            RunState.PATHS_CHECKED,
            RunState.CLASSIFIED,
        } or any(
            evidence_by_id[item].get('tool') == 'run-model-call-select'
            for item in record.evidence_ids
        ):
            self._audit_model_call_selection_state(record, evidence_by_id)
        if record.state in {
            RunState.MODEL_CALLS_SELECTED,
            RunState.MODEL_CALL_SOURCES_READY,
            RunState.MODEL_CALL_MODELS_READY,
            RunState.IR_READY,
            RunState.BOUNDARY_CONDITIONS_READY,
            RunState.PATHS_CHECKED,
            RunState.CLASSIFIED,
        } or any(
            evidence_by_id[item].get('tool') == 'run-model-call-source-read'
            for item in record.evidence_ids
        ):
            self._audit_model_call_source_state(record, evidence_by_id)
        if record.state in {
            RunState.MODEL_CALL_MODELS_READY,
            RunState.IR_READY,
            RunState.BOUNDARY_CONDITIONS_READY,
            RunState.PATHS_CHECKED,
            RunState.CLASSIFIED,
        } or any(
            evidence_by_id[item].get('tool') == 'run-model-call-model'
            for item in record.evidence_ids
        ):
            self._audit_model_call_model_state(record, evidence_by_id)
        if record.state in {
            RunState.IR_READY,
            RunState.BOUNDARY_CONDITIONS_READY,
            RunState.PATHS_CHECKED,
            RunState.CLASSIFIED,
        } or any(
            evidence_by_id[item].get('tool') == 'run-boundary-compose'
            for item in record.evidence_ids
        ):
            self._audit_boundary_state(record, evidence_by_id)
        if record.state in {
            RunState.BOUNDARY_CONDITIONS_READY,
            RunState.PATHS_CHECKED,
            RunState.CLASSIFIED,
        } or any(
            evidence_by_id[item].get('tool') == 'run-boundary-condition-build'
            for item in record.evidence_ids
        ):
            self._audit_boundary_condition_state(record, evidence_by_id)
        if record.state in {
            RunState.PATHS_CHECKED,
            RunState.CLASSIFIED,
        } or any(
            evidence_by_id[item].get('tool') == 'run-path-check'
            for item in record.evidence_ids
        ):
            self._audit_path_state(record, evidence_by_id)
        if record.state == RunState.CLASSIFIED or any(
            evidence_by_id[item].get('tool') == 'run-classify'
            for item in record.evidence_ids
        ):
            self._audit_classification_state(record, evidence_by_id)
        if record.state == RunState.REPORTED or any(
            evidence_by_id[item].get('tool') == 'run-report-build'
            for item in record.evidence_ids
        ):
            self._audit_report_state(record, evidence_by_id)
        return {
            'integrity': 'verified',
            'evidence_count': len(evidence_by_id),
            'event_count': event_count,
        }

    def _audit_build_state(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]],
    ) -> None:
        evidence = next(
            (
                evidence_by_id[item]
                for item in reversed(record.evidence_ids)
                if evidence_by_id[item].get('tool') == 'run-build-prepare'
            ),
            None,
        )
        if evidence is None:
            raise RunStateError('BUILD_READY 缺少 build 证据')
        data = evidence.get('data')
        assert isinstance(data, dict)
        profile = load_locked_header_profile(
            self.project_root / 'configs/header-profile.lock.json'
        )
        lock_path, target_path = self._verified_config_paths(record)
        lock = load_source_lock(lock_path)
        target = load_analysis_target(target_path)
        bundle = load_build_bundle(
            directory=self._run_directory(record.run_id) / 'build',
            paddle_root=(self.project_root / lock.workspace).resolve(),
            run_id=record.run_id,
            target=target,
            paddle_commit=record.paddle_commit,
            profile=profile,
        )
        if data != bundle.to_dict(self.project_root):
            raise RunStateError('build 资料与状态证据不一致')

    def _audit_source_state(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]],
    ) -> None:
        evidence = next(
            (
                evidence_by_id[item]
                for item in reversed(record.evidence_ids)
                if evidence_by_id[item].get('tool') == 'run-source-read'
            ),
            None,
        )
        if evidence is None:
            raise RunStateError('SOURCE_READY 缺少 source 证据')
        data = evidence.get('data')
        assert isinstance(data, dict)
        profile = load_locked_header_profile(
            self.project_root / 'configs/header-profile.lock.json'
        )
        lock_path, target_path = self._verified_config_paths(record)
        lock = load_source_lock(lock_path)
        target = load_analysis_target(target_path)
        build_bundle = load_build_bundle(
            directory=self._run_directory(record.run_id) / 'build',
            paddle_root=(self.project_root / lock.workspace).resolve(),
            run_id=record.run_id,
            target=target,
            paddle_commit=record.paddle_commit,
            profile=profile,
        )
        source_bundle = load_source_bundle(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id) / 'source',
            paddle_root=(self.project_root / lock.workspace).resolve(),
            target=target,
            paddle_commit=record.paddle_commit,
            profile=profile,
            build_bundle=build_bundle,
        )
        if data != source_bundle.to_dict(self.project_root):
            raise RunStateError('source 资料与状态证据不一致')

    def _audit_input_state(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]],
    ) -> None:
        evidence = next(
            (
                evidence_by_id[item]
                for item in reversed(record.evidence_ids)
                if evidence_by_id[item].get('tool') == 'run-input-describe'
            ),
            None,
        )
        if evidence is None:
            raise RunStateError('INPUT_MODEL_READY 缺少 input 证据')
        data = evidence.get('data')
        assert isinstance(data, dict)
        _, _, target, paddle_root, source_bundle = self._source_context(record)
        input_bundle = load_input_bundle(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id) / 'input-model',
            paddle_root=paddle_root,
            target=target,
            paddle_commit=record.paddle_commit,
            source_bundle=source_bundle,
        )
        if data != input_bundle.to_dict(self.project_root):
            raise RunStateError('input 资料与状态证据不一致')

    def _audit_dependency_state(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]],
    ) -> None:
        evidence = next(
            (
                evidence_by_id[item]
                for item in reversed(record.evidence_ids)
                if evidence_by_id[item].get('tool') == 'run-dependency-list'
            ),
            None,
        )
        assert evidence is not None
        data = evidence.get('data')
        assert isinstance(data, dict)
        _, _, target, paddle_root, source_bundle = self._source_context(record)
        input_bundle = load_input_bundle(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id) / 'input-model',
            paddle_root=paddle_root,
            target=target,
            paddle_commit=record.paddle_commit,
            source_bundle=source_bundle,
        )
        dependency_bundle = load_dependency_bundle(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id) / 'dependencies',
            paddle_root=paddle_root,
            target=target,
            paddle_commit=record.paddle_commit,
            source_bundle=source_bundle,
            input_bundle=input_bundle,
        )
        if data != dependency_bundle.to_dict(self.project_root):
            raise RunStateError('dependency 资料与状态证据不一致')

    def _audit_selection_state(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]],
    ) -> None:
        evidence = next(
            (
                evidence_by_id[item]
                for item in reversed(record.evidence_ids)
                if evidence_by_id[item].get('tool') == 'run-dependency-select'
            ),
            None,
        )
        if evidence is None:
            raise RunStateError('DEPENDENCIES_SELECTED 缺少 selection 证据')
        dependency_evidence_id = self._selection_dependency_evidence_id(
            record, evidence_by_id
        )
        data = evidence.get('data')
        assert isinstance(data, dict)
        _, _, target, paddle_root, source_bundle = self._source_context(record)
        input_bundle = load_input_bundle(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id) / 'input-model',
            paddle_root=paddle_root,
            target=target,
            paddle_commit=record.paddle_commit,
            source_bundle=source_bundle,
        )
        dependency_bundle = load_dependency_bundle(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id) / 'dependencies',
            paddle_root=paddle_root,
            target=target,
            paddle_commit=record.paddle_commit,
            source_bundle=source_bundle,
            input_bundle=input_bundle,
        )
        selection_bundle = load_dependency_selection(
            project_root=self.project_root,
            directory=(
                self._run_directory(record.run_id) / 'dependency-selection'
            ),
            target=target,
            paddle_commit=record.paddle_commit,
            dependency_bundle=dependency_bundle,
            dependency_evidence_id=dependency_evidence_id,
        )
        if data != selection_bundle.to_dict(self.project_root):
            raise RunStateError('selection 资料与状态证据不一致')

    def _audit_dependency_source_state(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]],
    ) -> None:
        (
            target,
            paddle_root,
            input_bundle,
            dependency_bundle,
            selection_bundle,
        ) = self._dependency_context(record)
        followed = set(followed_candidate_ids(selection_bundle))
        run_directory = self._run_directory(record.run_id)
        root = run_directory / 'dependency-sources'
        correction_root = run_directory / 'dependency-source-corrections'
        stored_directories = {
            root / item for item in completed_candidate_ids(root)
        } | {
            correction_root / item
            for item in completed_candidate_ids(correction_root)
        }
        stored = {item.name for item in stored_directories}
        if not stored.issubset(followed):
            raise RunStateError('依赖源码目录包含未选择的候选')
        source_evidence: list[tuple[str, dict[str, object]]] = []
        for evidence_id in record.evidence_ids:
            evidence = evidence_by_id[evidence_id]
            if evidence.get('tool') != 'run-dependency-source-read':
                continue
            data = evidence.get('data')
            if not isinstance(data, dict):
                raise RunStateError('依赖源码证据 data 无效')
            candidate_id = data.get('candidate_id')
            if not isinstance(candidate_id, str):
                raise RunStateError('依赖源码证据缺少候选编号')
            source_evidence.append((candidate_id, data))
        committed = {item[0] for item in source_evidence}
        if not committed.issubset(followed):
            raise RunStateError('依赖源码证据包含未选择的候选')
        if (
            record.state
            in {
                RunState.DEPENDENCY_SOURCES_READY,
                RunState.DEPENDENCY_MODELS_READY,
                RunState.MODEL_CALLS_LISTED,
                RunState.MODEL_CALLS_SELECTED,
                RunState.MODEL_CALL_SOURCES_READY,
                RunState.MODEL_CALL_MODELS_READY,
                RunState.IR_READY,
                RunState.BOUNDARY_CONDITIONS_READY,
                RunState.PATHS_CHECKED,
                RunState.CLASSIFIED,
            }
            and committed != followed
        ):
            raise RunStateError('DEPENDENCY_SOURCES_READY 缺少依赖源码证据')
        committed_directories: set[Path] = set()
        for candidate_id, evidence_data in source_evidence:
            directory_value = evidence_data.get('directory')
            if not isinstance(directory_value, str):
                raise RunStateError('依赖源码证据缺少资料目录')
            relative = _project_relative(
                self.project_root,
                self.project_root / directory_value,
                '依赖源码资料目录',
            )
            allowed_directories = {
                self._run_directory(record.run_id)
                / 'dependency-sources'
                / candidate_id,
                self._run_directory(record.run_id)
                / 'dependency-source-corrections'
                / candidate_id,
            }
            directory = self.project_root / relative
            if directory not in allowed_directories:
                raise RunStateError('依赖源码证据指向了不允许的目录')
            committed_directories.add(directory)
            bundle = load_dependency_source_bundle(
                project_root=self.project_root,
                directory=directory,
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                candidate_id=candidate_id,
                dependency_bundle=dependency_bundle,
                selection_bundle=selection_bundle,
                input_bundle=input_bundle,
            )
            if evidence_data != bundle.to_dict(self.project_root):
                raise RunStateError('依赖源码资料与状态证据不一致')
        for directory in stored_directories - committed_directories:
            load_dependency_source_bundle(
                project_root=self.project_root,
                directory=directory,
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                candidate_id=directory.name,
                dependency_bundle=dependency_bundle,
                selection_bundle=selection_bundle,
                input_bundle=input_bundle,
            )

    def _audit_dependency_model_state(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]],
    ) -> None:
        (
            target,
            paddle_root,
            input_bundle,
            dependency_bundle,
            selection_bundle,
        ) = self._dependency_context(record)
        followed = set(followed_candidate_ids(selection_bundle))
        run_directory = self._run_directory(record.run_id)
        root = run_directory / 'dependency-models'
        correction_root = run_directory / 'dependency-model-corrections'
        stored_directories = {
            root / item for item in completed_model_candidate_ids(root)
        } | {
            correction_root / item
            for item in completed_model_candidate_ids(correction_root)
        }
        stored = {item.name for item in stored_directories}
        if not stored.issubset(followed):
            raise RunStateError('依赖模型目录包含未选择的候选')

        model_evidence: dict[str, tuple[str, dict[str, object]]] = {}
        for evidence_id in record.evidence_ids:
            evidence = evidence_by_id[evidence_id]
            if evidence.get('tool') != 'run-dependency-model':
                continue
            data = evidence.get('data')
            if not isinstance(data, dict):
                raise RunStateError('依赖模型证据 data 无效')
            candidate_id = data.get('candidate_id')
            if not isinstance(candidate_id, str):
                raise RunStateError('依赖模型证据缺少候选编号')
            model_evidence[candidate_id] = (evidence_id, data)
        committed = set(model_evidence)
        if not committed.issubset(followed):
            raise RunStateError('依赖模型证据包含未选择的候选')
        if (
            record.state
            in {
                RunState.DEPENDENCY_MODELS_READY,
                RunState.MODEL_CALLS_LISTED,
                RunState.MODEL_CALLS_SELECTED,
                RunState.MODEL_CALL_SOURCES_READY,
                RunState.MODEL_CALL_MODELS_READY,
                RunState.IR_READY,
                RunState.BOUNDARY_CONDITIONS_READY,
                RunState.PATHS_CHECKED,
                RunState.CLASSIFIED,
            }
            and committed != followed
        ):
            raise RunStateError('DEPENDENCY_MODELS_READY 缺少依赖模型证据')

        profile = load_locked_header_profile(
            self.project_root / 'configs/header-profile.lock.json'
        )
        build_bundle = load_build_bundle(
            directory=self._run_directory(record.run_id) / 'build',
            paddle_root=paddle_root,
            run_id=record.run_id,
            target=target,
            paddle_commit=record.paddle_commit,
            profile=profile,
        )
        committed_directories: set[Path] = set()
        for candidate_id, (_, data) in model_evidence.items():
            model_directory_value = data.get('directory')
            if not isinstance(model_directory_value, str):
                raise RunStateError('依赖模型证据缺少资料目录')
            model_directory = self.project_root / model_directory_value
            allowed_model_directories = {
                self._run_directory(record.run_id)
                / 'dependency-models'
                / candidate_id,
                self._run_directory(record.run_id)
                / 'dependency-model-corrections'
                / candidate_id,
            }
            if model_directory not in allowed_model_directories:
                raise RunStateError('依赖模型证据指向了不允许的目录')
            committed_directories.add(model_directory)
            source_evidence_id = data.get('source_evidence_id')
            if not isinstance(source_evidence_id, str):
                raise RunStateError('依赖模型证据缺少源码证据编号')
            source_evidence = evidence_by_id.get(source_evidence_id)
            if (
                source_evidence is None
                or source_evidence.get('tool') != 'run-dependency-source-read'
            ):
                raise RunStateError('依赖模型引用的不是当前运行的源码证据')
            source_data = source_evidence.get('data')
            if (
                not isinstance(source_data, dict)
                or source_data.get('candidate_id') != candidate_id
            ):
                raise RunStateError('依赖模型引用的源码候选不一致')
            source_directory = source_data.get('directory')
            if not isinstance(source_directory, str):
                raise RunStateError('依赖源码证据缺少资料目录')
            source_bundle = load_dependency_source_bundle(
                project_root=self.project_root,
                directory=self.project_root / source_directory,
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                candidate_id=candidate_id,
                dependency_bundle=dependency_bundle,
                selection_bundle=selection_bundle,
                input_bundle=input_bundle,
            )
            bundle = load_dependency_model_bundle(
                project_root=self.project_root,
                directory=model_directory,
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                candidate_id=candidate_id,
                source_bundle=source_bundle,
                source_evidence_id=source_evidence_id,
                build_bundle=build_bundle,
                profile=profile,
            )
            if data != bundle.to_dict(self.project_root):
                raise RunStateError('依赖模型资料与状态证据不一致')
        for model_directory in stored_directories - committed_directories:
            candidate_id = model_directory.name
            source_evidence_id, source_data = self._latest_dependency_source(
                record, candidate_id=candidate_id
            )
            source_directory = source_data.get('directory')
            if not isinstance(source_directory, str):
                raise RunStateError('依赖源码证据缺少资料目录')
            source_bundle = load_dependency_source_bundle(
                project_root=self.project_root,
                directory=self.project_root / source_directory,
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                candidate_id=candidate_id,
                dependency_bundle=dependency_bundle,
                selection_bundle=selection_bundle,
                input_bundle=input_bundle,
            )
            load_dependency_model_bundle(
                project_root=self.project_root,
                directory=model_directory,
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                candidate_id=candidate_id,
                source_bundle=source_bundle,
                source_evidence_id=source_evidence_id,
                build_bundle=build_bundle,
                profile=profile,
            )

    def _dependency_model_inputs(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[DependencyModelInput, ...]:
        latest: dict[str, DependencyModelInput] = {}
        for evidence_id in reversed(record.evidence_ids):
            evidence = (
                evidence_by_id[evidence_id]
                if evidence_by_id is not None
                else _read_json_object(
                    self._run_directory(record.run_id)
                    / 'evidence'
                    / f'{evidence_id}.json',
                    '证据文件',
                )
            )
            if evidence.get('tool') != 'run-dependency-model':
                continue
            data = evidence.get('data')
            if not isinstance(data, dict):
                raise RunStateError('依赖模型证据 data 无效')
            candidate_id = data.get('candidate_id')
            if not isinstance(candidate_id, str):
                raise RunStateError('依赖模型证据缺少候选编号')
            if candidate_id in latest:
                continue
            directory = data.get('directory')
            manifest_sha256 = data.get('manifest_sha256')
            record_sha256 = data.get('record_sha256')
            if not all(
                isinstance(value, str)
                for value in (directory, manifest_sha256, record_sha256)
            ):
                raise RunStateError('依赖模型证据缺少文件身份')
            latest[candidate_id] = DependencyModelInput(
                candidate_id=candidate_id,
                evidence_id=evidence_id,
                directory=self.project_root / str(directory),
                manifest_sha256=str(manifest_sha256),
                record_sha256=str(record_sha256),
            )
        return tuple(latest[key] for key in sorted(latest))

    def _model_call_context(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[Any, ...]:
        _, target_path = self._verified_config_paths(record)
        target = load_analysis_target(target_path)
        model_inputs = self._dependency_model_inputs(record, evidence_by_id)
        model_call_evidence_id = self._latest_evidence_id(
            record,
            tool='run-model-call-list',
        )
        bundle = load_model_call_bundle(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id) / 'model-calls',
            run_directory=self._run_directory(record.run_id),
            target=target,
            paddle_commit=record.paddle_commit,
            model_inputs=model_inputs,
        )
        return target, model_inputs, model_call_evidence_id, bundle

    def _audit_model_call_state(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]],
    ) -> None:
        target, model_inputs, evidence_id, bundle = self._model_call_context(
            record,
            evidence_by_id,
        )
        del target, model_inputs
        evidence = evidence_by_id.get(evidence_id)
        data = evidence.get('data') if isinstance(evidence, dict) else None
        if not isinstance(data, dict):
            raise RunStateError('MODEL_CALLS_LISTED 缺少候选证据')
        if data != bundle.to_dict(self.project_root):
            raise RunStateError('模型调用候选资料与状态证据不一致')

    def _audit_model_call_selection_state(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]],
    ) -> None:
        target, _, model_call_evidence_id, model_call_bundle = (
            self._model_call_context(record, evidence_by_id)
        )
        selection_evidence_id = self._latest_evidence_id(
            record,
            tool='run-model-call-select',
        )
        evidence = evidence_by_id.get(selection_evidence_id)
        data = evidence.get('data') if isinstance(evidence, dict) else None
        if not isinstance(data, dict):
            raise RunStateError('MODEL_CALLS_SELECTED 缺少选择证据')
        bundle = load_model_call_selection(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id)
            / 'model-call-selection',
            target=target,
            paddle_commit=record.paddle_commit,
            model_call_bundle=model_call_bundle,
            model_call_evidence_id=model_call_evidence_id,
        )
        if data != bundle.to_dict(self.project_root):
            raise RunStateError('模型调用选择资料与状态证据不一致')

    def _model_call_source_context(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[AnalysisTarget, Path, Any, Any]:
        target, _, model_call_evidence_id, model_call_bundle = (
            self._model_call_context(record, evidence_by_id)
        )
        selection_bundle = load_model_call_selection(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id)
            / 'model-call-selection',
            target=target,
            paddle_commit=record.paddle_commit,
            model_call_bundle=model_call_bundle,
            model_call_evidence_id=model_call_evidence_id,
        )
        lock_path, _ = self._verified_config_paths(record)
        paddle_root = (
            self.project_root / load_source_lock(lock_path).workspace
        ).resolve()
        return target, paddle_root, model_call_bundle, selection_bundle

    def _audit_model_call_source_state(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]],
    ) -> None:
        target, paddle_root, model_call_bundle, selection_bundle = (
            self._model_call_source_context(record, evidence_by_id)
        )
        followed = set(followed_model_call_ids(selection_bundle))
        run_directory = self._run_directory(record.run_id)
        root = run_directory / 'model-call-sources'
        correction_root = run_directory / 'model-call-source-corrections'
        stored_directories = {
            root / item for item in completed_model_call_source_ids(root)
        } | {
            correction_root / item
            for item in completed_model_call_source_ids(correction_root)
        }
        stored = {item.name for item in stored_directories}
        if not stored.issubset(followed):
            raise RunStateError('模型调用源码目录包含未选择的候选')

        source_evidence: dict[str, tuple[str, dict[str, object]]] = {}
        for evidence_id in record.evidence_ids:
            evidence = evidence_by_id[evidence_id]
            if evidence.get('tool') != 'run-model-call-source-read':
                continue
            data = evidence.get('data')
            if not isinstance(data, dict):
                raise RunStateError('模型调用源码证据 data 无效')
            candidate_id = data.get('candidate_id')
            if not isinstance(candidate_id, str):
                raise RunStateError('模型调用源码证据缺少候选编号')
            source_evidence[candidate_id] = (evidence_id, data)
        committed = set(source_evidence)
        if not committed.issubset(followed):
            raise RunStateError('模型调用源码证据包含未选择的候选')
        if (
            record.state
            in {
                RunState.MODEL_CALL_SOURCES_READY,
                RunState.MODEL_CALL_MODELS_READY,
                RunState.IR_READY,
                RunState.BOUNDARY_CONDITIONS_READY,
                RunState.PATHS_CHECKED,
                RunState.CLASSIFIED,
            }
            and committed != followed
        ):
            raise RunStateError('MODEL_CALL_SOURCES_READY 缺少模型调用源码证据')
        committed_directories: set[Path] = set()
        for candidate_id, (_, data) in source_evidence.items():
            directory_value = data.get('directory')
            if not isinstance(directory_value, str):
                raise RunStateError('模型调用源码证据缺少资料目录')
            directory = self.project_root / _project_relative(
                self.project_root,
                self.project_root / directory_value,
                '模型调用源码资料目录',
            )
            allowed = {
                root / candidate_id,
                self._run_directory(record.run_id)
                / 'model-call-source-corrections'
                / candidate_id,
            }
            if directory not in allowed:
                raise RunStateError('模型调用源码证据指向了不允许的目录')
            committed_directories.add(directory)
            bundle = load_model_call_source_bundle(
                project_root=self.project_root,
                directory=directory,
                run_directory=self._run_directory(record.run_id),
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                candidate_id=candidate_id,
                model_call_bundle=model_call_bundle,
                selection_bundle=selection_bundle,
            )
            if data != bundle.to_dict(self.project_root):
                raise RunStateError('模型调用源码资料与状态证据不一致')
        for directory in stored_directories - committed_directories:
            load_model_call_source_bundle(
                project_root=self.project_root,
                directory=directory,
                run_directory=run_directory,
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                candidate_id=directory.name,
                model_call_bundle=model_call_bundle,
                selection_bundle=selection_bundle,
            )

    def _audit_model_call_model_state(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]],
    ) -> None:
        target, paddle_root, model_call_bundle, selection_bundle = (
            self._model_call_source_context(record, evidence_by_id)
        )
        followed = set(followed_model_call_ids(selection_bundle))
        root = self._run_directory(record.run_id) / 'model-call-models'
        stored_directories = {
            root / item for item in completed_model_call_model_ids(root)
        }
        stored = {item.name for item in stored_directories}
        if not stored.issubset(followed):
            raise RunStateError('模型调用模型目录包含未选择的候选')

        model_evidence: dict[str, dict[str, object]] = {}
        for evidence_id in record.evidence_ids:
            evidence = evidence_by_id[evidence_id]
            if evidence.get('tool') != 'run-model-call-model':
                continue
            data = evidence.get('data')
            if not isinstance(data, dict):
                raise RunStateError('模型调用模型证据 data 无效')
            candidate_id = data.get('candidate_id')
            if not isinstance(candidate_id, str):
                raise RunStateError('模型调用模型证据缺少候选编号')
            model_evidence[candidate_id] = data
        committed = set(model_evidence)
        if not committed.issubset(followed):
            raise RunStateError('模型调用模型证据包含未选择的候选')
        if (
            record.state
            in {
                RunState.MODEL_CALL_MODELS_READY,
                RunState.IR_READY,
                RunState.BOUNDARY_CONDITIONS_READY,
                RunState.PATHS_CHECKED,
                RunState.CLASSIFIED,
            }
            and committed != followed
        ):
            raise RunStateError('MODEL_CALL_MODELS_READY 缺少模型调用模型证据')

        profile = load_locked_header_profile(
            self.project_root / 'configs/header-profile.lock.json'
        )
        build_bundle = load_build_bundle(
            directory=self._run_directory(record.run_id) / 'build',
            paddle_root=paddle_root,
            run_id=record.run_id,
            target=target,
            paddle_commit=record.paddle_commit,
            profile=profile,
        )
        committed_directories: set[Path] = set()
        for candidate_id, data in model_evidence.items():
            source_evidence_id, source_data = self._latest_model_call_source(
                record,
                candidate_id=candidate_id,
            )
            source_directory_value = source_data.get('directory')
            if not isinstance(source_directory_value, str):
                raise RunStateError('模型调用源码证据缺少资料目录')
            source_bundle = load_model_call_source_bundle(
                project_root=self.project_root,
                directory=self.project_root / source_directory_value,
                run_directory=self._run_directory(record.run_id),
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                candidate_id=candidate_id,
                model_call_bundle=model_call_bundle,
                selection_bundle=selection_bundle,
            )
            directory_value = data.get('directory')
            if not isinstance(directory_value, str):
                raise RunStateError('模型调用模型证据缺少资料目录')
            directory = self.project_root / _project_relative(
                self.project_root,
                self.project_root / directory_value,
                '模型调用模型资料目录',
            )
            if directory != root / candidate_id:
                raise RunStateError('模型调用模型证据指向了不允许的目录')
            committed_directories.add(directory)
            bundle = load_model_call_model_bundle(
                project_root=self.project_root,
                directory=directory,
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                candidate_id=candidate_id,
                source_bundle=source_bundle,
                source_evidence_id=source_evidence_id,
                build_bundle=build_bundle,
                profile=profile,
            )
            if data != bundle.to_dict(self.project_root):
                raise RunStateError('模型调用模型资料与状态证据不一致')
        for directory in stored_directories - committed_directories:
            candidate_id = directory.name
            source_evidence_id, source_data = self._latest_model_call_source(
                record, candidate_id=candidate_id
            )
            source_directory_value = source_data.get('directory')
            if not isinstance(source_directory_value, str):
                raise RunStateError('模型调用源码证据缺少资料目录')
            source_bundle = load_model_call_source_bundle(
                project_root=self.project_root,
                directory=self.project_root / source_directory_value,
                run_directory=self._run_directory(record.run_id),
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                candidate_id=candidate_id,
                model_call_bundle=model_call_bundle,
                selection_bundle=selection_bundle,
            )
            load_model_call_model_bundle(
                project_root=self.project_root,
                directory=directory,
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                candidate_id=candidate_id,
                source_bundle=source_bundle,
                source_evidence_id=source_evidence_id,
                build_bundle=build_bundle,
                profile=profile,
            )

    def _boundary_bundle_context(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[Any, ...]:
        (
            target,
            _,
            input_bundle,
            dependency_bundle,
            dependency_selection,
        ) = self._dependency_context(record)
        _, _, _, model_call_bundle = self._model_call_context(
            record, evidence_by_id
        )
        model_call_evidence_id = self._latest_evidence_id(
            record,
            tool='run-model-call-list',
        )
        model_call_selection = load_model_call_selection(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id)
            / 'model-call-selection',
            target=target,
            paddle_commit=record.paddle_commit,
            model_call_bundle=model_call_bundle,
            model_call_evidence_id=model_call_evidence_id,
        )
        input_evidence_id = self._latest_evidence_id(
            record,
            tool='run-input-describe',
        )
        dependency_models = tuple(
            BoundaryModelInput(
                candidate_id=item.candidate_id,
                evidence_id=item.evidence_id,
                directory=item.directory,
                manifest_sha256=item.manifest_sha256,
                record_sha256=item.record_sha256,
            )
            for item in self._dependency_model_inputs(record, evidence_by_id)
        )
        latest_model_calls: dict[str, BoundaryModelInput] = {}
        for evidence_id in reversed(record.evidence_ids):
            evidence = (
                evidence_by_id[evidence_id]
                if evidence_by_id is not None
                else _read_json_object(
                    self._run_directory(record.run_id)
                    / 'evidence'
                    / f'{evidence_id}.json',
                    '证据文件',
                )
            )
            if evidence.get('tool') != 'run-model-call-model':
                continue
            data = evidence.get('data')
            if not isinstance(data, dict):
                raise RunStateError('模型调用模型证据 data 无效')
            candidate_id = data.get('candidate_id')
            if not isinstance(candidate_id, str):
                raise RunStateError('模型调用模型证据缺少候选编号')
            if candidate_id in latest_model_calls:
                continue
            values = (
                data.get('directory'),
                data.get('manifest_sha256'),
                data.get('record_sha256'),
            )
            if not all(isinstance(value, str) for value in values):
                raise RunStateError('模型调用模型证据缺少文件身份')
            latest_model_calls[candidate_id] = BoundaryModelInput(
                candidate_id=candidate_id,
                evidence_id=evidence_id,
                directory=self.project_root / str(values[0]),
                manifest_sha256=str(values[1]),
                record_sha256=str(values[2]),
            )
        model_call_models = tuple(
            latest_model_calls[key] for key in sorted(latest_model_calls)
        )
        return (
            target,
            input_bundle,
            input_evidence_id,
            dependency_bundle,
            dependency_selection,
            dependency_models,
            model_call_bundle,
            model_call_selection,
            model_call_models,
        )

    def _audit_boundary_state(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]],
    ) -> None:
        evidence_id = self._latest_evidence_id(
            record,
            tool='run-boundary-compose',
        )
        evidence = evidence_by_id.get(evidence_id)
        data = evidence.get('data') if isinstance(evidence, dict) else None
        if not isinstance(data, dict):
            raise RunStateError('IR_READY 缺少统一边界证据')
        context = self._boundary_bundle_context(record, evidence_by_id)
        _, _, source_target, _, source_bundle = self._source_context(record)
        semantic_artifact = prepare_semantic_artifact(
            project_root=self.project_root,
            ast=source_bundle.directory / 'ast.json',
            entry=source_target.entry,
            entry_type=source_target.entry_type,
            target_dtype=source_target.dtype,
            contract_records=contract_records_for_source(source_bundle),
        )
        bundle = load_boundary_bundle(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id) / 'boundary-model',
            run_directory=self._run_directory(record.run_id),
            target=context[0],
            paddle_commit=record.paddle_commit,
            input_bundle=context[1],
            input_evidence_id=context[2],
            dependency_bundle=context[3],
            dependency_selection=context[4],
            dependency_models=context[5],
            model_call_bundle=context[6],
            model_call_selection=context[7],
            model_call_models=context[8],
            semantic_artifact=semantic_artifact,
        )
        if data != bundle.to_dict(self.project_root):
            raise RunStateError('统一边界资料与状态证据不一致')

    def _audit_boundary_condition_state(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]],
    ) -> None:
        evidence_id = self._latest_evidence_id(
            record, tool='run-boundary-condition-build'
        )
        evidence = evidence_by_id.get(evidence_id)
        data = evidence.get('data') if isinstance(evidence, dict) else None
        if not isinstance(data, dict):
            raise RunStateError('BOUNDARY_CONDITIONS_READY 缺少边界条件证据')
        _, bundle = self._boundary_condition_context(record, evidence_by_id)
        if data != bundle.to_dict(self.project_root):
            raise RunStateError('边界条件资料与状态证据不一致')

    def _boundary_condition_context(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[AnalysisTarget, Any]:
        context = self._boundary_bundle_context(record, evidence_by_id)
        _, _, source_target, _, source_bundle = self._source_context(record)
        semantic_artifact = prepare_semantic_artifact(
            project_root=self.project_root,
            ast=source_bundle.directory / 'ast.json',
            entry=source_target.entry,
            entry_type=source_target.entry_type,
            target_dtype=source_target.dtype,
            contract_records=contract_records_for_source(source_bundle),
        )
        boundary_evidence_id = self._latest_evidence_id(
            record, tool='run-boundary-compose'
        )
        boundary = load_boundary_bundle(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id) / 'boundary-model',
            run_directory=self._run_directory(record.run_id),
            target=context[0],
            paddle_commit=record.paddle_commit,
            input_bundle=context[1],
            input_evidence_id=context[2],
            dependency_bundle=context[3],
            dependency_selection=context[4],
            dependency_models=context[5],
            model_call_bundle=context[6],
            model_call_selection=context[7],
            model_call_models=context[8],
            semantic_artifact=semantic_artifact,
        )
        _, _, target, paddle_root, source_bundle = self._source_context(record)
        bundle = load_boundary_condition_bundle(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id)
            / 'boundary-conditions',
            run_directory=self._run_directory(record.run_id),
            paddle_root=paddle_root,
            target=target,
            paddle_commit=record.paddle_commit,
            boundary_bundle=boundary,
            boundary_evidence_id=boundary_evidence_id,
            source_bundle=source_bundle,
            dependency_models=context[5],
            model_call_models=context[8],
        )
        return target, bundle

    def _audit_path_state(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]],
    ) -> None:
        evidence_id = self._latest_evidence_id(record, tool='run-path-check')
        evidence = evidence_by_id.get(evidence_id)
        data = evidence.get('data') if isinstance(evidence, dict) else None
        if not isinstance(data, dict):
            raise RunStateError('PATHS_CHECKED 缺少路径证据')
        _, bundle = self._path_context(record, evidence_by_id)
        _, _, source_target, _, source_bundle = self._source_context(record)
        generic = prepare_generic_paths(
            project_root=self.project_root,
            source_bundle=source_bundle,
            entry=source_target.entry,
            entry_type=source_target.entry_type,
            target_dtype=source_target.dtype,
        )
        expected = bundle.to_dict(self.project_root)
        expected['generic_artifacts'] = generic.to_dict(self.project_root)
        if data != expected:
            raise RunStateError('路径资料与状态证据不一致')

    def _path_context(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[AnalysisTarget, Any]:
        target, boundary_conditions = self._boundary_condition_context(
            record, evidence_by_id
        )
        boundary_condition_evidence_id = self._latest_evidence_id(
            record, tool='run-boundary-condition-build'
        )
        bundle = load_path_bundle(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id) / 'paths',
            run_directory=self._run_directory(record.run_id),
            target=target,
            paddle_commit=record.paddle_commit,
            boundary_condition_bundle=boundary_conditions,
            boundary_condition_evidence_id=boundary_condition_evidence_id,
        )
        return target, bundle

    def _audit_classification_state(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]],
    ) -> None:
        evidence_id = self._latest_evidence_id(record, tool='run-classify')
        evidence = evidence_by_id.get(evidence_id)
        data = evidence.get('data') if isinstance(evidence, dict) else None
        if not isinstance(data, dict):
            raise RunStateError('CLASSIFIED 缺少分类证据')
        target, paths = self._path_context(record, evidence_by_id)
        path_evidence_id = self._latest_evidence_id(
            record, tool='run-path-check'
        )
        bundle = load_classification_bundle(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id) / 'classification',
            run_directory=self._run_directory(record.run_id),
            target=target,
            paddle_commit=record.paddle_commit,
            path_bundle=paths,
            path_evidence_id=path_evidence_id,
        )
        _, _, source_target, _, source_bundle = self._source_context(record)
        generic = prepare_generic_proof_artifacts(
            project_root=self.project_root,
            source_bundle=source_bundle,
            entry=source_target.entry,
            entry_type=source_target.entry_type,
            target_dtype=source_target.dtype,
        )
        expected = bundle.to_dict(self.project_root)
        expected['generic_artifacts'] = generic.to_dict(self.project_root)
        if data != expected:
            raise RunStateError('分类资料与状态证据不一致')

    def _audit_report_state(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]],
    ) -> None:
        report_evidence_id = next(
            (
                item
                for item in reversed(record.evidence_ids)
                if evidence_by_id[item].get('tool') == 'run-report-build'
            ),
            None,
        )
        if report_evidence_id is None:
            raise RunStateError('REPORTED 缺少报告证据')
        data = evidence_by_id[report_evidence_id].get('data')
        if not isinstance(data, dict):
            raise RunStateError('REPORTED 报告证据缺少 data')
        target, path_bundle = self._path_context(record, evidence_by_id)
        path_evidence_id = self._latest_evidence_id(
            record, tool='run-path-check'
        )
        classification_evidence_id = self._latest_evidence_id(
            record, tool='run-classify'
        )
        classification = load_classification_bundle(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id) / 'classification',
            run_directory=self._run_directory(record.run_id),
            target=target,
            paddle_commit=record.paddle_commit,
            path_bundle=path_bundle,
            path_evidence_id=path_evidence_id,
        )
        _, _, source_target, _, source_bundle = self._source_context(record)
        generic = prepare_generic_report_artifacts(
            project_root=self.project_root,
            source_bundle=source_bundle,
            entry=source_target.entry,
            entry_type=source_target.entry_type,
            target_dtype=source_target.dtype,
        )
        bundle = load_report_bundle(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id) / 'report',
            run_directory=self._run_directory(record.run_id),
            target=target,
            paddle_commit=record.paddle_commit,
            classification=classification,
            classification_evidence_id=classification_evidence_id,
            generic_report=generic.report,
        )
        expected = bundle.to_dict(self.project_root)
        expected['generic_artifacts'] = generic.to_dict(self.project_root)
        if data != expected:
            raise RunStateError('报告资料与状态证据不一致')

    def _dependency_context(self, record: RunRecord) -> tuple[Any, ...]:
        _, _, target, paddle_root, source_bundle = self._source_context(record)
        input_bundle = load_input_bundle(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id) / 'input-model',
            paddle_root=paddle_root,
            target=target,
            paddle_commit=record.paddle_commit,
            source_bundle=source_bundle,
        )
        dependency_bundle = load_dependency_bundle(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id) / 'dependencies',
            paddle_root=paddle_root,
            target=target,
            paddle_commit=record.paddle_commit,
            source_bundle=source_bundle,
            input_bundle=input_bundle,
        )
        dependency_evidence_id = self._selection_dependency_evidence_id(record)
        selection_bundle = load_dependency_selection(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id)
            / 'dependency-selection',
            target=target,
            paddle_commit=record.paddle_commit,
            dependency_bundle=dependency_bundle,
            dependency_evidence_id=dependency_evidence_id,
        )
        return (
            target,
            paddle_root,
            input_bundle,
            dependency_bundle,
            selection_bundle,
        )

    def _selection_dependency_evidence_id(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]] | None = None,
    ) -> str:
        manifest = _read_json_object(
            self._run_directory(record.run_id)
            / 'dependency-selection'
            / 'selection-manifest.json',
            'selection manifest',
        )
        evidence_id = _validate_sha256(
            manifest.get('dependency_evidence_id'),
            'dependency_evidence_id',
        )
        if evidence_id not in record.evidence_ids:
            raise RunStateError('依赖选择引用了当前运行之外的证据')
        if evidence_by_id is None:
            evidence = _read_json_object(
                self._run_directory(record.run_id)
                / 'evidence'
                / f'{evidence_id}.json',
                'dependency 证据',
            )
        else:
            evidence = evidence_by_id[evidence_id]
        if evidence.get('tool') != 'run-dependency-list':
            raise RunStateError('依赖选择引用的不是 dependency 证据')
        return evidence_id

    def _source_context(
        self, record: RunRecord
    ) -> tuple[Any, Any, AnalysisTarget, Path, Any]:
        profile = load_locked_header_profile(
            self.project_root / 'configs/header-profile.lock.json'
        )
        lock_path, target_path = self._verified_config_paths(record)
        lock = load_source_lock(lock_path)
        target = load_analysis_target(target_path)
        paddle_root = (self.project_root / lock.workspace).resolve()
        build_bundle = load_build_bundle(
            directory=self._run_directory(record.run_id) / 'build',
            paddle_root=paddle_root,
            run_id=record.run_id,
            target=target,
            paddle_commit=record.paddle_commit,
            profile=profile,
        )
        source_bundle = load_source_bundle(
            project_root=self.project_root,
            directory=self._run_directory(record.run_id) / 'source',
            paddle_root=paddle_root,
            target=target,
            paddle_commit=record.paddle_commit,
            profile=profile,
            build_bundle=build_bundle,
        )
        return profile, lock, target, paddle_root, source_bundle

    def _audit_evidence(
        self,
        record: RunRecord,
    ) -> dict[str, dict[str, Any]]:
        directory = self._run_directory(record.run_id) / 'evidence'
        expected_files = {f'{item}.json' for item in record.evidence_ids}
        try:
            actual_files = {
                path.name for path in directory.iterdir() if path.is_file()
            }
        except FileNotFoundError as error:
            raise RunStateError(f'证据目录不存在：{directory}') from error
        if actual_files != expected_files:
            raise RunStateError('运行记录与证据目录中的文件不一致')

        evidence_by_id = {}
        for evidence_id in record.evidence_ids:
            path = directory / f'{evidence_id}.json'
            payload = _read_json_object(path, '证据文件')
            _require_exact_keys(payload, _EVIDENCE_KEYS, '证据文件')
            if payload.get('schema_version') != TOOL_SCHEMA_VERSION:
                raise RunStateError(f'证据 schema_version 不受支持：{path}')
            if payload.get('evidence_id') != evidence_id:
                raise RunStateError(f'证据编号与文件名不一致：{path}')
            evidence_payload = {
                key: value
                for key, value in payload.items()
                if key != 'evidence_id'
            }
            actual_id = hashlib.sha256(
                canonical_json(evidence_payload)
            ).hexdigest()
            if actual_id != evidence_id:
                raise RunStateError(f'证据内容与编号不一致：{path}')
            if payload.get('run_id') != record.run_id:
                raise RunStateError(f'证据属于其他运行：{path}')
            if payload.get('target_id') != record.target_id:
                raise RunStateError(f'证据属于其他目标：{path}')
            if payload.get('paddle_commit') != record.paddle_commit:
                raise RunStateError(f'证据属于其他 Paddle commit：{path}')
            self._validate_evidence_fields(payload, path)
            evidence_by_id[evidence_id] = payload
        return evidence_by_id

    @staticmethod
    def _validate_evidence_fields(
        payload: dict[str, Any],
        path: Path,
    ) -> None:
        for field in ('tool', 'tool_version'):
            _required_string(payload.get(field), f'证据 {field}')
        if payload.get('status') not in {'ok', 'blocked', 'error'}:
            raise RunStateError(f'证据 status 无效：{path}')
        if not isinstance(payload.get('data'), dict):
            raise RunStateError(f'证据 data 必须是对象：{path}')
        diagnostics = payload.get('diagnostics')
        if not isinstance(diagnostics, list) or not all(
            isinstance(item, dict) for item in diagnostics
        ):
            raise RunStateError(f'证据 diagnostics 必须是对象数组：{path}')
        next_tools = payload.get('next_allowed_tools')
        if not isinstance(next_tools, list) or not all(
            isinstance(item, str) and item for item in next_tools
        ):
            raise RunStateError(
                f'证据 next_allowed_tools 必须是字符串数组：{path}'
            )
        if len(next_tools) != len(set(next_tools)):
            raise RunStateError(f'证据 next_allowed_tools 不能重复：{path}')

    def _audit_events(
        self,
        record: RunRecord,
        evidence_by_id: dict[str, dict[str, Any]],
    ) -> int:
        path = self._run_directory(record.run_id) / 'events.jsonl'
        try:
            lines = path.read_text(encoding='utf-8').splitlines()
        except FileNotFoundError as error:
            raise RunStateError(f'事件记录不存在：{path}') from error
        except (OSError, UnicodeError) as error:
            raise RunStateError(f'无法读取事件记录：{path}') from error
        if len(lines) != len(record.evidence_ids):
            raise RunStateError('事件数量与运行记录中的证据数量不一致')

        current_state = None
        for index, (line, evidence_id) in enumerate(
            zip(lines, record.evidence_ids, strict=True)
        ):
            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                raise RunStateError(
                    f'事件记录第 {index + 1} 行不是有效 JSON'
                ) from error
            if not isinstance(event, dict):
                raise RunStateError(f'事件记录第 {index + 1} 行必须是对象')
            _require_exact_keys(event, _EVENT_KEYS, '事件记录')
            if event.get('schema_version') != 1:
                raise RunStateError('事件记录 schema_version 不受支持')
            if event.get('evidence_id') != evidence_id:
                raise RunStateError('事件顺序与运行记录中的证据顺序不一致')
            evidence = evidence_by_id[evidence_id]
            if event.get('tool') != evidence.get('tool'):
                raise RunStateError('事件工具与证据工具不一致')
            current_state = self._validate_event_transition(
                event,
                current_state=current_state,
                index=index,
            )

        if current_state != record.state:
            raise RunStateError('事件最终状态与运行记录不一致')
        return len(lines)

    @staticmethod
    def _validate_event_transition(
        event: dict[str, Any],
        *,
        current_state: RunState | None,
        index: int,
    ) -> RunState:
        try:
            return validate_event_transition(
                event, current_state=current_state, index=index
            )
        except TransitionError as error:
            raise RunStateError(str(error)) from error

    @staticmethod
    def _next_tools(state: RunState) -> tuple[str, ...]:
        """Keep the historical facade while the graph lives in runtime.state."""
        return next_allowed_tools(state)

    def _write_evidence(self, run_id: str, result: ToolResult) -> ToolResult:
        try:
            return EvidenceLedger(self._run_directory(run_id)).write_evidence(
                result
            )
        except LedgerError as error:
            raise RunStateError(str(error)) from error

    def _append_event(
        self,
        run_id: str,
        *,
        tool: str,
        from_state: RunState | None,
        to_state: RunState,
        evidence_id: str,
    ) -> None:
        EvidenceLedger(self._run_directory(run_id)).append_event(
            tool=tool,
            from_state=from_state,
            to_state=to_state,
            evidence_id=evidence_id,
            timestamp=_now(),
        )

    def create(self, source_lock_path: Path, target_path: Path) -> ToolResult:
        if not source_lock_path.is_absolute():
            source_lock_path = self.project_root / source_lock_path
        if not target_path.is_absolute():
            target_path = self.project_root / target_path
        lock_relative = _project_relative(
            self.project_root,
            source_lock_path,
            'source lock',
        )
        target_relative = _project_relative(
            self.project_root,
            target_path,
            'target',
        )
        lock = load_source_lock(self.project_root / lock_relative)
        target = load_analysis_target(self.project_root / target_relative)
        if target.paddle_commit != lock.commit:
            raise RunStateError('目标与 Paddle 版本不一致')
        _validate_target_id(target.target_id)

        lock_sha256 = sha256_file(self.project_root / lock_relative)
        target_sha256 = sha256_file(self.project_root / target_relative)

        with self._runs_lock():
            compatible = self._compatible_run(
                target_id=target.target_id,
                paddle_commit=lock.commit,
                source_lock_sha256=lock_sha256,
                target_sha256=target_sha256,
            )
            if compatible is not None:
                raise RunStateError(
                    '已存在相同配置的运行：'
                    f'{compatible.run_id}；请先执行 run-status'
                )

            return self._create_unlocked(
                lock=lock,
                target=target,
                lock_relative=lock_relative,
                target_relative=target_relative,
                lock_sha256=lock_sha256,
                target_sha256=target_sha256,
            )

    def _create_unlocked(
        self,
        *,
        lock: PaddleSourceLock,
        target: AnalysisTarget,
        lock_relative: Path,
        target_relative: Path,
        lock_sha256: str,
        target_sha256: str,
    ) -> ToolResult:
        run_id = self._new_run_id(target)
        run_directory = self._run_directory(run_id)
        run_directory.mkdir(parents=True, exist_ok=False)
        created_at = _now()
        record = RunRecord(
            run_id=run_id,
            state=RunState.CREATED,
            source_lock=lock_relative,
            source_lock_sha256=lock_sha256,
            target=target_relative,
            target_sha256=target_sha256,
            target_id=target.target_id,
            paddle_commit=lock.commit,
            created_at=created_at,
            updated_at=created_at,
        )
        data: dict[str, object] = {
            'state': record.state.value,
            'run_directory': str(run_directory.relative_to(self.project_root)),
        }
        result = ToolResult(
            tool='run-create',
            run_id=run_id,
            target_id=record.target_id,
            paddle_commit=record.paddle_commit,
            status='ok',
            data=data,
            next_allowed_tools=('run-target-check',),
        )
        try:
            with self._lock(run_id):
                result = self._write_evidence(run_id, result)
                assert result.evidence_id is not None
                record = replace(record, evidence_ids=(result.evidence_id,))
                write_json(self._record_path(run_id), record.to_dict())
                self._append_event(
                    run_id,
                    tool=result.tool,
                    from_state=None,
                    to_state=record.state,
                    evidence_id=result.evidence_id,
                )
        except Exception:
            shutil.rmtree(run_directory, ignore_errors=True)
            raise
        return result

    def _compatible_run(
        self,
        *,
        target_id: str,
        paddle_commit: str,
        source_lock_sha256: str,
        target_sha256: str,
    ) -> RunRecord | None:
        for path in sorted(self.runs_root.iterdir()):
            if not path.is_dir():
                continue
            try:
                record, _ = self._load_and_audit(path.name)
            except RunStateError as error:
                raise RunStateError(
                    f'发现无法读取的运行目录 {path.name}；请先检查或清理：'
                    f'{error}'
                ) from error
            if (
                record.target_id == target_id
                and record.paddle_commit == paddle_commit
                and record.source_lock_sha256 == source_lock_sha256
                and record.target_sha256 == target_sha256
            ):
                return record
        return None

    def status(self, run_id: str) -> ToolResult:
        record, audit = self._load_and_audit(run_id)
        next_tools = next_allowed_tools(record.state)
        return ToolResult(
            tool='run-status',
            run_id=record.run_id,
            target_id=record.target_id,
            paddle_commit=record.paddle_commit,
            status='ok',
            data={
                'state': record.state.value,
                'evidence_ids': list(record.evidence_ids),
                **audit,
            },
            next_allowed_tools=next_tools,
        )

    def list_runs(self) -> ToolResult:
        runs = []
        diagnostics = []
        if self.runs_root.is_dir():
            for path in sorted(self.runs_root.iterdir()):
                if not path.is_dir():
                    continue
                try:
                    record, _ = self._load_and_audit(path.name)
                except RunStateError as error:
                    diagnostics.append(
                        {
                            'code': type(error).__name__,
                            'message': str(error),
                            'run_id': path.name,
                        }
                    )
                    continue
                runs.append(
                    {
                        'run_id': record.run_id,
                        'target_id': record.target_id,
                        'paddle_commit': record.paddle_commit,
                        'state': record.state.value,
                        'created_at': record.created_at,
                        'updated_at': record.updated_at,
                    }
                )
        runs.sort(
            key=lambda item: (str(item['created_at']), str(item['run_id']))
        )
        return ToolResult(
            tool='run-list',
            run_id=None,
            target_id=None,
            paddle_commit=None,
            status='blocked' if diagnostics else 'ok',
            data={'runs': runs},
            diagnostics=tuple(diagnostics),
            next_allowed_tools=self._list_next_tools(runs, diagnostics),
        )

    def _latest_model_call_source(
        self,
        record: RunRecord,
        *,
        candidate_id: str,
    ) -> tuple[str, dict[str, object]]:
        for evidence_id in reversed(record.evidence_ids):
            path = (
                self._run_directory(record.run_id)
                / 'evidence'
                / f'{evidence_id}.json'
            )
            payload = _read_json_object(path, '证据文件')
            data = payload.get('data')
            if (
                payload.get('tool') == 'run-model-call-source-read'
                and isinstance(data, dict)
                and data.get('candidate_id') == candidate_id
            ):
                return evidence_id, data
        raise RunStateError(f'当前运行缺少模型调用的源码证据：{candidate_id}')

    def _latest_dependency_source(
        self,
        record: RunRecord,
        *,
        candidate_id: str,
    ) -> tuple[str, dict[str, object]]:
        for evidence_id in reversed(record.evidence_ids):
            path = (
                self._run_directory(record.run_id)
                / 'evidence'
                / f'{evidence_id}.json'
            )
            payload = _read_json_object(path, '证据文件')
            data = payload.get('data')
            if (
                payload.get('tool') == 'run-dependency-source-read'
                and isinstance(data, dict)
                and data.get('candidate_id') == candidate_id
            ):
                return evidence_id, data
        raise RunStateError(f'当前运行缺少候选的源码证据：{candidate_id}')

    def _latest_evidence_id(self, record: RunRecord, *, tool: str) -> str:
        for evidence_id in reversed(record.evidence_ids):
            path = (
                self._run_directory(record.run_id)
                / 'evidence'
                / f'{evidence_id}.json'
            )
            payload = _read_json_object(path, '证据文件')
            if payload.get('tool') == tool:
                return evidence_id
        raise RunStateError(f'当前运行缺少工具证据：{tool}')

    def _completed_evidence_candidate_ids(
        self,
        record: RunRecord,
        *,
        tool: str,
    ) -> set[str]:
        completed: set[str] = set()
        for evidence_id in record.evidence_ids:
            path = (
                self._run_directory(record.run_id)
                / 'evidence'
                / f'{evidence_id}.json'
            )
            payload = _read_json_object(path, '证据文件')
            if payload.get('tool') != tool:
                continue
            data = payload.get('data')
            candidate_id = (
                data.get('candidate_id') if isinstance(data, dict) else None
            )
            if not isinstance(candidate_id, str):
                raise RunStateError(f'{tool} 证据缺少候选编号')
            completed.add(candidate_id)
        return completed

    def _record_result(
        self,
        *,
        record: RunRecord,
        result: ToolResult,
        next_state: RunState,
    ) -> ToolResult:
        result = self._write_evidence(record.run_id, result)
        assert result.evidence_id is not None
        if result.evidence_id in record.evidence_ids:
            return result
        updated = replace(
            record,
            state=next_state,
            updated_at=_now(),
            evidence_ids=(*record.evidence_ids, result.evidence_id),
        )
        write_json(self._record_path(record.run_id), updated.to_dict())
        self._append_event(
            record.run_id,
            tool=result.tool,
            from_state=record.state,
            to_state=updated.state,
            evidence_id=result.evidence_id,
        )
        return result

    def _verified_config_paths(self, record: RunRecord) -> tuple[Path, Path]:
        lock_relative = _project_relative(
            self.project_root,
            self.project_root / record.source_lock,
            '运行记录中的 source lock',
        )
        target_relative = _project_relative(
            self.project_root,
            self.project_root / record.target,
            '运行记录中的 target',
        )
        lock_path = self.project_root / lock_relative
        target_path = self.project_root / target_relative
        checks = (
            (lock_path, record.source_lock_sha256, 'Paddle 版本锁'),
            (target_path, record.target_sha256, '分析目标'),
        )
        for path, expected, label in checks:
            if not path.is_file():
                raise RunStateError(f'{label}不存在：{path}')
            actual = sha256_file(path)
            if actual != expected:
                raise RunStateError(f'{label}在创建运行后发生变化：{path}')
        return lock_path, target_path

    def _new_run_id(self, target: AnalysisTarget) -> str:
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        suffix = uuid.uuid4().hex[:8]
        return f'{target.target_id}-{timestamp}-{suffix}'

    @staticmethod
    def _list_next_tools(
        runs: list[dict[str, object]],
        diagnostics: list[dict[str, object]],
    ) -> tuple[str, ...]:
        if diagnostics:
            return ('run-status',) if runs else ()
        return ('run-status', 'run-create') if runs else ('run-create',)


def tool_error_result(
    *,
    tool: str,
    error: Exception,
    run_id: str | None = None,
) -> dict[str, object]:
    return {
        'schema_version': TOOL_SCHEMA_VERSION,
        'tool': tool,
        'tool_version': __version__,
        'run_id': run_id,
        'target_id': None,
        'paddle_commit': None,
        'status': 'error',
        'evidence_id': None,
        'data': {},
        'diagnostics': [
            {
                'code': type(error).__name__,
                'message': str(error),
            }
        ],
        'next_allowed_tools': ['run-list'],
    }
