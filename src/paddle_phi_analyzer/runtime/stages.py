"""Workflow stage operations mixed into the runtime store."""

from pathlib import Path

from ..analysis.boundary_bundle import (
    load_boundary_bundle,
    prepare_boundary_bundle,
)
from ..analysis.boundary_condition_bundle import (
    prepare_boundary_condition_bundle,
)
from ..analysis.classification_bundle import (
    load_classification_bundle,
    prepare_classification_bundle,
)
from ..analysis.path_bundle import prepare_path_bundle
from ..frontend.build_bundle import load_build_bundle, prepare_build_bundle
from ..frontend.profile import load_locked_header_profile
from ..frontend.source_bundle import prepare_source_bundle
from ..frontend.workspace import (
    load_analysis_target,
    load_source_lock,
    verify_analysis_target,
)
from ..modeling.dependency_bundle import (
    load_dependency_bundle,
    prepare_dependency_bundle,
)
from ..modeling.dependency_model_bundle import prepare_dependency_model_bundle
from ..modeling.dependency_selection import prepare_dependency_selection
from ..modeling.dependency_source_bundle import (
    followed_candidate_ids,
    load_dependency_source_bundle,
    prepare_dependency_source_bundle,
)
from ..modeling.input_bundle import load_input_bundle, prepare_input_bundle
from ..modeling.model_call_bundle import prepare_model_call_bundle
from ..modeling.model_call_model_bundle import prepare_model_call_model_bundle
from ..modeling.model_call_selection import (
    followed_model_call_ids,
    prepare_model_call_selection,
)
from ..modeling.model_call_source_bundle import (
    load_model_call_source_bundle,
    prepare_model_call_source_bundle,
)
from ..modeling.semantic_artifact import prepare_semantic_artifact
from ..reporting.report_bundle import prepare_report_bundle
from .contracts import (
    RunStateError,
    ToolResult,
)
from .contracts import (
    project_relative as _project_relative,
)
from .contracts import (
    validate_id as _validate_id,
)
from .generic_artifacts import (
    contract_records_for_source,
    prepare_generic_paths,
    prepare_generic_proof_artifacts,
    prepare_generic_report_artifacts,
)
from .state import RunState, next_allowed_tools


class StageOperations:
    def verify_target(self, run_id: str) -> ToolResult:
        with self._lock(run_id):
            record = self._load_unlocked(run_id)
            self._audit_unlocked(record)
            if record.state not in {
                RunState.CREATED,
                RunState.TARGET_VERIFIED,
                RunState.BUILD_READY,
                RunState.SOURCE_READY,
                RunState.INPUT_MODEL_READY,
                RunState.DEPENDENCIES_LISTED,
                RunState.DEPENDENCIES_SELECTED,
                RunState.DEPENDENCY_SOURCES_READY,
            }:
                raise RunStateError(
                    f'当前状态不能检查目标：{record.state.value}'
                )
            lock_path, target_path = self._verified_config_paths(record)
            lock = load_source_lock(lock_path)
            target = load_analysis_target(target_path)
            verified = verify_analysis_target(
                lock,
                target,
                project_root=self.project_root,
            )
            if verified.target_id != record.target_id:
                raise RunStateError('运行记录与目标配置的 target_id 不一致')
            if verified.commit != record.paddle_commit:
                raise RunStateError('运行记录与目标检查的 commit 不一致')

            data = verified.to_dict()
            paddle = data['paddle']
            assert isinstance(paddle, dict)
            paddle['workspace'] = lock.workspace.as_posix()
            next_state = (
                RunState.TARGET_VERIFIED
                if record.state == RunState.CREATED
                else record.state
            )
            result = ToolResult(
                tool='run-target-check',
                run_id=record.run_id,
                target_id=record.target_id,
                paddle_commit=record.paddle_commit,
                status='ok',
                data=data,
                next_allowed_tools=next_allowed_tools(next_state),
            )
            return self._record_result(
                record=record,
                result=result,
                next_state=next_state,
            )

    def prepare_build(self, run_id: str) -> ToolResult:
        with self._lock(run_id):
            record = self._load_unlocked(run_id)
            self._audit_unlocked(record)
            if record.state not in {
                RunState.TARGET_VERIFIED,
                RunState.BUILD_READY,
                RunState.SOURCE_READY,
                RunState.INPUT_MODEL_READY,
                RunState.DEPENDENCIES_LISTED,
                RunState.DEPENDENCIES_SELECTED,
                RunState.DEPENDENCY_SOURCES_READY,
            }:
                raise RunStateError(
                    f'当前状态不能准备编译信息：{record.state.value}'
                )
            lock_path, target_path = self._verified_config_paths(record)
            lock = load_source_lock(lock_path)
            target = load_analysis_target(target_path)
            verify_analysis_target(
                lock,
                target,
                project_root=self.project_root,
            )
            profile = load_locked_header_profile(
                self.project_root / 'configs/header-profile.lock.json'
            )
            if profile.paddle_commit != record.paddle_commit:
                raise RunStateError('固定 profile 与运行 commit 不一致')
            paddle_root = (self.project_root / lock.workspace).resolve()
            bundle = prepare_build_bundle(
                run_directory=self._run_directory(run_id),
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                profile=profile,
            )
            next_state = (
                record.state
                if record.state
                in {
                    RunState.SOURCE_READY,
                    RunState.INPUT_MODEL_READY,
                    RunState.DEPENDENCIES_LISTED,
                    RunState.DEPENDENCIES_SELECTED,
                    RunState.DEPENDENCY_SOURCES_READY,
                }
                else RunState.BUILD_READY
            )
            result = ToolResult(
                tool='run-build-prepare',
                run_id=record.run_id,
                target_id=record.target_id,
                paddle_commit=record.paddle_commit,
                status='ok',
                data=bundle.to_dict(self.project_root),
                next_allowed_tools=next_allowed_tools(next_state),
            )
            return self._record_result(
                record=record,
                result=result,
                next_state=next_state,
            )

    def read_source(self, run_id: str) -> ToolResult:
        with self._lock(run_id):
            record = self._load_unlocked(run_id)
            self._audit_unlocked(record)
            if record.state not in {
                RunState.BUILD_READY,
                RunState.SOURCE_READY,
                RunState.INPUT_MODEL_READY,
                RunState.DEPENDENCIES_LISTED,
                RunState.DEPENDENCIES_SELECTED,
                RunState.DEPENDENCY_SOURCES_READY,
            }:
                raise RunStateError(
                    f'当前状态不能读取入口源码：{record.state.value}'
                )
            lock_path, target_path = self._verified_config_paths(record)
            lock = load_source_lock(lock_path)
            target = load_analysis_target(target_path)
            verify_analysis_target(
                lock,
                target,
                project_root=self.project_root,
            )
            profile = load_locked_header_profile(
                self.project_root / 'configs/header-profile.lock.json'
            )
            build_bundle = load_build_bundle(
                directory=self._run_directory(run_id) / 'build',
                paddle_root=(self.project_root / lock.workspace).resolve(),
                run_id=run_id,
                target=target,
                paddle_commit=record.paddle_commit,
                profile=profile,
            )
            source_bundle = prepare_source_bundle(
                project_root=self.project_root,
                run_directory=self._run_directory(run_id),
                paddle_root=(self.project_root / lock.workspace).resolve(),
                target=target,
                paddle_commit=record.paddle_commit,
                profile=profile,
                build_bundle=build_bundle,
            )
            next_state = (
                record.state
                if record.state
                in {
                    RunState.INPUT_MODEL_READY,
                    RunState.DEPENDENCIES_LISTED,
                    RunState.DEPENDENCIES_SELECTED,
                    RunState.DEPENDENCY_SOURCES_READY,
                }
                else RunState.SOURCE_READY
            )
            result = ToolResult(
                tool='run-source-read',
                run_id=record.run_id,
                target_id=record.target_id,
                paddle_commit=record.paddle_commit,
                status='ok',
                data=source_bundle.to_dict(self.project_root),
                next_allowed_tools=next_allowed_tools(next_state),
            )
            return self._record_result(
                record=record,
                result=result,
                next_state=next_state,
            )

    def describe_inputs(self, run_id: str) -> ToolResult:
        with self._lock(run_id):
            record = self._load_unlocked(run_id)
            self._audit_unlocked(record)
            if record.state not in {
                RunState.SOURCE_READY,
                RunState.INPUT_MODEL_READY,
                RunState.DEPENDENCIES_LISTED,
                RunState.DEPENDENCIES_SELECTED,
                RunState.DEPENDENCY_SOURCES_READY,
            }:
                raise RunStateError(
                    f'当前状态不能描述输入：{record.state.value}'
                )
            _, _, target, paddle_root, source_bundle = self._source_context(
                record
            )
            bundle = prepare_input_bundle(
                project_root=self.project_root,
                run_directory=self._run_directory(run_id),
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                source_bundle=source_bundle,
            )
            next_state = (
                record.state
                if record.state
                in {
                    RunState.DEPENDENCIES_LISTED,
                    RunState.DEPENDENCIES_SELECTED,
                    RunState.DEPENDENCY_SOURCES_READY,
                }
                else RunState.INPUT_MODEL_READY
            )
            result = ToolResult(
                tool='run-input-describe',
                run_id=record.run_id,
                target_id=record.target_id,
                paddle_commit=record.paddle_commit,
                status='ok',
                data=bundle.to_dict(self.project_root),
                next_allowed_tools=next_allowed_tools(next_state),
            )
            return self._record_result(
                record=record,
                result=result,
                next_state=next_state,
            )

    def list_dependencies(self, run_id: str) -> ToolResult:
        with self._lock(run_id):
            record = self._load_unlocked(run_id)
            self._audit_unlocked(record)
            if record.state not in {
                RunState.INPUT_MODEL_READY,
                RunState.DEPENDENCIES_LISTED,
                RunState.DEPENDENCIES_SELECTED,
                RunState.DEPENDENCY_SOURCES_READY,
            }:
                raise RunStateError(
                    f'当前状态不能列出依赖：{record.state.value}'
                )
            _, _, target, paddle_root, source_bundle = self._source_context(
                record
            )
            input_bundle = load_input_bundle(
                project_root=self.project_root,
                directory=self._run_directory(run_id) / 'input-model',
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                source_bundle=source_bundle,
            )
            bundle = prepare_dependency_bundle(
                project_root=self.project_root,
                run_directory=self._run_directory(run_id),
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                source_bundle=source_bundle,
                input_bundle=input_bundle,
            )
            next_state = (
                record.state
                if record.state
                in {
                    RunState.DEPENDENCIES_SELECTED,
                    RunState.DEPENDENCY_SOURCES_READY,
                }
                else RunState.DEPENDENCIES_LISTED
            )
            result = ToolResult(
                tool='run-dependency-list',
                run_id=record.run_id,
                target_id=record.target_id,
                paddle_commit=record.paddle_commit,
                status='ok',
                data=bundle.to_dict(self.project_root),
                next_allowed_tools=next_allowed_tools(next_state),
            )
            return self._record_result(
                record=record,
                result=result,
                next_state=next_state,
            )

    def select_dependencies(
        self,
        run_id: str,
        selection_path: Path,
    ) -> ToolResult:
        with self._lock(run_id):
            record = self._load_unlocked(run_id)
            self._audit_unlocked(record)
            if record.state not in {
                RunState.DEPENDENCIES_LISTED,
                RunState.DEPENDENCIES_SELECTED,
                RunState.DEPENDENCY_SOURCES_READY,
                RunState.DEPENDENCY_MODELS_READY,
            }:
                raise RunStateError(
                    f'当前状态不能提交依赖选择：{record.state.value}'
                )
            if not selection_path.is_absolute():
                selection_path = self.project_root / selection_path
            relative = _project_relative(
                self.project_root,
                selection_path,
                '依赖选择请求',
            )
            try:
                relative.relative_to(Path('.workspace/requests'))
            except ValueError as error:
                raise RunStateError(
                    '依赖选择请求必须位于 .workspace/requests/'
                ) from error
            _, _, target, paddle_root, source_bundle = self._source_context(
                record
            )
            input_bundle = load_input_bundle(
                project_root=self.project_root,
                directory=self._run_directory(run_id) / 'input-model',
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                source_bundle=source_bundle,
            )
            dependency_bundle = load_dependency_bundle(
                project_root=self.project_root,
                directory=self._run_directory(run_id) / 'dependencies',
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                source_bundle=source_bundle,
                input_bundle=input_bundle,
            )
            selection_manifest = (
                self._run_directory(run_id)
                / 'dependency-selection'
                / 'selection-manifest.json'
            )
            dependency_evidence_id = (
                self._selection_dependency_evidence_id(record)
                if selection_manifest.is_file()
                else self._latest_evidence_id(
                    record,
                    tool='run-dependency-list',
                )
            )
            bundle = prepare_dependency_selection(
                project_root=self.project_root,
                run_directory=self._run_directory(run_id),
                request_path=self.project_root / relative,
                target=target,
                paddle_commit=record.paddle_commit,
                dependency_bundle=dependency_bundle,
                dependency_evidence_id=dependency_evidence_id,
            )
            next_state = (
                RunState.DEPENDENCY_MODELS_READY
                if record.state == RunState.DEPENDENCY_MODELS_READY
                or bundle.follow_count == 0
                else RunState.DEPENDENCY_SOURCES_READY
                if record.state == RunState.DEPENDENCY_SOURCES_READY
                else RunState.DEPENDENCIES_SELECTED
            )
            result = ToolResult(
                tool='run-dependency-select',
                run_id=record.run_id,
                target_id=record.target_id,
                paddle_commit=record.paddle_commit,
                status='ok',
                data=bundle.to_dict(self.project_root),
                next_allowed_tools=next_allowed_tools(next_state),
            )
            return self._record_result(
                record=record,
                result=result,
                next_state=next_state,
            )

    def read_dependency_source(
        self,
        run_id: str,
        candidate_id: str,
    ) -> ToolResult:
        with self._lock(run_id):
            record = self._load_unlocked(run_id)
            self._audit_unlocked(record)
            if record.state not in {
                RunState.DEPENDENCIES_SELECTED,
                RunState.DEPENDENCY_SOURCES_READY,
            }:
                raise RunStateError(
                    f'当前状态不能读取依赖源码：{record.state.value}'
                )
            _validate_id(candidate_id, 'candidate_id')
            (
                target,
                paddle_root,
                input_bundle,
                dependency_bundle,
                selection_bundle,
            ) = self._dependency_context(record)
            bundle = prepare_dependency_source_bundle(
                project_root=self.project_root,
                run_directory=self._run_directory(run_id),
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                candidate_id=candidate_id,
                dependency_bundle=dependency_bundle,
                selection_bundle=selection_bundle,
                input_bundle=input_bundle,
            )
            followed = set(followed_candidate_ids(selection_bundle))
            completed = self._completed_evidence_candidate_ids(
                record, tool='run-dependency-source-read'
            ) | {candidate_id}
            next_state = (
                RunState.DEPENDENCY_SOURCES_READY
                if completed == followed
                else RunState.DEPENDENCIES_SELECTED
            )
            result = ToolResult(
                tool='run-dependency-source-read',
                run_id=record.run_id,
                target_id=record.target_id,
                paddle_commit=record.paddle_commit,
                status='ok',
                data=bundle.to_dict(self.project_root),
                next_allowed_tools=next_allowed_tools(next_state),
            )
            return self._record_result(
                record=record,
                result=result,
                next_state=next_state,
            )

    def model_dependency(
        self,
        run_id: str,
        candidate_id: str,
    ) -> ToolResult:
        with self._lock(run_id):
            record = self._load_unlocked(run_id)
            self._audit_unlocked(record)
            if record.state not in {
                RunState.DEPENDENCY_SOURCES_READY,
                RunState.DEPENDENCY_MODELS_READY,
            }:
                raise RunStateError(
                    f'当前状态不能建立依赖模型：{record.state.value}'
                )
            _validate_id(candidate_id, 'candidate_id')
            (
                target,
                paddle_root,
                input_bundle,
                dependency_bundle,
                selection_bundle,
            ) = self._dependency_context(record)
            source_evidence_id, source_data = self._latest_dependency_source(
                record,
                candidate_id=candidate_id,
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
            profile = load_locked_header_profile(
                self.project_root / 'configs/header-profile.lock.json'
            )
            build_bundle = load_build_bundle(
                directory=self._run_directory(run_id) / 'build',
                paddle_root=paddle_root,
                run_id=run_id,
                target=target,
                paddle_commit=record.paddle_commit,
                profile=profile,
            )
            bundle = prepare_dependency_model_bundle(
                project_root=self.project_root,
                run_directory=self._run_directory(run_id),
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                candidate_id=candidate_id,
                source_bundle=source_bundle,
                source_evidence_id=source_evidence_id,
                build_bundle=build_bundle,
                profile=profile,
            )
            followed = set(followed_candidate_ids(selection_bundle))
            completed = self._completed_evidence_candidate_ids(
                record, tool='run-dependency-model'
            ) | {candidate_id}
            next_state = (
                RunState.DEPENDENCY_MODELS_READY
                if completed == followed
                else RunState.DEPENDENCY_SOURCES_READY
            )
            result = ToolResult(
                tool='run-dependency-model',
                run_id=record.run_id,
                target_id=record.target_id,
                paddle_commit=record.paddle_commit,
                status='ok',
                data=bundle.to_dict(self.project_root),
                next_allowed_tools=next_allowed_tools(next_state),
            )
            return self._record_result(
                record=record,
                result=result,
                next_state=next_state,
            )

    def list_model_calls(self, run_id: str) -> ToolResult:
        with self._lock(run_id):
            record = self._load_unlocked(run_id)
            self._audit_unlocked(record)
            if record.state not in {
                RunState.DEPENDENCY_MODELS_READY,
                RunState.MODEL_CALLS_LISTED,
            }:
                raise RunStateError(
                    f'当前状态不能列出模型调用：{record.state.value}'
                )
            _, target_path = self._verified_config_paths(record)
            target = load_analysis_target(target_path)
            model_inputs = self._dependency_model_inputs(record)
            bundle = prepare_model_call_bundle(
                project_root=self.project_root,
                run_directory=self._run_directory(run_id),
                target=target,
                paddle_commit=record.paddle_commit,
                model_inputs=model_inputs,
            )
            next_state = RunState.MODEL_CALLS_LISTED
            result = ToolResult(
                tool='run-model-call-list',
                run_id=record.run_id,
                target_id=record.target_id,
                paddle_commit=record.paddle_commit,
                status='ok',
                data=bundle.to_dict(self.project_root),
                next_allowed_tools=next_allowed_tools(next_state),
            )
            return self._record_result(
                record=record,
                result=result,
                next_state=next_state,
            )

    def select_model_calls(
        self,
        run_id: str,
        selection_path: Path,
    ) -> ToolResult:
        with self._lock(run_id):
            record = self._load_unlocked(run_id)
            self._audit_unlocked(record)
            if record.state not in {
                RunState.MODEL_CALLS_LISTED,
                RunState.MODEL_CALLS_SELECTED,
                RunState.MODEL_CALL_MODELS_READY,
            }:
                raise RunStateError(
                    f'当前状态不能提交模型调用选择：{record.state.value}'
                )
            if not selection_path.is_absolute():
                selection_path = self.project_root / selection_path
            relative = _project_relative(
                self.project_root,
                selection_path,
                '模型调用选择请求',
            )
            try:
                relative.relative_to(Path('.workspace/requests'))
            except ValueError as error:
                raise RunStateError(
                    '模型调用选择请求必须位于 .workspace/requests/'
                ) from error
            target, _, model_call_evidence_id, model_call_bundle = (
                self._model_call_context(record)
            )
            bundle = prepare_model_call_selection(
                project_root=self.project_root,
                run_directory=self._run_directory(run_id),
                request_path=self.project_root / relative,
                target=target,
                paddle_commit=record.paddle_commit,
                model_call_bundle=model_call_bundle,
                model_call_evidence_id=model_call_evidence_id,
            )
            next_state = (
                RunState.MODEL_CALL_MODELS_READY
                if bundle.follow_count == 0
                else RunState.MODEL_CALLS_SELECTED
            )
            result = ToolResult(
                tool='run-model-call-select',
                run_id=record.run_id,
                target_id=record.target_id,
                paddle_commit=record.paddle_commit,
                status='ok',
                data=bundle.to_dict(self.project_root),
                next_allowed_tools=next_allowed_tools(next_state),
            )
            return self._record_result(
                record=record,
                result=result,
                next_state=next_state,
            )

    def read_model_call_source(
        self,
        run_id: str,
        candidate_id: str,
    ) -> ToolResult:
        with self._lock(run_id):
            record = self._load_unlocked(run_id)
            self._audit_unlocked(record)
            if record.state not in {
                RunState.MODEL_CALLS_SELECTED,
                RunState.MODEL_CALL_SOURCES_READY,
            }:
                raise RunStateError(
                    f'当前状态不能读取模型调用源码：{record.state.value}'
                )
            (
                target,
                paddle_root,
                model_call_bundle,
                selection_bundle,
            ) = self._model_call_source_context(record)
            followed = set(followed_model_call_ids(selection_bundle))
            if candidate_id not in followed:
                raise RunStateError(
                    f'只能读取已选择跟进的模型调用：{candidate_id}'
                )
            bundle = prepare_model_call_source_bundle(
                project_root=self.project_root,
                run_directory=self._run_directory(run_id),
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                candidate_id=candidate_id,
                model_call_bundle=model_call_bundle,
                selection_bundle=selection_bundle,
            )
            completed = self._completed_evidence_candidate_ids(
                record, tool='run-model-call-source-read'
            ) | {candidate_id}
            next_state = (
                RunState.MODEL_CALL_SOURCES_READY
                if completed == followed
                else RunState.MODEL_CALLS_SELECTED
            )
            result = ToolResult(
                tool='run-model-call-source-read',
                run_id=record.run_id,
                target_id=record.target_id,
                paddle_commit=record.paddle_commit,
                status='ok',
                data=bundle.to_dict(self.project_root),
                next_allowed_tools=next_allowed_tools(next_state),
            )
            return self._record_result(
                record=record,
                result=result,
                next_state=next_state,
            )

    def model_call_model(
        self,
        run_id: str,
        candidate_id: str,
    ) -> ToolResult:
        with self._lock(run_id):
            record = self._load_unlocked(run_id)
            self._audit_unlocked(record)
            if record.state not in {
                RunState.MODEL_CALL_SOURCES_READY,
                RunState.MODEL_CALL_MODELS_READY,
            }:
                raise RunStateError(
                    f'当前状态不能建立模型调用模型：{record.state.value}'
                )
            (
                target,
                paddle_root,
                model_call_bundle,
                selection_bundle,
            ) = self._model_call_source_context(record)
            followed = set(followed_model_call_ids(selection_bundle))
            if candidate_id not in followed:
                raise RunStateError(
                    f'只能建立已选择跟进的模型调用：{candidate_id}'
                )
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
                run_directory=self._run_directory(run_id),
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                candidate_id=candidate_id,
                model_call_bundle=model_call_bundle,
                selection_bundle=selection_bundle,
            )
            profile = load_locked_header_profile(
                self.project_root / 'configs/header-profile.lock.json'
            )
            build_bundle = load_build_bundle(
                directory=self._run_directory(run_id) / 'build',
                paddle_root=paddle_root,
                run_id=run_id,
                target=target,
                paddle_commit=record.paddle_commit,
                profile=profile,
            )
            bundle = prepare_model_call_model_bundle(
                project_root=self.project_root,
                run_directory=self._run_directory(run_id),
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                candidate_id=candidate_id,
                source_bundle=source_bundle,
                source_evidence_id=source_evidence_id,
                build_bundle=build_bundle,
                profile=profile,
            )
            completed = self._completed_evidence_candidate_ids(
                record, tool='run-model-call-model'
            ) | {candidate_id}
            next_state = (
                RunState.MODEL_CALL_MODELS_READY
                if completed == followed
                else RunState.MODEL_CALL_SOURCES_READY
            )
            result = ToolResult(
                tool='run-model-call-model',
                run_id=record.run_id,
                target_id=record.target_id,
                paddle_commit=record.paddle_commit,
                status='ok',
                data=bundle.to_dict(self.project_root),
                next_allowed_tools=next_allowed_tools(next_state),
            )
            return self._record_result(
                record=record,
                result=result,
                next_state=next_state,
            )

    def compose_boundary(self, run_id: str) -> ToolResult:
        with self._lock(run_id):
            record = self._load_unlocked(run_id)
            self._audit_unlocked(record)
            if record.state not in {
                RunState.MODEL_CALL_MODELS_READY,
                RunState.IR_READY,
            }:
                raise RunStateError(
                    f'当前状态不能建立统一边界资料：{record.state.value}'
                )
            context = self._boundary_bundle_context(record)
            _, _, source_target, _, source_bundle = self._source_context(record)
            semantic_artifact = prepare_semantic_artifact(
                project_root=self.project_root,
                ast=source_bundle.directory / 'ast.json',
                entry=source_target.entry,
                entry_type=source_target.entry_type,
                target_dtype=source_target.dtype,
                contract_records=contract_records_for_source(source_bundle),
            )
            bundle = prepare_boundary_bundle(
                project_root=self.project_root,
                run_directory=self._run_directory(run_id),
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
            next_state = RunState.IR_READY
            result = ToolResult(
                tool='run-boundary-compose',
                run_id=record.run_id,
                target_id=record.target_id,
                paddle_commit=record.paddle_commit,
                status='ok',
                data=bundle.to_dict(self.project_root),
                next_allowed_tools=next_allowed_tools(next_state),
            )
            return self._record_result(
                record=record,
                result=result,
                next_state=next_state,
            )

    def build_boundary_conditions(self, run_id: str) -> ToolResult:
        with self._lock(run_id):
            record = self._load_unlocked(run_id)
            self._audit_unlocked(record)
            if record.state not in {
                RunState.IR_READY,
                RunState.BOUNDARY_CONDITIONS_READY,
            }:
                raise RunStateError(
                    f'当前状态不能建立边界条件资料：{record.state.value}'
                )
            context = self._boundary_bundle_context(record)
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
                directory=self._run_directory(run_id) / 'boundary-model',
                run_directory=self._run_directory(run_id),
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
            _, _, target, paddle_root, source_bundle = self._source_context(
                record
            )
            bundle = prepare_boundary_condition_bundle(
                project_root=self.project_root,
                run_directory=self._run_directory(run_id),
                paddle_root=paddle_root,
                target=target,
                paddle_commit=record.paddle_commit,
                boundary_bundle=boundary,
                boundary_evidence_id=boundary_evidence_id,
                source_bundle=source_bundle,
                dependency_models=context[5],
                model_call_models=context[8],
            )
            next_state = RunState.BOUNDARY_CONDITIONS_READY
            result = ToolResult(
                tool='run-boundary-condition-build',
                run_id=record.run_id,
                target_id=record.target_id,
                paddle_commit=record.paddle_commit,
                status='ok',
                data=bundle.to_dict(self.project_root),
                next_allowed_tools=next_allowed_tools(next_state),
            )
            return self._record_result(
                record=record,
                result=result,
                next_state=next_state,
            )

    def check_paths(self, run_id: str) -> ToolResult:
        with self._lock(run_id):
            record = self._load_unlocked(run_id)
            self._audit_unlocked(record)
            if record.state not in {
                RunState.BOUNDARY_CONDITIONS_READY,
                RunState.PATHS_CHECKED,
            }:
                raise RunStateError(
                    f'当前状态不能检查路径：{record.state.value}'
                )
            target, boundary_conditions = self._boundary_condition_context(
                record
            )
            boundary_condition_evidence_id = self._latest_evidence_id(
                record, tool='run-boundary-condition-build'
            )
            bundle = prepare_path_bundle(
                project_root=self.project_root,
                run_directory=self._run_directory(run_id),
                target=target,
                paddle_commit=record.paddle_commit,
                boundary_condition_bundle=boundary_conditions,
                boundary_condition_evidence_id=(boundary_condition_evidence_id),
            )
            _, _, source_target, _, source_bundle = self._source_context(record)
            generic = prepare_generic_paths(
                project_root=self.project_root,
                source_bundle=source_bundle,
                entry=source_target.entry,
                entry_type=source_target.entry_type,
                target_dtype=source_target.dtype,
            )
            data = bundle.to_dict(self.project_root)
            data['generic_artifacts'] = generic.to_dict(self.project_root)
            next_state = RunState.PATHS_CHECKED
            result = ToolResult(
                tool='run-path-check',
                run_id=record.run_id,
                target_id=record.target_id,
                paddle_commit=record.paddle_commit,
                status='ok',
                data=data,
                next_allowed_tools=next_allowed_tools(next_state),
            )
            return self._record_result(
                record=record,
                result=result,
                next_state=next_state,
            )

    def classify_paths(self, run_id: str) -> ToolResult:
        with self._lock(run_id):
            record = self._load_unlocked(run_id)
            self._audit_unlocked(record)
            if record.state not in {
                RunState.PATHS_CHECKED,
                RunState.CLASSIFIED,
            }:
                raise RunStateError(
                    f'当前状态不能执行分类：{record.state.value}'
                )
            target, paths = self._path_context(record)
            path_evidence_id = self._latest_evidence_id(
                record, tool='run-path-check'
            )
            bundle = prepare_classification_bundle(
                project_root=self.project_root,
                run_directory=self._run_directory(run_id),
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
            data = bundle.to_dict(self.project_root)
            data['generic_artifacts'] = generic.to_dict(self.project_root)
            next_state = RunState.CLASSIFIED
            result = ToolResult(
                tool='run-classify',
                run_id=record.run_id,
                target_id=record.target_id,
                paddle_commit=record.paddle_commit,
                status='ok',
                data=data,
                next_allowed_tools=next_allowed_tools(next_state),
            )
            return self._record_result(
                record=record,
                result=result,
                next_state=next_state,
            )

    def build_report(self, run_id: str) -> ToolResult:
        with self._lock(run_id):
            record = self._load_unlocked(run_id)
            self._audit_unlocked(record)
            if record.state not in {RunState.CLASSIFIED, RunState.REPORTED}:
                raise RunStateError('run-report-build 只接受 CLASSIFIED 运行')
            evidence_by_id = self._audit_evidence(record)
            target, path_bundle = self._path_context(record, evidence_by_id)
            path_evidence_id = self._latest_evidence_id(
                record, tool='run-path-check'
            )
            classification_evidence_id = self._latest_evidence_id(
                record, tool='run-classify'
            )
            classification = load_classification_bundle(
                project_root=self.project_root,
                directory=self._run_directory(run_id) / 'classification',
                run_directory=self._run_directory(run_id),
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
            bundle = prepare_report_bundle(
                project_root=self.project_root,
                run_directory=self._run_directory(run_id),
                target=target,
                paddle_commit=record.paddle_commit,
                classification=classification,
                classification_evidence_id=classification_evidence_id,
                generic_report=generic.report,
            )
            data = bundle.to_dict(self.project_root)
            data['generic_artifacts'] = generic.to_dict(self.project_root)
            next_state = RunState.REPORTED
            result = ToolResult(
                tool='run-report-build',
                run_id=run_id,
                target_id=record.target_id,
                paddle_commit=record.paddle_commit,
                status='ok',
                data=data,
                diagnostics=(),
                next_allowed_tools=next_allowed_tools(next_state),
            )
            return self._record_result(
                record=record,
                result=result,
                next_state=next_state,
            )
