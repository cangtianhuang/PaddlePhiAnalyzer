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

from ..frontend.workspace import AnalysisTarget
from ..modeling.dependency_bundle import DependencyBundle
from ..modeling.dependency_selection import DependencySelectionBundle
from ..modeling.input_bundle import InputBundle
from ..modeling.model_call_bundle import ModelCallBundle
from ..modeling.model_call_selection import ModelCallSelectionBundle
from ..modeling.semantic_artifact import SemanticArtifactBundle
from .call_binding import bind_argument_type_sets

BOUNDARY_BUNDLE_SCHEMA_VERSION = 1
_RECORD = Path('boundary-model.json')
_MANIFEST = Path('boundary-manifest.json')
_SHA256 = re.compile(r'^[0-9a-f]{64}$')
_CANDIDATE_ID = re.compile(r'^(dep|mcall)-[0-9a-f]{16}$')
_MANIFEST_FIELDS = {
    'schema_version',
    'run_id',
    'target_id',
    'paddle_commit',
    'input_evidence_id',
    'input_manifest_sha256',
    'dependency_manifest_sha256',
    'dependency_selection_manifest_sha256',
    'model_call_manifest_sha256',
    'model_call_selection_manifest_sha256',
    'dependency_models',
    'model_call_models',
    'record',
}
_MODEL_INPUT_FIELDS = {
    'candidate_id',
    'evidence_id',
    'manifest_sha256',
    'record_sha256',
}
_RECORD_SUMMARY_FIELDS = {
    'path',
    'sha256',
    'readiness',
    'scope_count',
    'edge_count',
    'step_count',
    'gap_count',
}


class BoundaryBundleError(ValueError):
    pass


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise BoundaryBundleError(f'无法读取边界资料文件：{path}') from error


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(',', ':'), sort_keys=True
    ).encode()


def _stable_id(prefix: str, value: object) -> str:
    return prefix + hashlib.sha256(_canonical_json(value)).hexdigest()[:16]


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
        raise BoundaryBundleError(f'无法读取{label}：{path}') from error
    if not isinstance(payload, dict):
        raise BoundaryBundleError(f'{label}根节点必须是对象')
    return payload


def _required_list(
    payload: dict[str, Any], field: str, label: str
) -> list[Any]:
    value = payload.get(field)
    if not isinstance(value, list):
        raise BoundaryBundleError(f'{label}缺少数组字段 {field}')
    return value


def _indexed(
    values: list[Any],
    *,
    field: str,
    label: str,
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for value in values:
        if not isinstance(value, dict):
            raise BoundaryBundleError(f'{label}包含非对象条目')
        key = value.get(field)
        if not isinstance(key, str) or not key:
            raise BoundaryBundleError(f'{label}条目缺少 {field}')
        if key in result:
            raise BoundaryBundleError(f'{label}包含重复编号：{key}')
        result[key] = value
    return result


@dataclass(frozen=True)
class BoundaryModelInput:
    candidate_id: str
    evidence_id: str
    directory: Path
    manifest_sha256: str
    record_sha256: str

    def identity(self) -> dict[str, str]:
        return {
            'candidate_id': self.candidate_id,
            'evidence_id': self.evidence_id,
            'manifest_sha256': self.manifest_sha256,
            'record_sha256': self.record_sha256,
        }


def _model_record(
    model: BoundaryModelInput, *, category: str
) -> dict[str, Any]:
    expected_prefix = 'dep-' if category == 'dependency' else 'mcall-'
    if _CANDIDATE_ID.fullmatch(
        model.candidate_id
    ) is None or not model.candidate_id.startswith(expected_prefix):
        raise BoundaryBundleError(f'{category} 模型候选编号无效')
    for value, label in (
        (model.evidence_id, '证据编号'),
        (model.manifest_sha256, 'manifest 哈希'),
        (model.record_sha256, '记录哈希'),
    ):
        if _SHA256.fullmatch(value) is None:
            raise BoundaryBundleError(f'{category} 模型{label}无效')
    manifest_name = (
        'dependency-model-manifest.json'
        if category == 'dependency'
        else 'model-call-model-manifest.json'
    )
    record_name = (
        'dependency-model.json'
        if category == 'dependency'
        else 'model-call-model.json'
    )
    if _sha256(model.directory / manifest_name) != model.manifest_sha256:
        raise BoundaryBundleError(f'{category} 模型 manifest 发生变化')
    if _sha256(model.directory / record_name) != model.record_sha256:
        raise BoundaryBundleError(f'{category} 模型记录发生变化')
    record = _read_json(model.directory / record_name, f'{category} 模型记录')
    candidate = record.get('candidate')
    if (
        not isinstance(candidate, dict)
        or candidate.get('candidate_id') != model.candidate_id
    ):
        raise BoundaryBundleError(f'{category} 模型候选身份不一致')
    return record


def _decision_map(path: Path, label: str) -> dict[str, dict[str, Any]]:
    payload = _read_json(path, label)
    decisions = _indexed(
        _required_list(payload, 'decisions', label),
        field='candidate_id',
        label=label,
    )
    return decisions


def _step(
    kind: str, scope_id: str, payload: dict[str, object]
) -> dict[str, object]:
    identity = {'kind': kind, 'scope_id': scope_id, **payload}
    return {'step_id': _stable_id('step-', identity), **identity}


def _gap(
    *,
    scope_id: str,
    code: str,
    message: str,
    evidence_id: str,
) -> dict[str, str]:
    payload = {
        'scope_id': scope_id,
        'code': code,
        'message': message,
        'evidence_id': evidence_id,
    }
    return {'gap_id': _stable_id('gap-', payload), **payload}


def _function_summary(function: dict[str, Any]) -> dict[str, object]:
    return {
        'model_id': function.get('model_id'),
        'function': function.get('function'),
        'signature': function.get('signature'),
        'location': function.get('location'),
        'parameter_count': len(function.get('parameters', [])),
        'branch_count': len(function.get('branches', [])),
        'return_count': len(function.get('returns', [])),
        'direct_call_count': len(function.get('direct_calls', [])),
    }


def _model_scope(
    *,
    category: str,
    candidate: dict[str, Any],
    decision: dict[str, Any],
    model_input: BoundaryModelInput,
    record: dict[str, Any],
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, str]]]:
    candidate_id = model_input.candidate_id
    functions = _required_list(record, 'functions', f'{category} 模型')
    steps: list[dict[str, object]] = []
    gaps: list[dict[str, str]] = []
    for function in functions:
        if not isinstance(function, dict):
            raise BoundaryBundleError(f'{category} 模型函数条目无效')
        model_id = str(function.get('model_id'))
        for branch in function.get('branches', []):
            if isinstance(branch, dict):
                steps.append(
                    _step(
                        'branch',
                        candidate_id,
                        {'model_id': model_id, 'detail': branch},
                    )
                )
        for result in function.get('returns', []):
            if isinstance(result, dict):
                steps.append(
                    _step(
                        'return',
                        candidate_id,
                        {'model_id': model_id, 'detail': result},
                    )
                )
        for access in function.get('parameter_access', []):
            if isinstance(access, dict):
                steps.append(
                    _step(
                        'parameter_access',
                        candidate_id,
                        {
                            'model_id': model_id,
                            'detail': access,
                            'location': function.get('location'),
                        },
                    )
                )
    for item in _required_list(record, 'gaps', f'{category} 模型'):
        if not isinstance(item, dict):
            raise BoundaryBundleError(f'{category} 模型缺口条目无效')
        gaps.append(
            _gap(
                scope_id=candidate_id,
                code=str(item.get('code', f'{category}-model-gap')),
                message=str(item.get('message', '模型包含未说明的缺口。')),
                evidence_id=model_input.evidence_id,
            )
        )
    new_calls = record.get('new_dependency_candidates')
    if not isinstance(new_calls, list):
        raise BoundaryBundleError(f'{category} 模型缺少新调用记录')
    scope = {
        'scope_id': candidate_id,
        'kind': category,
        'function': candidate.get('function'),
        'resolution': record.get('resolution'),
        'selection_reason': decision.get('reason'),
        'evidence_id': model_input.evidence_id,
        'functions': [
            _function_summary(item)
            for item in functions
            if isinstance(item, dict)
        ],
        'new_call_count': len(new_calls),
    }
    argument_type_sets = candidate.get('argument_type_sets')
    if argument_type_sets is not None:
        bindings = bind_argument_type_sets(
            argument_type_sets,
            [item for item in functions if isinstance(item, dict)],
            source_template_parameters=tuple(
                value
                for value in candidate.get('source_template_parameters', [])
                if isinstance(value, str) and value
            ),
        )
        scope['argument_bindings'] = bindings
        for binding in bindings:
            if binding.get('status') != 'bound':
                gaps.append(
                    _gap(
                        scope_id=candidate_id,
                        code='call-argument-binding-incomplete',
                        message=str(
                            binding.get(
                                'reason', '调用实参与函数模型参数未完整对应。'
                            )
                        ),
                        evidence_id=model_input.evidence_id,
                    )
                )
    return scope, steps, gaps


def _argument_binding_complete(scope: dict[str, object]) -> bool:
    bindings = scope.get('argument_bindings')
    return bool(bindings) and all(
        isinstance(item, dict) and item.get('status') == 'bound'
        for item in bindings
    )


def _compose_record(
    *,
    project_root: Path,
    run_directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    input_bundle: InputBundle,
    input_evidence_id: str,
    dependency_bundle: DependencyBundle,
    dependency_selection: DependencySelectionBundle,
    dependency_models: tuple[BoundaryModelInput, ...],
    model_call_bundle: ModelCallBundle,
    model_call_selection: ModelCallSelectionBundle,
    model_call_models: tuple[BoundaryModelInput, ...],
    semantic_artifact: SemanticArtifactBundle | None = None,
) -> dict[str, object]:
    input_model = _read_json(
        input_bundle.directory / 'input-model.json', '输入描述'
    )
    dependency_candidates = _indexed(
        _required_list(
            _read_json(
                dependency_bundle.directory / 'dependency-candidates.json',
                '依赖候选',
            ),
            'candidates',
            '依赖候选',
        ),
        field='candidate_id',
        label='依赖候选',
    )
    dependency_decisions = _decision_map(
        dependency_selection.directory / 'dependency-selection.json',
        '依赖选择',
    )
    model_call_candidates = _indexed(
        _required_list(
            _read_json(
                model_call_bundle.directory / 'model-call-candidates.json',
                '模型调用候选',
            ),
            'candidates',
            '模型调用候选',
        ),
        field='candidate_id',
        label='模型调用候选',
    )
    model_call_decisions = _decision_map(
        model_call_selection.directory / 'model-call-selection.json',
        '模型调用选择',
    )
    followed_dependencies = {
        key
        for key, value in dependency_decisions.items()
        if value.get('decision') == 'follow'
    }
    followed_model_calls = {
        key
        for key, value in model_call_decisions.items()
        if value.get('decision') == 'follow'
    }
    dependency_inputs = {item.candidate_id: item for item in dependency_models}
    model_call_inputs = {item.candidate_id: item for item in model_call_models}
    if set(dependency_inputs) != followed_dependencies:
        raise BoundaryBundleError('统一资料没有覆盖全部已选首轮依赖')
    if set(model_call_inputs) != followed_model_calls:
        raise BoundaryBundleError('统一资料没有覆盖全部已选模型调用')

    parameters = _required_list(input_model, 'parameters', '输入描述')
    unresolved = _required_list(
        input_model, 'unresolved_conditions', '输入描述'
    )
    scopes: list[dict[str, object]] = [
        {
            'scope_id': 'entry',
            'kind': 'entry',
            'function': target.entry,
            'resolution': 'described_with_gaps' if unresolved else 'described',
            'selection_reason': None,
            'evidence_id': input_evidence_id,
            'functions': [],
            'new_call_count': len(followed_dependencies),
        }
    ]
    steps: list[dict[str, object]] = []
    gaps: list[dict[str, str]] = []
    for parameter in parameters:
        if not isinstance(parameter, dict):
            raise BoundaryBundleError('输入参数条目无效')
        for condition in parameter.get('conditions', []):
            if isinstance(condition, dict):
                steps.append(
                    _step(
                        'input_condition',
                        'entry',
                        {
                            'parameter_id': parameter.get('parameter_id'),
                            'parameter_name': parameter.get('name'),
                            'detail': condition,
                        },
                    )
                )
    for item in unresolved:
        if not isinstance(item, dict):
            raise BoundaryBundleError('输入未确认项无效')
        gaps.append(
            _gap(
                scope_id='entry',
                code='input-condition-unresolved',
                message=f'{item.get("parameter_id")}: {item.get("reason")}',
                evidence_id=input_evidence_id,
            )
        )

    edges: list[dict[str, object]] = []
    for candidate_id in sorted(followed_dependencies):
        candidate = dependency_candidates[candidate_id]
        decision = dependency_decisions[candidate_id]
        model_input = dependency_inputs[candidate_id]
        record = _model_record(model_input, category='dependency')
        scope, model_steps, model_gaps = _model_scope(
            category='dependency',
            candidate=candidate,
            decision=decision,
            model_input=model_input,
            record=record,
        )
        scopes.append(scope)
        steps.extend(model_steps)
        gaps.extend(model_gaps)
        edge = {
            'caller_scope_id': 'entry',
            'callee_scope_id': candidate_id,
            'function': candidate.get('function'),
            'locations': candidate.get('sites', []),
            'related_entry_parameters': candidate.get('parameter_names', []),
            'argument_binding': (
                'bound' if _argument_binding_complete(scope) else 'unknown'
            ),
        }
        edges.append({'edge_id': _stable_id('edge-', edge), **edge})
        if not _argument_binding_complete(scope):
            gaps.append(
                _gap(
                    scope_id=candidate_id,
                    code='call-argument-binding-incomplete',
                    message=(
                        '入口调用只确认了涉及哪些入口参数，尚未逐个对应到被调函数参数。'
                    ),
                    evidence_id=model_input.evidence_id,
                )
            )

    dependency_scope_ids = {item['scope_id'] for item in scopes}
    for candidate_id in sorted(followed_model_calls):
        candidate = model_call_candidates[candidate_id]
        parent_id = candidate.get('parent_candidate_id')
        if parent_id not in dependency_scope_ids:
            raise BoundaryBundleError('模型调用指向未纳入统一资料的父依赖')
        decision = model_call_decisions[candidate_id]
        model_input = model_call_inputs[candidate_id]
        record = _model_record(model_input, category='model_call')
        scope, model_steps, model_gaps = _model_scope(
            category='model_call',
            candidate=candidate,
            decision=decision,
            model_input=model_input,
            record=record,
        )
        scopes.append(scope)
        steps.extend(model_steps)
        gaps.extend(model_gaps)
        edge = {
            'caller_scope_id': parent_id,
            'callee_scope_id': candidate_id,
            'function': candidate.get('function'),
            'locations': candidate.get('locations', []),
            'related_entry_parameters': [],
            'argument_binding': (
                'bound' if _argument_binding_complete(scope) else 'unknown'
            ),
        }
        edges.append({'edge_id': _stable_id('edge-', edge), **edge})
        if not _argument_binding_complete(scope):
            gaps.append(
                _gap(
                    scope_id=candidate_id,
                    code='call-argument-binding-incomplete',
                    message='父函数调用尚未逐个对应到该函数参数。',
                    evidence_id=model_input.evidence_id,
                )
            )

    scopes.sort(
        key=lambda item: (item['scope_id'] != 'entry', str(item['scope_id']))
    )
    edges.sort(key=lambda item: str(item['edge_id']))
    steps.sort(key=lambda item: str(item['step_id']))
    gaps = list({item['gap_id']: item for item in gaps}.values())
    gaps.sort(key=lambda item: item['gap_id'])
    result = {
        'schema_version': BOUNDARY_BUNDLE_SCHEMA_VERSION,
        'run_id': run_directory.name,
        'target_id': target.target_id,
        'paddle_commit': paddle_commit,
        'entry': target.entry,
        'readiness': 'with_gaps' if gaps else 'complete',
        'parameters': parameters,
        'scopes': scopes,
        'edges': edges,
        'steps': steps,
        'gaps': gaps,
        'classification': None,
    }
    if semantic_artifact is not None:
        result['semantic_artifact'] = semantic_artifact.to_dict(project_root)
    return result


@dataclass(frozen=True)
class BoundaryBundle:
    directory: Path
    manifest: Path
    manifest_sha256: str
    record_sha256: str
    readiness: str
    scope_count: int
    edge_count: int
    step_count: int
    gap_count: int
    semantic_artifact: SemanticArtifactBundle | None = None

    def to_dict(self, project_root: Path) -> dict[str, object]:
        result = {
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'record_sha256': self.record_sha256,
            'readiness': self.readiness,
            'scope_count': self.scope_count,
            'edge_count': self.edge_count,
            'step_count': self.step_count,
            'gap_count': self.gap_count,
        }
        if self.semantic_artifact is not None:
            result['semantic_artifact'] = self.semantic_artifact.to_dict(
                project_root
            )
        return result


def prepare_boundary_bundle(
    *,
    project_root: Path,
    run_directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    input_bundle: InputBundle,
    input_evidence_id: str,
    dependency_bundle: DependencyBundle,
    dependency_selection: DependencySelectionBundle,
    dependency_models: tuple[BoundaryModelInput, ...],
    model_call_bundle: ModelCallBundle,
    model_call_selection: ModelCallSelectionBundle,
    model_call_models: tuple[BoundaryModelInput, ...],
    semantic_artifact: SemanticArtifactBundle | None = None,
) -> BoundaryBundle:
    directory = run_directory / 'boundary-model'
    if directory.exists():
        return load_boundary_bundle(
            project_root=project_root,
            directory=directory,
            run_directory=run_directory,
            target=target,
            paddle_commit=paddle_commit,
            input_bundle=input_bundle,
            input_evidence_id=input_evidence_id,
            dependency_bundle=dependency_bundle,
            dependency_selection=dependency_selection,
            dependency_models=dependency_models,
            model_call_bundle=model_call_bundle,
            model_call_selection=model_call_selection,
            model_call_models=model_call_models,
            semantic_artifact=semantic_artifact,
        )
    record = _compose_record(
        project_root=project_root,
        run_directory=run_directory,
        target=target,
        paddle_commit=paddle_commit,
        input_bundle=input_bundle,
        input_evidence_id=input_evidence_id,
        dependency_bundle=dependency_bundle,
        dependency_selection=dependency_selection,
        dependency_models=dependency_models,
        model_call_bundle=model_call_bundle,
        model_call_selection=model_call_selection,
        model_call_models=model_call_models,
        semantic_artifact=semantic_artifact,
    )
    temporary = Path(
        tempfile.mkdtemp(prefix='.boundary-model.', dir=run_directory)
    )
    try:
        record_path = temporary / _RECORD
        _write_json(record_path, record)
        scopes = record['scopes']
        edges = record['edges']
        steps = record['steps']
        gaps = record['gaps']
        assert all(
            isinstance(item, list) for item in (scopes, edges, steps, gaps)
        )
        manifest = {
            'schema_version': BOUNDARY_BUNDLE_SCHEMA_VERSION,
            'run_id': run_directory.name,
            'target_id': target.target_id,
            'paddle_commit': paddle_commit,
            'input_evidence_id': input_evidence_id,
            'input_manifest_sha256': input_bundle.manifest_sha256,
            'dependency_manifest_sha256': dependency_bundle.manifest_sha256,
            'dependency_selection_manifest_sha256': dependency_selection.manifest_sha256,
            'model_call_manifest_sha256': model_call_bundle.manifest_sha256,
            'model_call_selection_manifest_sha256': model_call_selection.manifest_sha256,
            'dependency_models': [
                item.identity() for item in dependency_models
            ],
            'model_call_models': [
                item.identity() for item in model_call_models
            ],
            'record': {
                'path': _RECORD.as_posix(),
                'sha256': _sha256(record_path),
                'readiness': record['readiness'],
                'scope_count': len(scopes),
                'edge_count': len(edges),
                'step_count': len(steps),
                'gap_count': len(gaps),
            },
        }
        _write_json(temporary / _MANIFEST, manifest)
        temporary.rename(directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return load_boundary_bundle(
        project_root=project_root,
        directory=directory,
        run_directory=run_directory,
        target=target,
        paddle_commit=paddle_commit,
        input_bundle=input_bundle,
        input_evidence_id=input_evidence_id,
        dependency_bundle=dependency_bundle,
        dependency_selection=dependency_selection,
        dependency_models=dependency_models,
        model_call_bundle=model_call_bundle,
        model_call_selection=model_call_selection,
        model_call_models=model_call_models,
        semantic_artifact=semantic_artifact,
    )


def load_boundary_bundle(
    *,
    project_root: Path,
    directory: Path,
    run_directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    input_bundle: InputBundle,
    input_evidence_id: str,
    dependency_bundle: DependencyBundle,
    dependency_selection: DependencySelectionBundle,
    dependency_models: tuple[BoundaryModelInput, ...],
    model_call_bundle: ModelCallBundle,
    model_call_selection: ModelCallSelectionBundle,
    model_call_models: tuple[BoundaryModelInput, ...],
    semantic_artifact: SemanticArtifactBundle | None = None,
) -> BoundaryBundle:
    manifest_path = directory / _MANIFEST
    record_path = directory / _RECORD
    manifest = _read_json(manifest_path, '统一边界 manifest')
    record = _read_json(record_path, '统一边界记录')
    if set(manifest) != _MANIFEST_FIELDS or manifest.get('schema_version') != 1:
        raise BoundaryBundleError('统一边界 manifest 字段或版本无效')
    expected = (
        ('run_id', run_directory.name),
        ('target_id', target.target_id),
        ('paddle_commit', paddle_commit),
        ('input_evidence_id', input_evidence_id),
        ('input_manifest_sha256', input_bundle.manifest_sha256),
        ('dependency_manifest_sha256', dependency_bundle.manifest_sha256),
        (
            'dependency_selection_manifest_sha256',
            dependency_selection.manifest_sha256,
        ),
        ('model_call_manifest_sha256', model_call_bundle.manifest_sha256),
        (
            'model_call_selection_manifest_sha256',
            model_call_selection.manifest_sha256,
        ),
        ('dependency_models', [item.identity() for item in dependency_models]),
        ('model_call_models', [item.identity() for item in model_call_models]),
    )
    for field, value in expected:
        if manifest.get(field) != value:
            raise BoundaryBundleError(f'统一边界 manifest 的 {field} 不一致')
    summary = manifest.get('record')
    if not isinstance(summary, dict) or set(summary) != _RECORD_SUMMARY_FIELDS:
        raise BoundaryBundleError('统一边界记录摘要无效')
    if summary.get('path') != _RECORD.as_posix():
        raise BoundaryBundleError('统一边界记录路径无效')
    if _sha256(record_path) != summary.get('sha256'):
        raise BoundaryBundleError('统一边界记录发生变化')
    recomposed = _compose_record(
        project_root=project_root,
        run_directory=run_directory,
        target=target,
        paddle_commit=paddle_commit,
        input_bundle=input_bundle,
        input_evidence_id=input_evidence_id,
        dependency_bundle=dependency_bundle,
        dependency_selection=dependency_selection,
        dependency_models=dependency_models,
        model_call_bundle=model_call_bundle,
        model_call_selection=model_call_selection,
        model_call_models=model_call_models,
        semantic_artifact=semantic_artifact,
    )
    if record != recomposed:
        raise BoundaryBundleError('统一边界记录与上游资料不一致')
    semantic_record = record.get('semantic_artifact')
    if semantic_artifact is None and semantic_record is not None:
        raise BoundaryBundleError('统一边界记录需要语义 artifact 输入')
    if (
        semantic_artifact is not None
        and semantic_record != semantic_artifact.to_dict(project_root)
    ):
        raise BoundaryBundleError('统一边界记录的语义 artifact 不一致')
    counts = {
        'scope_count': len(_required_list(record, 'scopes', '统一边界记录')),
        'edge_count': len(_required_list(record, 'edges', '统一边界记录')),
        'step_count': len(_required_list(record, 'steps', '统一边界记录')),
        'gap_count': len(_required_list(record, 'gaps', '统一边界记录')),
    }
    for field, value in counts.items():
        if summary.get(field) != value:
            raise BoundaryBundleError(f'统一边界摘要的 {field} 不一致')
    readiness = record.get('readiness')
    if (
        readiness not in {'complete', 'with_gaps'}
        or summary.get('readiness') != readiness
    ):
        raise BoundaryBundleError('统一边界完整度无效')
    try:
        directory.relative_to(project_root)
    except ValueError as error:
        raise BoundaryBundleError('统一边界目录不在项目内') from error
    return BoundaryBundle(
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        record_sha256=_sha256(record_path),
        readiness=readiness,
        semantic_artifact=semantic_artifact,
        **counts,
    )
