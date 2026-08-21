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

from ..frontend.source_bundle import SourceBundle
from ..frontend.workspace import AnalysisTarget
from .boundary_bundle import BoundaryBundle, BoundaryModelInput
from .call_binding import bind_call_parameters, locate_calls

BOUNDARY_CONDITION_SCHEMA_VERSION = 1
_RECORD = Path('boundary-conditions.json')
_MANIFEST = Path('boundary-conditions-manifest.json')
_SHA256 = re.compile(r'^[0-9a-f]{64}$')
_MANIFEST_FIELDS = {
    'schema_version',
    'run_id',
    'target_id',
    'paddle_commit',
    'boundary_evidence_id',
    'boundary_manifest_sha256',
    'boundary_record_sha256',
    'source_manifest_sha256',
    'source_ast_sha256',
    'ast_inputs',
    'record',
}
_AST_INPUT_FIELDS = {
    'category',
    'scope_id',
    'evidence_id',
    'path',
    'sha256',
}
_SUMMARY_FIELDS = {
    'path',
    'sha256',
    'readiness',
    'edge_count',
    'call_site_count',
    'bound_edge_count',
    'condition_count',
    'confirmed_condition_count',
    'gap_count',
    'resolved_upstream_gap_count',
}


class BoundaryConditionBundleError(ValueError):
    pass


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise BoundaryConditionBundleError(
            f'无法读取边界条件文件：{path}'
        ) from error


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
        value: Any = json.loads(path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        json.JSONDecodeError,
        OSError,
        UnicodeError,
    ) as error:
        raise BoundaryConditionBundleError(
            f'无法读取{label}：{path}'
        ) from error
    if not isinstance(value, dict):
        raise BoundaryConditionBundleError(f'{label}根节点必须是对象')
    return value


def _required_list(
    payload: dict[str, Any], field: str, label: str
) -> list[Any]:
    value = payload.get(field)
    if not isinstance(value, list):
        raise BoundaryConditionBundleError(f'{label}缺少数组字段 {field}')
    return value


def _ast_root(path: Path) -> dict[str, Any]:
    payload = _read_json(path, '固定 AST')
    root = payload.get('root')
    if not isinstance(root, dict):
        raise BoundaryConditionBundleError(f'固定 AST 缺少 root：{path}')
    return root


def _model_record(model: BoundaryModelInput, category: str) -> dict[str, Any]:
    name = (
        'dependency-model.json'
        if category == 'dependency'
        else 'model-call-model.json'
    )
    path = model.directory / name
    if _sha256(path) != model.record_sha256:
        raise BoundaryConditionBundleError(f'{category} 模型记录发生变化')
    return _read_json(path, f'{category} 模型记录')


def _model_functions(
    models: tuple[BoundaryModelInput, ...], category: str
) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for model in models:
        functions = _required_list(
            _model_record(model, category), 'functions', f'{category} 模型记录'
        )
        if not all(isinstance(item, dict) for item in functions):
            raise BoundaryConditionBundleError(f'{category} 函数模型条目无效')
        result[model.candidate_id] = functions
    return result


def _ast_inputs(
    *,
    project_root: Path,
    boundary_evidence_id: str,
    source_bundle: SourceBundle,
    dependency_models: tuple[BoundaryModelInput, ...],
    model_call_models: tuple[BoundaryModelInput, ...],
) -> tuple[list[dict[str, str]], dict[str, Path]]:
    values = [
        {
            'category': 'entry',
            'scope_id': 'entry',
            'evidence_id': boundary_evidence_id,
            'path': (source_bundle.directory / 'ast.json')
            .relative_to(project_root)
            .as_posix(),
            'sha256': source_bundle.ast_sha256,
        }
    ]
    paths = {'entry': source_bundle.directory / 'ast.json'}
    for category, models in (
        ('dependency', dependency_models),
        ('model_call', model_call_models),
    ):
        for model in models:
            for ast_path in sorted(model.directory.glob('ast-*.json')):
                relative = ast_path.relative_to(project_root).as_posix()
                values.append(
                    {
                        'category': category,
                        'scope_id': model.candidate_id,
                        'evidence_id': model.evidence_id,
                        'path': relative,
                        'sha256': _sha256(ast_path),
                    }
                )
                paths.setdefault(model.candidate_id, ast_path)
    return values, paths


def _condition(
    *,
    subject: str,
    status: str,
    expression: str,
    explanation: str,
    scope_id: str,
    evidence_id: str,
    location: dict[str, object] | None,
) -> dict[str, object]:
    payload = {
        'subject': subject,
        'status': status,
        'expression': expression,
        'explanation': explanation,
        'scope_id': scope_id,
        'evidence_id': evidence_id,
        'location': location,
    }
    return {'condition_id': _stable_id('bcond-', payload), **payload}


def _build_generic_conditions(
    *,
    boundary_evidence_id: str,
    bindings: list[dict[str, object]],
    dependency_models: tuple[BoundaryModelInput, ...],
    model_call_models: tuple[BoundaryModelInput, ...],
) -> list[dict[str, object]]:
    """Record only AST-backed bindings and an explicit coverage blocker."""
    evidence_by_scope = {
        model.candidate_id: model.evidence_id
        for model in (*dependency_models, *model_call_models)
    }
    conditions = []
    for binding in bindings:
        binding_id = str(binding.get('binding_id'))
        callee_scope = str(binding.get('callee_scope_id'))
        status = (
            'confirmed' if binding.get('status') == 'bound' else 'unresolved'
        )
        locations = binding.get('locations')
        location = (
            locations[0]
            if isinstance(locations, list)
            and locations
            and isinstance(locations[0], dict)
            else None
        )
        conditions.append(
            _condition(
                subject='call_binding',
                status=status,
                expression=(
                    f'{binding_id} maps call arguments to callee parameters'
                ),
                explanation=(
                    '固定 AST 已逐项恢复调用实参并绑定到函数模型参数。'
                    if status == 'confirmed'
                    else '调用实参与函数模型参数尚未形成唯一、完整的对应。'
                ),
                scope_id=callee_scope,
                evidence_id=evidence_by_scope.get(
                    callee_scope, boundary_evidence_id
                ),
                location=location,
            )
        )
    conditions.append(
        _condition(
            subject='contract_coverage',
            status='unresolved',
            expression=(
                'all boundary-relevant operations have explicit contracts'
            ),
            explanation=(
                '通用契约提取尚未证明所有输入、内存、转换和启动操作的前后置条件。'
            ),
            scope_id='entry',
            evidence_id=boundary_evidence_id,
            location=None,
        )
    )
    conditions.sort(key=lambda item: str(item['condition_id']))
    return conditions


def _compose_record(
    *,
    project_root: Path,
    run_directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    boundary_bundle: BoundaryBundle,
    boundary_evidence_id: str,
    source_bundle: SourceBundle,
    dependency_models: tuple[BoundaryModelInput, ...],
    model_call_models: tuple[BoundaryModelInput, ...],
) -> tuple[dict[str, object], list[dict[str, str]]]:
    boundary = _read_json(
        boundary_bundle.directory / 'boundary-model.json', '统一边界资料'
    )
    edges = _required_list(boundary, 'edges', '统一边界资料')
    upstream_gaps = _required_list(boundary, 'gaps', '统一边界资料')
    functions = {
        **_model_functions(dependency_models, 'dependency'),
        **_model_functions(model_call_models, 'model_call'),
    }
    ast_inputs, ast_paths = _ast_inputs(
        project_root=project_root,
        boundary_evidence_id=boundary_evidence_id,
        source_bundle=source_bundle,
        dependency_models=dependency_models,
        model_call_models=model_call_models,
    )
    bindings: list[dict[str, object]] = []
    for edge in edges:
        if not isinstance(edge, dict):
            raise BoundaryConditionBundleError('统一边界调用连接条目无效')
        caller = str(edge.get('caller_scope_id'))
        callee = str(edge.get('callee_scope_id'))
        function = str(edge.get('function'))
        locations = edge.get('locations')
        ast_path = ast_paths.get(caller)
        if not isinstance(locations, list):
            raise BoundaryConditionBundleError('调用连接缺少位置数组')
        if ast_path is None:
            calls = [
                {
                    'location': location,
                    'status': 'unavailable',
                    'reason': '调用方没有可用的固定 AST。',
                    'alternatives': [],
                }
                for location in locations
            ]
        else:
            calls = locate_calls(
                _ast_root(ast_path),
                paddle_root=paddle_root,
                function=function,
                locations=locations,
            )
        calls = [
            bind_call_parameters(call, functions.get(callee, []))
            for call in calls
        ]
        statuses = {str(call.get('status')) for call in calls}
        if statuses == {'bound'}:
            status = 'bound'
        elif 'ambiguous' in statuses:
            status = 'ambiguous'
        elif statuses == {'unavailable'}:
            status = 'unavailable'
        else:
            status = 'partial'
        bindings.append(
            {
                'binding_id': _stable_id(
                    'binding-',
                    {'edge_id': edge.get('edge_id'), 'calls': calls},
                ),
                'edge_id': edge.get('edge_id'),
                'caller_scope_id': caller,
                'callee_scope_id': callee,
                'function': function,
                'locations': locations,
                'status': status,
                'calls': calls,
            }
        )
    bindings.sort(key=lambda item: str(item['edge_id']))

    binding_by_scope = {str(item['callee_scope_id']): item for item in bindings}
    resolved_upstream = []
    remaining_gaps = []
    for gap in upstream_gaps:
        if not isinstance(gap, dict):
            raise BoundaryConditionBundleError('统一边界缺口条目无效')
        binding = binding_by_scope.get(str(gap.get('scope_id')))
        if (
            gap.get('code') == 'call-argument-binding-incomplete'
            and binding is not None
            and binding.get('status') == 'bound'
        ):
            resolved_upstream.append(
                {
                    'gap_id': gap.get('gap_id'),
                    'binding_id': binding.get('binding_id'),
                    'reason': '固定 AST 已逐项恢复实参，并与函数模型参数顺序一致。',
                }
            )
        else:
            remaining_gaps.append(gap)

    conditions = _build_generic_conditions(
        boundary_evidence_id=boundary_evidence_id,
        bindings=bindings,
        dependency_models=dependency_models,
        model_call_models=model_call_models,
    )
    for condition in conditions:
        status = condition.get('status')
        if status not in {'unresolved', 'missing_guard'}:
            continue
        payload = {
            'scope_id': condition.get('scope_id'),
            'code': (
                'boundary-condition-missing-guard'
                if status == 'missing_guard'
                else 'boundary-condition-unresolved'
            ),
            'message': condition.get('explanation'),
            'evidence_id': condition.get('evidence_id'),
            'condition_id': condition.get('condition_id'),
        }
        remaining_gaps.append(
            {'gap_id': _stable_id('gap-', payload), **payload}
        )
    remaining_gaps.sort(key=lambda item: str(item.get('gap_id')))
    resolved_upstream.sort(key=lambda item: str(item.get('gap_id')))
    record = {
        'schema_version': BOUNDARY_CONDITION_SCHEMA_VERSION,
        'run_id': run_directory.name,
        'target_id': target.target_id,
        'paddle_commit': paddle_commit,
        'entry': target.entry,
        'readiness': 'with_gaps' if remaining_gaps else 'complete',
        'bindings': bindings,
        'conditions': conditions,
        'upstream_gaps': upstream_gaps,
        'resolved_upstream_gaps': resolved_upstream,
        'gaps': remaining_gaps,
        'classification': None,
    }
    return record, ast_inputs


@dataclass(frozen=True)
class BoundaryConditionBundle:
    directory: Path
    manifest: Path
    manifest_sha256: str
    record_sha256: str
    readiness: str
    edge_count: int
    call_site_count: int
    bound_edge_count: int
    condition_count: int
    confirmed_condition_count: int
    gap_count: int
    resolved_upstream_gap_count: int

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'record_sha256': self.record_sha256,
            'readiness': self.readiness,
            'edge_count': self.edge_count,
            'call_site_count': self.call_site_count,
            'bound_edge_count': self.bound_edge_count,
            'condition_count': self.condition_count,
            'confirmed_condition_count': self.confirmed_condition_count,
            'gap_count': self.gap_count,
            'resolved_upstream_gap_count': self.resolved_upstream_gap_count,
        }


def _summary(record: dict[str, Any], record_sha256: str) -> dict[str, object]:
    bindings = _required_list(record, 'bindings', '边界条件记录')
    conditions = _required_list(record, 'conditions', '边界条件记录')
    gaps = _required_list(record, 'gaps', '边界条件记录')
    resolved = _required_list(record, 'resolved_upstream_gaps', '边界条件记录')
    return {
        'path': _RECORD.as_posix(),
        'sha256': record_sha256,
        'readiness': record.get('readiness'),
        'edge_count': len(bindings),
        'call_site_count': sum(
            len(item.get('calls', []))
            for item in bindings
            if isinstance(item, dict)
        ),
        'bound_edge_count': sum(
            item.get('status') == 'bound'
            for item in bindings
            if isinstance(item, dict)
        ),
        'condition_count': len(conditions),
        'confirmed_condition_count': sum(
            item.get('status') == 'confirmed'
            for item in conditions
            if isinstance(item, dict)
        ),
        'gap_count': len(gaps),
        'resolved_upstream_gap_count': len(resolved),
    }


def prepare_boundary_condition_bundle(
    *,
    project_root: Path,
    run_directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    boundary_bundle: BoundaryBundle,
    boundary_evidence_id: str,
    source_bundle: SourceBundle,
    dependency_models: tuple[BoundaryModelInput, ...],
    model_call_models: tuple[BoundaryModelInput, ...],
) -> BoundaryConditionBundle:
    directory = run_directory / 'boundary-conditions'
    arguments = {
        'project_root': project_root,
        'run_directory': run_directory,
        'paddle_root': paddle_root,
        'target': target,
        'paddle_commit': paddle_commit,
        'boundary_bundle': boundary_bundle,
        'boundary_evidence_id': boundary_evidence_id,
        'source_bundle': source_bundle,
        'dependency_models': dependency_models,
        'model_call_models': model_call_models,
    }
    if directory.exists():
        return load_boundary_condition_bundle(directory=directory, **arguments)
    record, ast_inputs = _compose_record(**arguments)
    temporary = Path(
        tempfile.mkdtemp(prefix='.boundary-conditions.', dir=run_directory)
    )
    try:
        record_path = temporary / _RECORD
        _write_json(record_path, record)
        manifest = {
            'schema_version': BOUNDARY_CONDITION_SCHEMA_VERSION,
            'run_id': run_directory.name,
            'target_id': target.target_id,
            'paddle_commit': paddle_commit,
            'boundary_evidence_id': boundary_evidence_id,
            'boundary_manifest_sha256': boundary_bundle.manifest_sha256,
            'boundary_record_sha256': boundary_bundle.record_sha256,
            'source_manifest_sha256': source_bundle.manifest_sha256,
            'source_ast_sha256': source_bundle.ast_sha256,
            'ast_inputs': ast_inputs,
            'record': _summary(record, _sha256(record_path)),
        }
        _write_json(temporary / _MANIFEST, manifest)
        temporary.rename(directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return load_boundary_condition_bundle(directory=directory, **arguments)


def load_boundary_condition_bundle(
    *,
    project_root: Path,
    directory: Path,
    run_directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    boundary_bundle: BoundaryBundle,
    boundary_evidence_id: str,
    source_bundle: SourceBundle,
    dependency_models: tuple[BoundaryModelInput, ...],
    model_call_models: tuple[BoundaryModelInput, ...],
) -> BoundaryConditionBundle:
    manifest_path = directory / _MANIFEST
    record_path = directory / _RECORD
    manifest = _read_json(manifest_path, '边界条件 manifest')
    record = _read_json(record_path, '边界条件记录')
    if set(manifest) != _MANIFEST_FIELDS or manifest.get('schema_version') != 1:
        raise BoundaryConditionBundleError('边界条件 manifest 字段或版本无效')
    expected = {
        'run_id': run_directory.name,
        'target_id': target.target_id,
        'paddle_commit': paddle_commit,
        'boundary_evidence_id': boundary_evidence_id,
        'boundary_manifest_sha256': boundary_bundle.manifest_sha256,
        'boundary_record_sha256': boundary_bundle.record_sha256,
        'source_manifest_sha256': source_bundle.manifest_sha256,
        'source_ast_sha256': source_bundle.ast_sha256,
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise BoundaryConditionBundleError(
                f'边界条件 manifest 的 {field} 不一致'
            )
    recomposed, ast_inputs = _compose_record(
        project_root=project_root,
        run_directory=run_directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=paddle_commit,
        boundary_bundle=boundary_bundle,
        boundary_evidence_id=boundary_evidence_id,
        source_bundle=source_bundle,
        dependency_models=dependency_models,
        model_call_models=model_call_models,
    )
    if manifest.get('ast_inputs') != ast_inputs:
        raise BoundaryConditionBundleError('边界条件引用的 AST 发生变化')
    for item in ast_inputs:
        if set(item) != _AST_INPUT_FIELDS:
            raise BoundaryConditionBundleError('边界条件 AST 输入字段无效')
        path = project_root / item['path']
        if _sha256(path) != item['sha256']:
            raise BoundaryConditionBundleError('边界条件 AST 输入发生变化')
    if record != recomposed:
        raise BoundaryConditionBundleError('边界条件记录与上游资料不一致')
    summary = manifest.get('record')
    if not isinstance(summary, dict) or set(summary) != _SUMMARY_FIELDS:
        raise BoundaryConditionBundleError('边界条件记录摘要无效')
    actual_summary = _summary(record, _sha256(record_path))
    if summary != actual_summary:
        raise BoundaryConditionBundleError('边界条件记录或摘要发生变化')
    readiness = record.get('readiness')
    if readiness not in {'complete', 'with_gaps'}:
        raise BoundaryConditionBundleError('边界条件完整度无效')
    if _SHA256.fullmatch(boundary_evidence_id) is None:
        raise BoundaryConditionBundleError('统一边界证据编号无效')
    try:
        directory.relative_to(project_root)
    except ValueError as error:
        raise BoundaryConditionBundleError('边界条件目录不在项目内') from error
    return BoundaryConditionBundle(
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        record_sha256=_sha256(record_path),
        readiness=str(readiness),
        edge_count=int(summary['edge_count']),
        call_site_count=int(summary['call_site_count']),
        bound_edge_count=int(summary['bound_edge_count']),
        condition_count=int(summary['condition_count']),
        confirmed_condition_count=int(summary['confirmed_condition_count']),
        gap_count=int(summary['gap_count']),
        resolved_upstream_gap_count=int(summary['resolved_upstream_gap_count']),
    )
