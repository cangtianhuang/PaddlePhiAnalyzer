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

"""Deterministic, evidence-backed dependency closure materialization."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..frontend.artifact_materialization import (
    MaterializationError,
    canonical_json,
    project_path,
    read_json_object,
    sha256_file,
    stage_directory,
    write_json,
)

GRAPH_SCHEMA_VERSION = 1
_GRAPH = Path('dependency-graph.json')
_MANIFEST = Path('dependency-graph-manifest.json')
_SHA256_LENGTH = 64


class DependencyGraphError(ValueError):
    pass


@dataclass(frozen=True)
class DependencyGraphBundle:
    graph_id: str
    directory: Path
    manifest: Path
    manifest_sha256: str
    graph_sha256: str
    node_count: int
    edge_count: int
    gap_count: int
    readiness: str

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'graph_id': self.graph_id,
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'graph_sha256': self.graph_sha256,
            'node_count': self.node_count,
            'edge_count': self.edge_count,
            'gap_count': self.gap_count,
            'readiness': self.readiness,
        }


def _canonical(value: object) -> bytes:
    return canonical_json(value)


def _sha256(path: Path) -> str:
    try:
        return sha256_file(path)
    except MaterializationError as error:
        raise DependencyGraphError(f'无法读取依赖图输入：{path}') from error


def _read(path: Path, label: str) -> dict[str, Any]:
    try:
        value = read_json_object(path, label)
    except MaterializationError as error:
        raise DependencyGraphError(f'无法读取{label}：{path}') from error
    return value


def _project_path(project_root: Path, path: Path, label: str) -> Path:
    try:
        return project_path(project_root, path, label)
    except MaterializationError as error:
        raise DependencyGraphError(str(error)) from error


def _ref(project_root: Path, path: Path, kind: str) -> dict[str, str]:
    try:
        relative = path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError as error:
        raise DependencyGraphError(f'{kind}不在 project-root 内') from error
    return {'path': relative, 'sha256': _sha256(path)}


def _stable(prefix: str, value: object) -> str:
    return prefix + hashlib.sha256(_canonical(value)).hexdigest()[:16]


def _candidate_id(value: object, *, parent: str | None, function: str) -> str:
    if isinstance(value, str) and value:
        return value
    return _stable('candidate-', {'parent': parent, 'function': function})


def _selection_map(
    paths: tuple[Path, ...], *, project_root: Path
) -> tuple[dict[str, str], list[dict[str, object]]]:
    records = tuple(_read(path, '依赖选择记录') for path in paths)
    references = tuple(_ref(project_root, path, '选择记录') for path in paths)
    return _selection_map_from_records(records, references)


def _selection_map_from_records(
    records: tuple[dict[str, object], ...],
    references: tuple[dict[str, object], ...],
) -> tuple[dict[str, str], list[dict[str, object]]]:
    decisions: dict[str, str] = {}
    refs: list[dict[str, object]] = []
    for payload, reference in zip(records, references, strict=True):
        values = payload.get('decisions')
        if not isinstance(values, list):
            raise DependencyGraphError('选择记录缺少 decisions 数组')
        for item in values:
            if not isinstance(item, dict):
                raise DependencyGraphError('选择记录包含无效条目')
            candidate = item.get('candidate_id')
            decision = item.get('decision')
            if (
                not isinstance(candidate, str)
                or not candidate
                or decision not in {'follow', 'exclude'}
            ):
                raise DependencyGraphError('选择记录候选或决定无效')
            if candidate in decisions and decisions[candidate] != decision:
                raise DependencyGraphError(f'候选存在冲突选择：{candidate}')
            decisions[candidate] = decision
        refs.append({'kind': 'selection', **reference})
    return decisions, refs


def build_dependency_graph_record(
    *,
    candidate_record: dict[str, object],
    model_records: tuple[dict[str, object], ...] = (),
    selection_records: tuple[dict[str, object], ...] = (),
    candidate_reference: dict[str, object] | None = None,
    model_references: tuple[dict[str, object], ...] = (),
    selection_references: tuple[dict[str, object], ...] = (),
) -> dict[str, object]:
    if len(model_records) != len(model_references):
        raise DependencyGraphError('函数模型记录和引用数量不一致')
    if len(selection_records) != len(selection_references):
        raise DependencyGraphError('选择记录和引用数量不一致')
    if candidate_reference is None:
        raise DependencyGraphError('候选记录缺少输入引用')
    root = candidate_record
    candidates = root.get('candidates')
    if not isinstance(candidates, list):
        raise DependencyGraphError('依赖候选记录缺少 candidates 数组')
    decisions, selection_refs = _selection_map_from_records(
        selection_records, selection_references
    )
    nodes: dict[str, dict[str, object]] = {}
    edges: dict[tuple[str, str, str], dict[str, object]] = {}
    gaps: dict[str, dict[str, object]] = {}

    def add_gap(
        code: str, message: str, *, candidate: str | None = None
    ) -> None:
        payload = {'code': code, 'message': message, 'candidate_id': candidate}
        gap_id = _stable('gap-', payload)
        gaps[gap_id] = {'gap_id': gap_id, **payload}

    def add_node(
        candidate_id: str,
        *,
        function: str,
        kind: str,
        parent: str | None,
        state: str = 'pending',
        resolution: str | None = None,
        model_refs: list[dict[str, object]] | None = None,
    ) -> None:
        current = nodes.get(candidate_id)
        if current is None:
            nodes[candidate_id] = {
                'node_id': candidate_id,
                'function': function,
                'kind': kind,
                'parent_candidate_id': parent,
                'state': state,
                'resolution': resolution,
                'model_refs': model_refs or [],
            }
            return
        if current.get('function') != function:
            add_gap(
                'candidate-identity-conflict',
                f'候选编号对应多个函数：{candidate_id}',
                candidate=candidate_id,
            )
        if model_refs:
            refs = current.get('model_refs')
            if isinstance(refs, list):
                refs.extend(value for value in model_refs if value not in refs)
        if resolution == 'modeled' or state == 'modeled':
            current['state'] = state
            current['resolution'] = resolution

    for item in candidates:
        if not isinstance(item, dict):
            raise DependencyGraphError('依赖候选包含非对象条目')
        function = item.get('function')
        candidate_id = item.get('candidate_id')
        if not isinstance(function, str) or not function:
            raise DependencyGraphError('依赖候选缺少 function')
        if not isinstance(candidate_id, str) or not candidate_id:
            raise DependencyGraphError('依赖候选缺少 candidate_id')
        decision = decisions.get(candidate_id)
        state = 'excluded' if decision == 'exclude' else 'pending'
        add_node(
            candidate_id,
            function=function,
            kind=str(item.get('kind') or 'unknown'),
            parent=None,
            state=state,
        )
        if decision is None:
            add_gap(
                'selection-missing',
                '候选没有显式 follow/exclude 决定。',
                candidate=candidate_id,
            )

    model_refs: list[dict[str, object]] = []
    for record, reference in zip(model_records, model_references, strict=True):
        candidate = record.get('candidate')
        if not isinstance(candidate, dict):
            raise DependencyGraphError('函数模型记录缺少 candidate')
        candidate_id = candidate.get('candidate_id')
        function = candidate.get('function')
        if not isinstance(candidate_id, str) or not candidate_id:
            raise DependencyGraphError('函数模型 candidate_id 无效')
        if not isinstance(function, str) or not function:
            raise DependencyGraphError('函数模型 function 无效')
        parent = candidate.get('parent_candidate_id')
        if parent is not None and not isinstance(parent, str):
            raise DependencyGraphError('函数模型 parent_candidate_id 无效')
        resolution = record.get('resolution')
        if resolution not in {'modeled', 'modeled_with_gaps', 'gap_recorded'}:
            raise DependencyGraphError('函数模型 resolution 无效')
        ref = dict(reference)
        ref.update({'candidate_id': candidate_id, 'resolution': resolution})
        model_refs.append(ref)
        model_decision = decisions.get(candidate_id)
        model_state = (
            'excluded'
            if model_decision == 'exclude'
            else 'modeled'
            if model_decision == 'follow'
            else 'pending'
        )
        add_node(
            candidate_id,
            function=function,
            kind=str(candidate.get('kind') or 'model'),
            parent=parent,
            state=model_state,
            resolution=resolution,
            model_refs=[ref],
        )
        if parent is not None:
            edge_key = (parent, candidate_id, 'model')
            edges[edge_key] = {
                'edge_id': _stable('edge-', edge_key),
                'from': parent,
                'to': candidate_id,
                'kind': 'model',
            }
        if resolution != 'modeled':
            add_gap(
                'function-model-incomplete',
                '函数模型没有形成无缺口的完整解析。',
                candidate=candidate_id,
            )
        functions = record.get('functions')
        if not isinstance(functions, list):
            add_gap(
                'function-model-functions-missing',
                '函数模型缺少 functions 数组。',
                candidate=candidate_id,
            )
            continue
        for function_model in functions:
            if not isinstance(function_model, dict):
                add_gap(
                    'function-model-entry-invalid',
                    '函数模型包含无效函数条目。',
                    candidate=candidate_id,
                )
                continue
            nested = function_model.get('new_dependency_candidates')
            if not isinstance(nested, list):
                add_gap(
                    'nested-candidates-missing',
                    '函数模型缺少 new_dependency_candidates。',
                    candidate=candidate_id,
                )
                continue
            for child in nested:
                if not isinstance(child, dict):
                    add_gap(
                        'nested-candidate-invalid',
                        '嵌套候选不是对象。',
                        candidate=candidate_id,
                    )
                    continue
                child_function = child.get('function')
                if not isinstance(child_function, str) or not child_function:
                    add_gap(
                        'nested-candidate-function-missing',
                        '嵌套候选缺少 function。',
                        candidate=candidate_id,
                    )
                    continue
                child_id = _candidate_id(
                    child.get('candidate_id'),
                    parent=candidate_id,
                    function=child_function,
                )
                child_decision = decisions.get(child_id)
                child_state = (
                    'excluded' if child_decision == 'exclude' else 'pending'
                )
                if child_decision is None:
                    add_gap(
                        'nested-selection-missing',
                        '新候选尚未提交显式 follow/exclude 决定。',
                        candidate=child_id,
                    )
                add_node(
                    child_id,
                    function=child_function,
                    kind='nested',
                    parent=candidate_id,
                    state=child_state,
                )
                edge_key = (candidate_id, child_id, 'call')
                edges[edge_key] = {
                    'edge_id': _stable('edge-', edge_key),
                    'from': candidate_id,
                    'to': child_id,
                    'kind': 'call',
                    'location': child.get('location'),
                }

    adjacency: dict[str, list[str]] = {}
    for edge in edges.values():
        adjacency.setdefault(str(edge['from']), []).append(str(edge['to']))
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node: str) -> None:
        if node in visiting:
            add_gap(
                'recursive-dependency-cycle',
                '依赖调用图包含递归环。',
                candidate=node,
            )
            return
        if node in visited:
            return
        visiting.add(node)
        for child in sorted(adjacency.get(node, [])):
            visit(child)
        visiting.remove(node)
        visited.add(node)

    for node in sorted(nodes):
        visit(node)
    input_refs = [
        {
            **(
                {'kind': 'candidate-record'}
                if 'kind' not in candidate_reference
                else {}
            ),
            **candidate_reference,
        },
        *model_refs,
        *selection_refs,
    ]
    return {
        'schema_version': GRAPH_SCHEMA_VERSION,
        'input_refs': input_refs,
        'nodes': [nodes[key] for key in sorted(nodes)],
        'edges': [edges[key] for key in sorted(edges)],
        'gaps': [gaps[key] for key in sorted(gaps)],
        'readiness': 'with_gaps' if gaps else 'complete',
    }


def _graph_payload(
    *,
    root_path: Path,
    model_paths: tuple[Path, ...],
    selection_paths: tuple[Path, ...],
    project_root: Path,
) -> dict[str, object]:
    model_pairs = sorted(
        zip(
            model_paths,
            (_read(path, '函数模型记录') for path in model_paths),
            strict=True,
        ),
        key=lambda item: item[0].as_posix(),
    )
    return build_dependency_graph_record(
        candidate_record=_read(root_path, '依赖候选记录'),
        model_records=tuple(record for _, record in model_pairs),
        selection_records=tuple(
            _read(path, '依赖选择记录') for path in selection_paths
        ),
        candidate_reference=_ref(project_root, root_path, '候选记录'),
        model_references=tuple(
            _ref(project_root, path, '函数模型') for path, _ in model_pairs
        ),
        selection_references=tuple(
            _ref(project_root, path, '选择记录') for path in selection_paths
        ),
    )


def _bundle_from_directory(
    *, directory: Path, project_root: Path
) -> DependencyGraphBundle:
    graph_path = directory / _GRAPH
    manifest_path = directory / _MANIFEST
    graph = _read(graph_path, '依赖图')
    manifest = _read(manifest_path, '依赖图 manifest')
    if set(manifest) != {
        'schema_version',
        'graph_id',
        'graph_sha256',
        'input_refs',
        'summary',
    }:
        raise DependencyGraphError('依赖图 manifest 字段无效')
    if manifest.get('schema_version') != GRAPH_SCHEMA_VERSION:
        raise DependencyGraphError('依赖图 manifest 版本无效')
    if _sha256(graph_path) != manifest.get('graph_sha256'):
        raise DependencyGraphError('依赖图内容哈希不一致')
    input_refs = manifest.get('input_refs')
    if (
        not isinstance(input_refs, list)
        or graph.get('input_refs') != input_refs
    ):
        raise DependencyGraphError('依赖图输入引用不一致')
    for item in input_refs:
        if not isinstance(item, dict) or not isinstance(item.get('path'), str):
            raise DependencyGraphError('依赖图输入引用无效')
        path = _project_path(project_root, Path(item['path']), '依赖图输入')
        if _sha256(path) != item.get('sha256'):
            raise DependencyGraphError('依赖图输入发生变化')
    if graph.get('schema_version') != GRAPH_SCHEMA_VERSION:
        raise DependencyGraphError('依赖图版本无效')
    summary = manifest.get('summary')
    if not isinstance(summary, dict) or set(summary) != {
        'node_count',
        'edge_count',
        'gap_count',
        'readiness',
    }:
        raise DependencyGraphError('依赖图摘要无效')
    nodes = graph.get('nodes')
    edges = graph.get('edges')
    gaps = graph.get('gaps')
    if not all(isinstance(value, list) for value in (nodes, edges, gaps)):
        raise DependencyGraphError('依赖图数组字段无效')
    counts = {
        'node_count': len(nodes),
        'edge_count': len(edges),
        'gap_count': len(gaps),
        'readiness': graph.get('readiness'),
    }
    if summary != counts:
        raise DependencyGraphError('依赖图摘要与内容不一致')
    graph_id = manifest.get('graph_id')
    if not isinstance(graph_id, str) or directory.name != graph_id:
        raise DependencyGraphError('依赖图 ID 与目录不一致')
    identity = {
        'input_refs': graph.get('input_refs'),
        'nodes': nodes,
        'edges': edges,
        'gaps': gaps,
        'readiness': graph.get('readiness'),
    }
    expected_id = (
        'graph-' + hashlib.sha256(_canonical(identity)).hexdigest()[:24]
    )
    if expected_id != graph_id:
        raise DependencyGraphError('依赖图稳定身份不一致')
    return DependencyGraphBundle(
        graph_id=graph_id,
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        graph_sha256=str(manifest['graph_sha256']),
        node_count=counts['node_count'],
        edge_count=counts['edge_count'],
        gap_count=counts['gap_count'],
        readiness=str(counts['readiness']),
    )


def prepare_dependency_graph(
    *,
    project_root: Path,
    candidate_record: Path,
    model_records: tuple[Path, ...] = (),
    selection_records: tuple[Path, ...] = (),
) -> DependencyGraphBundle:
    root = project_root.resolve()
    candidate_path = _project_path(root, candidate_record, '候选记录')
    model_paths = tuple(
        _project_path(root, path, '函数模型记录') for path in model_records
    )
    selection_paths = tuple(
        _project_path(root, path, '选择记录') for path in selection_records
    )
    payload = _graph_payload(
        root_path=candidate_path,
        model_paths=model_paths,
        selection_paths=selection_paths,
        project_root=root,
    )
    identity = {
        'input_refs': payload['input_refs'],
        'nodes': payload['nodes'],
        'edges': payload['edges'],
        'gaps': payload['gaps'],
        'readiness': payload['readiness'],
    }
    graph_id = 'graph-' + hashlib.sha256(_canonical(identity)).hexdigest()[:24]
    graph_root = root / '.workspace' / 'dependency-graphs'
    graph_root.mkdir(parents=True, exist_ok=True)
    directory = graph_root / graph_id
    if directory.exists():
        bundle = _bundle_from_directory(directory=directory, project_root=root)
        if bundle.graph_id != graph_id:
            raise DependencyGraphError('已有依赖图身份不一致')
        return bundle
    with stage_directory(directory, prefix='.dependency-graph.') as temporary:
        graph_path = temporary / _GRAPH
        write_json(graph_path, payload)
        manifest = {
            'schema_version': GRAPH_SCHEMA_VERSION,
            'graph_id': graph_id,
            'graph_sha256': _sha256(graph_path),
            'input_refs': payload['input_refs'],
            'summary': {
                'node_count': len(payload['nodes']),
                'edge_count': len(payload['edges']),
                'gap_count': len(payload['gaps']),
                'readiness': payload['readiness'],
            },
        }
        write_json(temporary / _MANIFEST, manifest)
    return _bundle_from_directory(directory=directory, project_root=root)
