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

import json
from pathlib import Path

import pytest

from paddle_phi_analyzer.modeling.dependency_graph import (
    DependencyGraphError,
    prepare_dependency_graph,
)


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def _context(tmp_path: Path):
    candidate = tmp_path / '.workspace/run/dependency-candidates.json'
    _write(
        candidate,
        {
            'candidates': [
                {
                    'candidate_id': 'dep-root',
                    'function': 'entry_call',
                    'kind': 'call',
                },
                {
                    'candidate_id': 'dep-excluded',
                    'function': 'unused_call',
                    'kind': 'call',
                },
            ]
        },
    )
    selection = tmp_path / '.workspace/run/selection.json'
    _write(
        selection,
        {
            'decisions': [
                {
                    'candidate_id': 'dep-root',
                    'decision': 'follow',
                    'reason': '边界相关',
                },
                {
                    'candidate_id': 'dep-excluded',
                    'decision': 'exclude',
                    'reason': '与边界无关',
                },
                {
                    'candidate_id': 'nested-child',
                    'decision': 'follow',
                    'reason': '模型中的边界调用',
                },
            ]
        },
    )
    root_model = tmp_path / '.workspace/run/models/root.json'
    _write(
        root_model,
        {
            'candidate': {'candidate_id': 'dep-root', 'function': 'entry_call'},
            'resolution': 'modeled',
            'functions': [
                {
                    'new_dependency_candidates': [
                        {
                            'candidate_id': 'nested-child',
                            'function': 'nested_call',
                            'location': {'line': 10},
                        }
                    ]
                }
            ],
        },
    )
    child_model = tmp_path / '.workspace/run/models/child.json'
    _write(
        child_model,
        {
            'candidate': {
                'candidate_id': 'nested-child',
                'parent_candidate_id': 'dep-root',
                'function': 'nested_call',
            },
            'resolution': 'modeled',
            'functions': [{'new_dependency_candidates': []}],
        },
    )
    return candidate, selection, root_model, child_model


def test_dependency_graph_replays_recursive_models_and_decisions(tmp_path):
    candidate, selection, root_model, child_model = _context(tmp_path)

    first = prepare_dependency_graph(
        project_root=tmp_path,
        candidate_record=candidate,
        model_records=(root_model, child_model),
        selection_records=(selection,),
    )
    second = prepare_dependency_graph(
        project_root=tmp_path,
        candidate_record=candidate,
        model_records=(root_model, child_model),
        selection_records=(selection,),
    )
    graph = json.loads((first.directory / 'dependency-graph.json').read_text())
    states = {item['node_id']: item['state'] for item in graph['nodes']}

    assert first.graph_id == second.graph_id
    assert first.readiness == 'complete'
    assert states['dep-root'] == 'modeled'
    assert states['dep-excluded'] == 'excluded'
    assert states['nested-child'] == 'modeled'
    assert len(graph['edges']) == 2
    assert graph['gaps'] == []


def test_dependency_graph_keeps_unselected_nested_candidate_unknown(tmp_path):
    candidate, selection, root_model, child_model = _context(tmp_path)
    payload = json.loads(selection.read_text())
    payload['decisions'] = [
        item
        for item in payload['decisions']
        if item['candidate_id'] != 'nested-child'
    ]
    selection.write_text(json.dumps(payload), encoding='utf-8')

    bundle = prepare_dependency_graph(
        project_root=tmp_path,
        candidate_record=candidate,
        model_records=(root_model, child_model),
        selection_records=(selection,),
    )
    graph = json.loads((bundle.directory / 'dependency-graph.json').read_text())

    assert bundle.readiness == 'with_gaps'
    assert any(
        item['code'] == 'nested-selection-missing' for item in graph['gaps']
    )


def test_dependency_graph_rejects_changed_input_on_restore(tmp_path):
    candidate, selection, root_model, child_model = _context(tmp_path)
    bundle = prepare_dependency_graph(
        project_root=tmp_path,
        candidate_record=candidate,
        model_records=(root_model, child_model),
        selection_records=(selection,),
    )
    candidate.write_text(candidate.read_text() + '\n', encoding='utf-8')

    with pytest.raises(DependencyGraphError, match='输入发生变化'):
        from paddle_phi_analyzer.modeling.dependency_graph import (
            _bundle_from_directory,
        )

        _bundle_from_directory(
            directory=bundle.directory, project_root=tmp_path
        )
