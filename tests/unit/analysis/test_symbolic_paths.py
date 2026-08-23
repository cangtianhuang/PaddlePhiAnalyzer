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

import pytest

from paddle_phi_analyzer.analysis.boundary_contracts import (
    BoundaryContractError,
    prepare_boundary_contracts,
)
from paddle_phi_analyzer.analysis.symbolic_paths import (
    SymbolicPathError,
    prepare_symbolic_paths,
)


def _semantic(*, conditions=None):
    return {
        'schema_version': 1,
        'analysis_format': 'clang-semantic-facts-v1',
        'kernel_model': {
            'coverage': {'complete': True},
            'gaps': [],
            'inputs': [],
            'observations': {
                'shape_queries': [],
                'byte_offset_calls': [],
                'dtype': {'status': 'observed', 'value': 'float'},
            },
            'dependencies': [],
            'conditions': conditions or [],
            'memory_operations': [],
            'launches': [],
        },
    }


def _make_inputs(tmp_path, *, conditions=None):
    semantic = tmp_path / 'semantic.json'
    semantic.write_text(
        json.dumps(_semantic(conditions=conditions)), encoding='utf-8'
    )
    contracts = prepare_boundary_contracts(
        project_root=tmp_path, semantic=semantic
    )
    return semantic, contracts


def test_symbolic_paths_are_finite_and_sat_does_not_mean_safe(tmp_path):
    semantic, contracts = _make_inputs(tmp_path)
    first = prepare_symbolic_paths(
        project_root=tmp_path,
        semantic=semantic,
        contracts=contracts.directory,
    )
    second = prepare_symbolic_paths(
        project_root=tmp_path,
        semantic=semantic,
        contracts=contracts.directory,
    )
    record = json.loads((first.directory / 'symbolic-paths.json').read_text())

    assert first.path_id == second.path_id
    assert first.readiness == 'complete'
    assert first.path_count == 1
    assert record['paths'][0]['solver_result'] == 'sat'
    assert record['paths'][0]['safety'] == 'unknown'
    assert record['solver']['sat_means'] == 'path_constraints_satisfiable_only'


def test_symbolic_paths_enumerate_branch_product_and_keep_gaps(tmp_path):
    conditions = [
        {
            'condition_id': 'condition-a',
            'kind': 'if',
            'expression': 'x > 0',
            'location': {'path': 'kernel.cc', 'line': 2, 'column': 3},
        },
        {
            'condition_id': 'condition-b',
            'kind': 'if',
            'expression': 'y > 0',
            'location': {'path': 'kernel.cc', 'line': 3, 'column': 3},
        },
    ]
    semantic, contracts = _make_inputs(tmp_path, conditions=conditions)
    bundle = prepare_symbolic_paths(
        project_root=tmp_path,
        semantic=semantic,
        contracts=contracts.directory,
    )
    record = json.loads((bundle.directory / 'symbolic-paths.json').read_text())

    assert bundle.path_count == 4
    assert bundle.branch_count == 2
    assert bundle.explored_branch_count == 2
    assert bundle.readiness == 'with_gaps'
    assert all(path['solver_result'] == 'sat' for path in record['paths'])
    assert all(path['safety'] == 'unknown' for path in record['paths'])
    assert any(
        gap['code'] == 'contract-operation-unknown' for gap in record['gaps']
    )


def test_symbolic_paths_reject_changed_semantic_or_contract_artifact(tmp_path):
    semantic, contracts = _make_inputs(tmp_path)
    prepare_symbolic_paths(
        project_root=tmp_path,
        semantic=semantic,
        contracts=contracts.directory,
    )
    semantic.write_text(
        json.dumps({**_semantic(), 'changed': True}), encoding='utf-8'
    )

    with pytest.raises(SymbolicPathError, match='语义 artifact 发生变化'):
        prepare_symbolic_paths(
            project_root=tmp_path,
            semantic=semantic,
            contracts=contracts.directory,
        )

    # The contract loader owns the lower-level integrity check and remains
    # conservative when the source semantic input no longer matches.
    with pytest.raises(BoundaryContractError, match='语义 artifact 发生变化'):
        from paddle_phi_analyzer.analysis.boundary_contracts import _load_bundle

        _load_bundle(directory=contracts.directory, project_root=tmp_path)


def test_symbolic_paths_lower_structured_conditions_and_keep_arithmetic_gaps(
    tmp_path,
):
    conditions = [
        {
            'condition_id': 'condition-constant',
            'kind': 'if',
            'expression': {
                'kind': 'binary',
                'operator': '>',
                'left': {'kind': 'integer', 'value': 0},
                'right': {'kind': 'integer', 'value': 1},
            },
            'location': {'path': 'kernel.cc', 'line': 2, 'column': 3},
        },
    ]
    semantic, contracts = _make_inputs(tmp_path, conditions=conditions)
    bundle = prepare_symbolic_paths(
        project_root=tmp_path,
        semantic=semantic,
        contracts=contracts.directory,
    )
    record = json.loads((bundle.directory / 'symbolic-paths.json').read_text())

    assert {path['solver_result'] for path in record['paths']} == {
        'sat',
        'unsat',
    }


def test_symbolic_paths_block_unproven_integer_casts(tmp_path):
    conditions = [
        {
            'condition_id': 'condition-cast',
            'kind': 'if',
            'expression': {
                'kind': 'cast',
                'type': 'int32',
                'integer_safety': {
                    'status': 'unknown',
                    'reason': 'narrowing',
                },
                'value': {
                    'kind': 'variable',
                    'name': 'value',
                    'type': 'int64',
                },
            },
            'location': {'path': 'kernel.cc', 'line': 5, 'column': 3},
        }
    ]
    semantic, contracts = _make_inputs(tmp_path, conditions=conditions)
    bundle = prepare_symbolic_paths(
        project_root=tmp_path,
        semantic=semantic,
        contracts=contracts.directory,
    )
    record = json.loads((bundle.directory / 'symbolic-paths.json').read_text())

    assert any(gap['code'] == 'integer-cast-unproven' for gap in record['gaps'])


def test_symbolic_paths_accept_proved_finite_loop_summary(tmp_path):
    conditions = [
        {
            'condition_id': 'condition-loop',
            'kind': 'for',
            'loop_summary_id': 'loop-1',
            'expression': {
                'kind': 'binary',
                'operator': '<',
                'left': {'kind': 'variable', 'name': 'index', 'type': 'int32'},
                'right': {'kind': 'integer', 'value': 4, 'type': 'int32'},
            },
            'location': {'path': 'kernel.cc', 'line': 9, 'column': 3},
        }
    ]
    semantic_value = _semantic(conditions=conditions)
    semantic_value['kernel_model']['observations']['loop_summaries'] = [
        {
            'loop_id': 'loop-1',
            'location': {'path': 'kernel.cc', 'line': 9, 'column': 3},
            'iteration_bound': {
                'status': 'observed',
                'minimum': 0,
                'maximum': 4,
                'reason': None,
            },
            'invariants': [
                {
                    'kind': 'induction-progress',
                    'status': 'observed',
                    'variable': 'index',
                    'step': 1,
                }
            ],
        }
    ]
    semantic = tmp_path / 'semantic.json'
    semantic.write_text(json.dumps(semantic_value), encoding='utf-8')
    contracts = prepare_boundary_contracts(
        project_root=tmp_path, semantic=semantic
    )

    bundle = prepare_symbolic_paths(
        project_root=tmp_path,
        semantic=semantic,
        contracts=contracts.directory,
    )
    record = json.loads((bundle.directory / 'symbolic-paths.json').read_text())

    assert not any(
        gap['code'] in {'loop-bound-unproven', 'loop-invariant-unproven'}
        for gap in record['gaps']
    )
