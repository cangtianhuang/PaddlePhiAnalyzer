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
    _cast_status,
    _load_bundle,
    prepare_boundary_contracts,
)


def _semantic():
    return {
        'schema_version': 1,
        'analysis_format': 'clang-semantic-facts-v1',
        'kernel_model': {
            'coverage': {'complete': True},
            'gaps': [],
            'inputs': [
                {
                    'name': 'tensor',
                    'type': 'tensor',
                    'role': 'tensor',
                    'location': None,
                }
            ],
            'observations': {
                'shape_queries': [],
                'byte_offset_calls': [],
                'dtype': {'status': 'observed', 'value': 'float'},
            },
            'dependencies': [],
            'conditions': [],
            'memory_operations': [],
            'launches': [],
        },
    }


def test_boundary_contracts_are_generic_and_recoverable(tmp_path):
    semantic = tmp_path / 'semantic.json'
    semantic.write_text(json.dumps(_semantic()), encoding='utf-8')

    first = prepare_boundary_contracts(project_root=tmp_path, semantic=semantic)
    second = prepare_boundary_contracts(
        project_root=tmp_path, semantic=semantic
    )
    record = json.loads(
        (first.directory / 'boundary-contracts.json').read_text()
    )

    assert first.contract_id == second.contract_id
    assert first.readiness == 'complete'
    assert first.gap_count == 0
    assert {item['kind'] for item in record['contracts']} == {'input', 'dtype'}
    assert all('contract_id' in item for item in record['contracts'])


def test_boundary_contracts_keep_memory_and_dtype_unknown(tmp_path):
    semantic_value = _semantic()
    semantic_value['kernel_model']['observations']['dtype'] = {
        'status': 'unknown',
        'reason': '未绑定',
    }
    semantic_value['kernel_model']['memory_operations'] = [
        {'target': 'dynamic-operation', 'location': None}
    ]
    semantic = tmp_path / 'semantic.json'
    semantic.write_text(json.dumps(semantic_value), encoding='utf-8')

    bundle = prepare_boundary_contracts(
        project_root=tmp_path, semantic=semantic
    )
    record = json.loads(
        (bundle.directory / 'boundary-contracts.json').read_text()
    )

    assert bundle.readiness == 'with_gaps'
    assert any(item['kind'] == 'memory' for item in record['contracts'])
    assert any(
        item['code'] == 'dtype-observation-unknown' for item in record['gaps']
    )
    assert any(
        item['code'] == 'memory-contract-unknown' for item in record['gaps']
    )


def test_boundary_contracts_reject_changed_semantic_input(tmp_path):
    semantic = tmp_path / 'semantic.json'
    semantic.write_text(json.dumps(_semantic()), encoding='utf-8')
    bundle = prepare_boundary_contracts(
        project_root=tmp_path, semantic=semantic
    )
    semantic.write_text(
        json.dumps({**_semantic(), 'changed': True}), encoding='utf-8'
    )

    with pytest.raises(BoundaryContractError, match='语义 artifact 发生变化'):
        _load_bundle(directory=bundle.directory, project_root=tmp_path)


def test_boundary_contracts_propagate_integer_range_unknown(tmp_path):
    semantic_value = _semantic()
    semantic_value['kernel_model']['observations']['integer_operations'] = [
        {
            'operation_id': 'integer-operation-1',
            'operator': '+',
            'status': 'unknown',
            'location': {'path': 'kernel.cu', 'line': 4, 'column': 5},
            'observation': {
                'status': 'unknown',
                'reason': '可能溢出',
            },
        }
    ]
    semantic = tmp_path / 'semantic.json'
    semantic.write_text(json.dumps(semantic_value), encoding='utf-8')

    bundle = prepare_boundary_contracts(
        project_root=tmp_path, semantic=semantic
    )
    record = json.loads(
        (bundle.directory / 'boundary-contracts.json').read_text()
    )

    assert any(
        item['kind'] == 'integer-range' and item['status'] == 'unknown'
        for item in record['contracts']
    )
    assert any(
        item['code'] == 'integer-range-unknown' for item in record['gaps']
    )


def test_integral_cast_requires_signedness_compatibility():
    assert (
        _cast_status(
            {
                'cast_kind': 'IntegralCast',
                'source_type': 'int',
                'target_type': 'long long',
            }
        )
        == 'observed'
    )
    assert (
        _cast_status(
            {
                'cast_kind': 'IntegralCast',
                'source_type': 'int',
                'target_type': 'unsigned long long',
            }
        )
        == 'unknown'
    )


def test_boundary_contracts_preserve_loop_bound_and_invariant_gaps(tmp_path):
    semantic_value = _semantic()
    semantic_value['kernel_model']['conditions'] = [
        {
            'condition_id': 'condition-loop',
            'kind': 'while',
            'expression': None,
            'location': {'path': 'kernel.cu', 'line': 4, 'column': 1},
        }
    ]
    semantic_value['kernel_model']['observations']['loop_summaries'] = [
        {
            'loop_id': 'loop-1',
            'location': {'path': 'kernel.cu', 'line': 4, 'column': 1},
            'iteration_bound': {
                'status': 'unknown',
                'minimum': 0,
                'maximum': None,
                'reason': 'dynamic bound',
            },
            'invariants': [
                {
                    'kind': 'induction-progress',
                    'status': 'unknown',
                    'reason': 'missing update',
                }
            ],
        }
    ]
    semantic = tmp_path / 'semantic.json'
    semantic.write_text(json.dumps(semantic_value), encoding='utf-8')

    bundle = prepare_boundary_contracts(
        project_root=tmp_path, semantic=semantic
    )
    record = json.loads(
        (bundle.directory / 'boundary-contracts.json').read_text()
    )

    assert any(
        item['kind'] == 'loop-bound' and item['status'] == 'unknown'
        for item in record['contracts']
    )
    assert any(
        item['kind'] == 'loop-invariant' and item['status'] == 'unknown'
        for item in record['contracts']
    )
    assert any(item['code'] == 'loop-bound-unknown' for item in record['gaps'])
    assert any(
        item['code'] == 'loop-invariant-unknown' for item in record['gaps']
    )


def test_boundary_contracts_split_memory_bytes_offset_and_capacity(tmp_path):
    semantic_value = _semantic()
    semantic_value['kernel_model']['observations']['memory_ranges'] = [
        {
            'memory_range_id': 'memory-range-1',
            'target': 'cudaMemcpy',
            'location': {'path': 'kernel.cu', 'line': 8, 'column': 4},
            'bytes': {
                'status': 'observed',
                'range': {'min': 16, 'max': 16},
            },
            'offset': {'status': 'unknown', 'reason': 'pointer offset'},
            'capacity': {'status': 'unknown', 'reason': 'allocation missing'},
        }
    ]
    semantic = tmp_path / 'semantic.json'
    semantic.write_text(json.dumps(semantic_value), encoding='utf-8')

    bundle = prepare_boundary_contracts(
        project_root=tmp_path, semantic=semantic
    )
    record = json.loads(
        (bundle.directory / 'boundary-contracts.json').read_text()
    )

    assert any(
        item['kind'] == 'memory-bytes' and item['status'] == 'observed'
        for item in record['contracts']
    )
    assert any(
        item['kind'] == 'memory-offset' and item['status'] == 'unknown'
        for item in record['contracts']
    )
    assert any(
        item['kind'] == 'memory-capacity' and item['status'] == 'unknown'
        for item in record['contracts']
    )
    assert any(
        item['code'] == 'memory-offset-unknown' for item in record['gaps']
    )
    assert any(
        item['code'] == 'memory-capacity-unknown' for item in record['gaps']
    )


def test_boundary_contracts_preserve_launch_geometry_and_thread_index_gaps(
    tmp_path,
):
    semantic_value = _semantic()
    semantic_value['kernel_model']['launches'] = [
        {
            'kernel': 'DeviceKernel',
            'location': {'path': 'kernel.cu', 'line': 10, 'column': 2},
        }
    ]
    semantic_value['kernel_model']['observations']['launch_contracts'] = [
        {
            'launch_id': 'launch-1',
            'kernel': 'DeviceKernel',
            'location': {'path': 'kernel.cu', 'line': 10, 'column': 2},
            'geometry_status': 'observed',
            'geometry': {
                'grid': [
                    {
                        'status': 'observed',
                        'range': {'min': 4, 'max': 4},
                    }
                ],
                'block': [
                    {
                        'status': 'observed',
                        'range': {'min': 32, 'max': 32},
                    }
                ],
            },
            'thread_indices': [
                {
                    'name': 'threadIdx.x',
                    'status': 'unknown',
                    'reason': 'coverage missing',
                }
            ],
        }
    ]
    semantic = tmp_path / 'semantic.json'
    semantic.write_text(json.dumps(semantic_value), encoding='utf-8')

    bundle = prepare_boundary_contracts(
        project_root=tmp_path, semantic=semantic
    )
    record = json.loads(
        (bundle.directory / 'boundary-contracts.json').read_text()
    )

    assert any(
        item['kind'] == 'launch-geometry' and item['status'] == 'observed'
        for item in record['contracts']
    )
    assert any(
        item['kind'] == 'thread-index' and item['status'] == 'unknown'
        for item in record['contracts']
    )
    assert any(
        item['code'] == 'thread-index-unknown' for item in record['gaps']
    )


def test_boundary_contracts_preserve_dependency_closure_and_external_gap(
    tmp_path,
):
    semantic_value = _semantic()
    semantic_value['kernel_model']['dependencies'] = [
        {
            'target': 'external_api',
            'resolved': True,
            'contract_status': 'unknown',
            'contract_evidence_ids': ['external-evidence'],
        }
    ]
    semantic_value['kernel_model']['observations']['dependency_closure'] = {
        'kind': 'dependency-closure',
        'status': 'unknown',
        'nodes': [
            {
                'target': 'external_api',
                'status': 'unknown',
                'boundary': 'external',
                'reason': 'contract incomplete',
            }
        ],
        'external_boundaries': [
            {
                'target': 'external_api',
                'status': 'unknown',
                'reason': 'contract incomplete',
            }
        ],
        'gaps': [
            {
                'code': 'dependency-closure-unknown',
                'message': 'contract incomplete',
                'target': 'external_api',
            }
        ],
    }
    semantic = tmp_path / 'semantic.json'
    semantic.write_text(json.dumps(semantic_value), encoding='utf-8')

    bundle = prepare_boundary_contracts(
        project_root=tmp_path, semantic=semantic
    )
    record = json.loads(
        (bundle.directory / 'boundary-contracts.json').read_text()
    )

    assert any(
        item['kind'] == 'dependency-closure' and item['status'] == 'unknown'
        for item in record['contracts']
    )
    assert any(
        item['kind'] == 'external-boundary' and item['status'] == 'unknown'
        for item in record['contracts']
    )
    assert any(
        item['code'] == 'external-boundary-unknown' for item in record['gaps']
    )
