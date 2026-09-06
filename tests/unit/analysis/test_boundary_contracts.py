# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from paddle_phi_analyzer.analysis.boundary_contracts import (
    _cast_status,
    extract_contracts,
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


def test_boundary_contracts_are_generic_and_recoverable():
    contracts, gaps = extract_contracts(_semantic())

    assert not gaps
    assert {item['kind'] for item in contracts} == {'input', 'dtype'}
    assert all('contract_id' in item for item in contracts)


def test_boundary_contracts_keep_memory_and_dtype_unknown():
    semantic = _semantic()
    semantic['kernel_model']['observations']['dtype'] = {
        'status': 'unknown',
        'reason': '未绑定',
    }
    semantic['kernel_model']['memory_operations'] = [
        {'target': 'dynamic-operation', 'location': None}
    ]

    contracts, gaps = extract_contracts(semantic)

    assert any(item['kind'] == 'memory' for item in contracts)
    assert any(item['code'] == 'dtype-observation-unknown' for item in gaps)
    assert any(item['code'] == 'memory-contract-unknown' for item in gaps)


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


def test_boundary_contracts_propagate_integer_range_unknown():
    semantic = _semantic()
    semantic['kernel_model']['observations']['integer_operations'] = [
        {
            'operation_id': 'integer-operation-1',
            'operator': '+',
            'status': 'unknown',
            'location': {'path': 'kernel.cu', 'line': 4, 'column': 5},
            'observation': {'status': 'unknown', 'reason': '可能溢出'},
        }
    ]

    contracts, gaps = extract_contracts(semantic)

    assert any(
        item['kind'] == 'integer-range' and item['status'] == 'unknown'
        for item in contracts
    )
    assert any(item['code'] == 'integer-range-unknown' for item in gaps)


def test_boundary_contracts_preserve_loop_bound_and_invariant_gaps():
    semantic = _semantic()
    semantic['kernel_model']['conditions'] = [
        {
            'condition_id': 'condition-loop',
            'kind': 'while',
            'expression': None,
            'location': {'path': 'kernel.cu', 'line': 4, 'column': 1},
        }
    ]
    semantic['kernel_model']['observations']['loop_summaries'] = [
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

    contracts, gaps = extract_contracts(semantic)

    assert any(
        item['kind'] == 'loop-bound' and item['status'] == 'unknown'
        for item in contracts
    )
    assert any(
        item['kind'] == 'loop-invariant' and item['status'] == 'unknown'
        for item in contracts
    )
    assert any(item['code'] == 'loop-bound-unknown' for item in gaps)
    assert any(item['code'] == 'loop-invariant-unknown' for item in gaps)


def test_boundary_contracts_split_memory_bytes_offset_and_capacity():
    semantic = _semantic()
    semantic['kernel_model']['observations']['memory_ranges'] = [
        {
            'memory_range_id': 'memory-range-1',
            'target': 'cudaMemcpy',
            'location': {'path': 'kernel.cu', 'line': 8, 'column': 4},
            'bytes': {'status': 'observed', 'range': {'min': 16, 'max': 16}},
            'offset': {'status': 'unknown', 'reason': 'pointer offset'},
            'capacity': {'status': 'unknown', 'reason': 'allocation missing'},
        }
    ]

    contracts, gaps = extract_contracts(semantic)

    assert any(
        item['kind'] == 'memory-bytes' and item['status'] == 'observed'
        for item in contracts
    )
    assert any(
        item['kind'] == 'memory-offset' and item['status'] == 'unknown'
        for item in contracts
    )
    assert any(
        item['kind'] == 'memory-capacity' and item['status'] == 'unknown'
        for item in contracts
    )
    assert any(item['code'] == 'memory-offset-unknown' for item in gaps)
    assert any(item['code'] == 'memory-capacity-unknown' for item in gaps)


def test_boundary_contracts_preserve_launch_geometry_and_thread_index_gaps():
    semantic = _semantic()
    semantic['kernel_model']['launches'] = [
        {
            'kernel': 'DeviceKernel',
            'location': {'path': 'kernel.cu', 'line': 10, 'column': 2},
        }
    ]
    semantic['kernel_model']['observations']['launch_contracts'] = [
        {
            'launch_id': 'launch-1',
            'kernel': 'DeviceKernel',
            'location': {'path': 'kernel.cu', 'line': 10, 'column': 2},
            'geometry_status': 'observed',
            'geometry': {
                'grid': [{'status': 'observed', 'range': {'min': 4, 'max': 4}}],
                'block': [
                    {'status': 'observed', 'range': {'min': 32, 'max': 32}}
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

    contracts, gaps = extract_contracts(semantic)

    assert any(
        item['kind'] == 'launch-geometry' and item['status'] == 'observed'
        for item in contracts
    )
    assert any(
        item['kind'] == 'thread-index' and item['status'] == 'unknown'
        for item in contracts
    )
    assert any(item['code'] == 'thread-index-unknown' for item in gaps)


def test_unknown_casts_at_distinct_sites_keep_distinct_gap_ids():
    semantic = _semantic()
    semantic['facts'] = {
        'cast_count': 2,
        'casts': [
            {
                'kind': 'ImplicitCastExpr',
                'cast_kind': 'IntegralCast',
                'source_type': 'int',
                'target_type': 'unsigned long long',
                'location': {'path': 'kernel.cu', 'line': 10, 'column': 1},
            },
            {
                'kind': 'ImplicitCastExpr',
                'cast_kind': 'IntegralCast',
                'source_type': 'int',
                'target_type': 'unsigned long long',
                'location': {'path': 'kernel.cu', 'line': 20, 'column': 4},
            },
        ],
    }

    _, gaps = extract_contracts(semantic)
    ids = [
        item['gap_id']
        for item in gaps
        if item['code'] == 'cast-contract-unknown'
    ]

    assert len(ids) == 2
    assert ids[0] != ids[1]
    assert len({item['gap_id'] for item in gaps}) == len(gaps)


def test_unknown_calls_at_distinct_sites_keep_distinct_gap_ids():
    semantic = _semantic()
    semantic['kernel_model']['dependencies'] = [
        {
            'target': 'helper',
            'resolved': False,
            'contract_status': 'unknown',
            'location': {'path': 'kernel.cu', 'line': 11, 'column': 2},
        },
        {
            'target': 'helper',
            'resolved': False,
            'contract_status': 'unknown',
            'location': {'path': 'kernel.cu', 'line': 21, 'column': 8},
        },
    ]

    _, gaps = extract_contracts(semantic)
    ids = [
        item['gap_id']
        for item in gaps
        if item['code'] == 'call-contract-unknown'
    ]

    assert len(ids) == 2
    assert ids[0] != ids[1]
    assert len({item['gap_id'] for item in gaps}) == len(gaps)


def test_same_class_unknown_contracts_do_not_reuse_gap_ids():
    semantic = _semantic()
    unknown_cast = {
        'kind': 'ImplicitCastExpr',
        'cast_kind': 'IntegralCast',
        'source_type': 'int',
        'target_type': 'unsigned long long',
        'location': {'path': 'kernel.cu', 'line': 10, 'column': 1},
    }
    unknown_call = {
        'target': 'helper',
        'resolved': False,
        'contract_status': 'unknown',
        'location': {'path': 'kernel.cu', 'line': 12, 'column': 3},
    }
    semantic['facts'] = {'cast_count': 2, 'casts': [unknown_cast, unknown_cast]}
    semantic['kernel_model']['dependencies'] = [unknown_call, unknown_call]

    _, gaps = extract_contracts(semantic)
    cast_ids = [
        item['gap_id']
        for item in gaps
        if item['code'] == 'cast-contract-unknown'
    ]
    call_ids = [
        item['gap_id']
        for item in gaps
        if item['code'] == 'call-contract-unknown'
    ]

    assert len(cast_ids) == 2
    assert cast_ids[0] != cast_ids[1]
    assert len(call_ids) == 2
    assert call_ids[0] != call_ids[1]
    assert len({item['gap_id'] for item in gaps}) == len(gaps)


def test_boundary_contracts_preserve_dependency_closure_and_external_gap():
    semantic = _semantic()
    semantic['kernel_model']['dependencies'] = [
        {
            'target': 'external_api',
            'resolved': True,
            'contract_status': 'unknown',
            'contract_evidence_ids': ['external-evidence'],
        }
    ]
    semantic['kernel_model']['observations']['dependency_closure'] = {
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

    contracts, gaps = extract_contracts(semantic)

    assert any(
        item['kind'] == 'dependency-closure' and item['status'] == 'unknown'
        for item in contracts
    )
    assert any(
        item['kind'] == 'external-boundary' and item['status'] == 'unknown'
        for item in contracts
    )
    assert any(item['code'] == 'external-boundary-unknown' for item in gaps)
