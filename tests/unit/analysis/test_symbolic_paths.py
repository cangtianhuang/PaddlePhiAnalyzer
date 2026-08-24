# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from paddle_phi_analyzer.analysis.boundary_contracts import extract_contracts
from paddle_phi_analyzer.analysis.symbolic_paths import (
    build_symbolic_path_records,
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


def _paths(semantic):
    model = semantic['kernel_model']
    contracts, contract_gaps = extract_contracts(semantic)
    return build_symbolic_path_records(
        model=model,
        contracts=contracts,
        upstream_gaps=contract_gaps,
    )


def test_symbolic_paths_are_finite_and_sat_does_not_mean_safe():
    paths, gaps, branch_count, explored_branch_count = _paths(_semantic())

    assert not gaps
    assert branch_count == 0
    assert explored_branch_count == 0
    assert len(paths) == 1
    assert paths[0]['solver_result'] == 'sat'
    assert paths[0]['safety'] == 'unknown'


def test_symbolic_paths_enumerate_branch_product_and_keep_gaps():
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

    paths, gaps, branch_count, explored_branch_count = _paths(
        _semantic(conditions=conditions)
    )

    assert len(paths) == 4
    assert branch_count == 2
    assert explored_branch_count == 2
    assert all(path['solver_result'] == 'sat' for path in paths)
    assert all(path['safety'] == 'unknown' for path in paths)
    assert any(gap['code'] == 'contract-operation-unknown' for gap in gaps)


def test_symbolic_paths_lower_structured_conditions_and_keep_arithmetic_gaps():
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

    paths, _, _, _ = _paths(_semantic(conditions=conditions))

    assert {path['solver_result'] for path in paths} == {'sat', 'unsat'}


def test_symbolic_paths_block_unproven_integer_casts():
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

    _, gaps, _, _ = _paths(_semantic(conditions=conditions))

    assert any(gap['code'] == 'integer-cast-unproven' for gap in gaps)


def test_symbolic_paths_accept_proved_finite_loop_summary():
    conditions = [
        {
            'condition_id': 'condition-loop',
            'kind': 'for',
            'loop_summary_id': 'loop-1',
            'expression': {
                'kind': 'binary',
                'operator': '<',
                'left': {
                    'kind': 'variable',
                    'name': 'index',
                    'type': 'int32',
                },
                'right': {'kind': 'integer', 'value': 4, 'type': 'int32'},
            },
            'location': {'path': 'kernel.cc', 'line': 9, 'column': 3},
        }
    ]
    semantic = _semantic(conditions=conditions)
    semantic['kernel_model']['observations']['loop_summaries'] = [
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

    _, gaps, _, _ = _paths(semantic)

    assert not any(
        gap['code'] in {'loop-bound-unproven', 'loop-invariant-unproven'}
        for gap in gaps
    )
