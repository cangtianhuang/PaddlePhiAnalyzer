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

"""Kernel-independent symbolic paths and coverage artifacts.

The input model intentionally remains data-only.  Conditions are summarized
from the generic semantic model and are never interpreted as a Paddle API.
Z3 is used to check whether a branch conjunction is satisfiable; a satisfiable
path is still marked ``unknown`` until a later proof gate validates operations.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from z3 import (
    Bool,
    BoolRef,
    Solver,
    sat,
    unsat,
)

from ..frontend.artifact_materialization import (
    canonical_json,
)
from ..modeling.structured_expression import expression_blockers, lower_to_z3


def _canonical(value: object) -> bytes:
    return canonical_json(value)


def _stable(prefix: str, value: object, length: int = 16) -> str:
    return prefix + hashlib.sha256(_canonical(value)).hexdigest()[:length]


def _location_key(location: object) -> tuple[str, int, int]:
    if not isinstance(location, dict):
        return ('~', 0, 0)
    path = location.get('path')
    line = location.get('line')
    column = location.get('column')
    return (
        path if isinstance(path, str) else '~',
        line if isinstance(line, int) else 0,
        column if isinstance(column, int) else 0,
    )


def _has_location(value: object) -> bool:
    location = value.get('location') if isinstance(value, dict) else None
    return (
        isinstance(location, dict)
        and isinstance(location.get('path'), str)
        and isinstance(location.get('line'), int)
        and (
            location.get('column') is None
            or isinstance(location.get('column'), int)
        )
    )


def _condition_name(condition: dict[str, Any], index: int) -> str:
    value = condition.get('condition_id')
    return (
        value if isinstance(value, str) and value else f'condition-{index:04d}'
    )


def _condition_expression(condition: dict[str, Any]) -> str:
    expression = condition.get('expression')
    if isinstance(expression, str) and expression:
        return expression
    return json.dumps(
        expression, ensure_ascii=False, separators=(',', ':'), sort_keys=True
    )


def _operation_records(
    model: dict[str, Any], contracts: list[dict[str, Any]]
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    operations: list[dict[str, object]] = []
    gaps: list[dict[str, object]] = []
    for item in contracts:
        contract_id = item.get('contract_id')
        if not isinstance(contract_id, str):
            gaps.append(
                {
                    'code': 'contract-id-missing',
                    'message': '边界契约缺少稳定编号。',
                    'evidence': item,
                }
            )
            continue
        operation = {
            'operation_id': _stable(
                'operation-',
                {'contract_id': contract_id, 'kind': item.get('kind')},
            ),
            'contract_id': contract_id,
            'kind': item.get('kind', 'unknown'),
            'subject': item.get('subject', 'unknown'),
            'status': item.get('status', 'unknown'),
            'location': item.get('location'),
        }
        operations.append(operation)
        if item.get('status') != 'observed':
            gaps.append(
                {
                    'code': 'contract-operation-unknown',
                    'message': '边界契约操作的状态为 unknown。',
                    'operation_id': operation['operation_id'],
                }
            )
    for field, kind in (
        ('conditions', 'control-flow'),
        ('memory_operations', 'memory'),
        ('launches', 'launch'),
        ('dependencies', 'call'),
    ):
        values = model.get(field)
        if not isinstance(values, list):
            gaps.append(
                {
                    'code': 'semantic-operation-list-missing',
                    'message': f'语义模型缺少 {field} 数组。',
                }
            )
            continue
        for value in values:
            if not isinstance(value, dict):
                continue
            if not _has_location(value):
                gaps.append(
                    {
                        'code': 'operation-location-unknown',
                        'message': '操作缺少可排序的源码位置。',
                        'kind': kind,
                    }
                )
    operations.sort(
        key=lambda item: (
            _location_key(item.get('location')),
            str(item['operation_id']),
        )
    )
    return operations, gaps


def build_symbolic_path_records(
    *,
    model: dict[str, Any],
    contracts: list[dict[str, Any]],
    upstream_gaps: list[dict[str, Any]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], int, int]:
    conditions = model.get('conditions')
    if not isinstance(conditions, list):
        conditions = []
    conditions = [item for item in conditions if isinstance(item, dict)]
    operations, operation_gaps = _operation_records(model, contracts)
    gaps: list[dict[str, object]] = []
    for item in upstream_gaps:
        if isinstance(item, dict):
            payload = {
                'code': 'boundary-contract-gap',
                'message': str(item.get('message') or '边界契约存在缺口。'),
                'source_gap_id': item.get('gap_id'),
            }
            source_gap_id = item.get('gap_id')
            gap_id = (
                source_gap_id
                if isinstance(source_gap_id, str) and source_gap_id
                else _stable('gap-', payload)
            )
            gaps.append({'gap_id': gap_id, **payload})
    for item in operation_gaps:
        gaps.append({'gap_id': _stable('gap-', item), **item})

    decisions: list[dict[str, object]] = []
    for index, condition in enumerate(conditions, start=1):
        condition_id = _condition_name(condition, index)
        kind = condition.get('kind')
        expression = _condition_expression(condition)
        decision = {
            'condition_id': condition_id,
            'kind': kind if isinstance(kind, str) else 'unknown',
            'expression': expression,
            'expression_value': condition.get('expression'),
            'location': condition.get('location'),
            'branches': ['true', 'false'],
        }
        if isinstance(kind, str) and kind in {'for', 'while', 'do', 'range'}:
            loop_summary_id = condition.get('loop_summary_id')
            if isinstance(loop_summary_id, str):
                decision['loop_summary_id'] = loop_summary_id
        decisions.append(decision)
        if expression in {'None', '', 'null'} or not _has_location(condition):
            gap = {
                'code': 'condition-evidence-incomplete',
                'message': '分支缺少可复核表达式或源码位置。',
                'condition_id': condition_id,
            }
            gaps.append({'gap_id': _stable('gap-', gap), **gap})
        for blocker in expression_blockers(
            condition.get('expression'), condition_id
        ):
            gaps.append({'gap_id': _stable('gap-', blocker), **blocker})
        if (
            condition.get('expression') is not None
            and lower_to_z3(condition.get('expression'), {}) is None
        ):
            gap = {
                'code': 'condition-expression-untranslated',
                'message': '分支表达式未能从结构化 IR lowering 到 Z3。',
                'condition_id': condition_id,
            }
            gaps.append({'gap_id': _stable('gap-', gap), **gap})
    observations = model.get('observations')
    loop_summaries = (
        observations.get('loop_summaries')
        if isinstance(observations, dict)
        else None
    )
    loop_by_id = (
        {
            str(item.get('loop_id')): item
            for item in loop_summaries
            if isinstance(item, dict) and isinstance(item.get('loop_id'), str)
        }
        if isinstance(loop_summaries, list)
        else {}
    )
    for condition in conditions:
        if condition.get('kind') not in {'for', 'while', 'do', 'range'}:
            continue
        loop_summary_id = condition.get('loop_summary_id')
        summary = (
            loop_by_id.get(loop_summary_id)
            if isinstance(loop_summary_id, str)
            else None
        )
        bound = summary.get('iteration_bound') if summary else None
        if not isinstance(bound, dict) or bound.get('status') != 'observed':
            gap = {
                'code': 'loop-bound-unproven',
                'message': '循环存在，但有限迭代上界和摘要尚未证明。',
                'loop_id': loop_summary_id,
            }
            gaps.append({'gap_id': _stable('gap-', gap), **gap})
        invariants = summary.get('invariants') if summary else None
        if not isinstance(invariants, list):
            invariants = [None]
        for invariant in invariants:
            if (
                not isinstance(invariant, dict)
                or invariant.get('status') != 'observed'
            ):
                gap = {
                    'code': 'loop-invariant-unproven',
                    'message': '循环归纳不变量尚未证明。',
                    'loop_id': loop_summary_id,
                }
                gaps.append({'gap_id': _stable('gap-', gap), **gap})

    # Keep the path set finite and deterministic.  Large branch products are
    # represented by an explicit coverage blocker instead of being truncated
    # silently.
    max_paths = 64
    branch_count = len(decisions)
    requested_paths = 1 << branch_count if branch_count < 63 else max_paths + 1
    path_variants: list[tuple[str, ...]] = []
    if requested_paths <= max_paths:
        for mask in range(requested_paths):
            path_variants.append(
                tuple(
                    'true' if mask & (1 << index) else 'false'
                    for index in range(branch_count)
                )
            )
    else:
        path_variants.append(tuple('unknown' for _ in decisions))
        gap = {
            'code': 'path-budget-exceeded',
            'message': f'分支组合超过有限路径预算 {max_paths}。',
            'branch_count': branch_count,
        }
        gaps.append({'gap_id': _stable('gap-', gap), **gap})

    paths: list[dict[str, object]] = []
    operation_ids = [str(item['operation_id']) for item in operations]
    for variant in path_variants or [()]:
        constraints = [
            {
                'condition_id': decision['condition_id'],
                'branch': branch,
                'expression': decision['expression'],
            }
            for decision, branch in zip(decisions, variant, strict=True)
        ]
        solver = Solver()
        solver.set(timeout=1000)
        variables: dict[str, object] = {}
        for decision, constraint in zip(decisions, constraints, strict=True):
            term = lower_to_z3(decision.get('expression_value'), variables)
            if term is None:
                term = Bool(str(decision['condition_id']))
            elif not isinstance(term, BoolRef):
                term = term != 0
            if constraint['branch'] == 'false':
                term = ~term
            solver.add(term)
        solver_result = solver.check()
        result = (
            'sat'
            if solver_result == sat
            else 'unsat'
            if solver_result == unsat
            else 'unknown'
        )
        path_gaps = list(gaps)
        if result == 'unknown':
            gap = {
                'code': 'path-solver-unknown',
                'message': '分支约束求解超时或结果未知。',
                'solver_result': result,
            }
            path_gaps.append({'gap_id': _stable('gap-', gap), **gap})
        if any(branch == 'unknown' for branch in variant):
            gap = {
                'code': 'coverage-truncated',
                'message': '路径集合使用未知分支摘要，未覆盖全部组合。',
            }
            path_gaps.append({'gap_id': _stable('gap-', gap), **gap})
        path_gaps = sorted(path_gaps, key=lambda item: str(item['gap_id']))
        path_payload = {
            'decisions': constraints,
            'operation_ids': operation_ids,
            'solver_result': result,
            'safety': 'infeasible' if result == 'unsat' else 'unknown',
            'coverage': 'complete' if not path_gaps else 'with_gaps',
            'blocker_ids': [str(item['gap_id']) for item in path_gaps],
        }
        paths.append(
            {
                'path_id': _stable('path-', path_payload),
                'decisions': constraints,
                'operations': operations,
                'solver_result': result,
                'safety': 'infeasible' if result == 'unsat' else 'unknown',
                'coverage': path_payload['coverage'],
                'blocker_ids': path_payload['blocker_ids'],
            }
        )
    paths.sort(key=lambda item: str(item['path_id']))
    unique_gaps = {str(item['gap_id']): item for item in gaps}
    for path in paths:
        for blocker_id in path['blocker_ids']:
            if blocker_id not in unique_gaps:
                unique_gaps[blocker_id] = {
                    'gap_id': blocker_id,
                    'code': 'path-blocker',
                    'message': '路径存在未决证明义务。',
                }
    return (
        paths,
        sorted(unique_gaps.values(), key=lambda item: str(item['gap_id'])),
        branch_count,
        len(decisions),
    )
