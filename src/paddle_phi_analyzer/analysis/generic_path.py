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

"""Kernel-independent path materialization from boundary artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from z3 import Solver, get_version_string, sat

from ..frontend.workspace import AnalysisTarget
from .boundary_condition_bundle import BoundaryConditionBundle
from .rules import rule_pack_for_kernel

PATH_SCHEMA_VERSION = 1


class GenericPathError(ValueError):
    pass


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(',', ':'), sort_keys=True
    ).encode('utf-8')


def _stable_id(prefix: str, value: object) -> str:
    return prefix + hashlib.sha256(_canonical_json(value)).hexdigest()[:16]


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise GenericPathError(f'无法读取边界条件文件：{path}') from error


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value: Any = json.loads(path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        OSError,
        UnicodeError,
        json.JSONDecodeError,
    ) as error:
        raise GenericPathError(f'无法读取边界条件记录：{path}') from error
    if not isinstance(value, dict):
        raise GenericPathError('边界条件记录根节点必须是对象')
    return value


def _list(record: dict[str, Any], field: str) -> list[dict[str, Any]]:
    value = record.get(field)
    if not isinstance(value, list) or not all(
        isinstance(item, dict) for item in value
    ):
        raise GenericPathError(f'边界条件记录字段无效：{field}')
    return value


def compose_generic_path_record(
    *,
    run_directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    boundary_condition_bundle: BoundaryConditionBundle,
) -> dict[str, object]:
    """Create a conservative path record without interpreting API names."""
    rule_pack = rule_pack_for_kernel(target)
    rule_pack.validate_kernel(target)
    boundary_path = (
        boundary_condition_bundle.directory / 'boundary-conditions.json'
    )
    if _sha256(boundary_path) != boundary_condition_bundle.record_sha256:
        raise GenericPathError('边界条件记录发生变化')
    boundary = _read_json(boundary_path)
    conditions = _list(boundary, 'conditions')
    bindings = _list(boundary, 'bindings')
    upstream_gaps = _list(boundary, 'gaps')
    for item in upstream_gaps:
        if not isinstance(item.get('gap_id'), str):
            raise GenericPathError('上游缺口缺少稳定编号')
    generic_gap = {
        'scope_id': 'entry',
        'code': 'generic-path-safety-unproven',
        'message': (
            '通用路径资料没有把所有条件绑定到可验证的操作安全契约；'
            '不能把可满足路径解释为安全。'
        ),
    }
    new_gap = {
        'gap_id': _stable_id('gap-', generic_gap),
        **generic_gap,
    }
    gaps = sorted(
        [*upstream_gaps, new_gap], key=lambda item: str(item['gap_id'])
    )
    solver = Solver()
    solver.set(timeout=1000)
    if solver.check() != sat:
        raise GenericPathError('通用空约束路径无法由 Z3 求解')
    condition_ids = sorted(
        str(item['condition_id'])
        for item in conditions
        if isinstance(item.get('condition_id'), str)
    )
    binding_ids = sorted(
        str(item['binding_id'])
        for item in bindings
        if isinstance(item.get('binding_id'), str)
    )
    path_payload = {
        'name': 'entry-generic',
        'description': '入口的通用可满足路径，未解释具体 API 或边界语义。',
        'profile': {'entry': target.entry},
        'constraints': [],
        'solver_result': 'sat',
        'classification': None,
        'outcome': 'unknown',
        'terminal_reason': '通用边界契约尚未闭合。',
        'condition_ids': condition_ids,
        'binding_ids': binding_ids,
        'blocking_gap_ids': [str(item['gap_id']) for item in gaps],
        'steps': [
            {
                'order': 1,
                'action': '读取入口和边界条件 artifact',
                'result': '条件与调用证据已记录，安全语义待证明',
                'condition_ids': condition_ids,
                'binding_ids': binding_ids,
            }
        ],
    }
    path = {
        'path_id': _stable_id(
            'path-',
            {'rule_set': rule_pack.rule_set, **path_payload},
        ),
        **path_payload,
    }
    return {
        'schema_version': PATH_SCHEMA_VERSION,
        'run_id': run_directory.name,
        'target_id': target.target_id,
        'paddle_commit': paddle_commit,
        'entry': target.entry,
        'rule_set': rule_pack.rule_set,
        'readiness': 'with_gaps',
        'solver': {
            'engine': 'z3',
            'version': get_version_string(),
            'timeout_ms': 1000,
        },
        'paths': [path],
        'upstream_gaps': upstream_gaps,
        'new_gaps': [new_gap],
        'gaps': gaps,
        'classification': None,
    }
