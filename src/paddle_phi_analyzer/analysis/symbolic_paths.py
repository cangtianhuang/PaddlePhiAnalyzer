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
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from z3 import (
    And,
    Bool,
    BoolRef,
    Int,
    IntVal,
    Or,
    Solver,
    get_version_string,
    sat,
    unsat,
)

from ..modeling.integer_ranges import (
    domain_for_type,
    interval_fits,
    interval_for_operator,
    range_from,
)
from .boundary_contracts import (
    BoundaryContractBundle,
    BoundaryContractError,
)
from .boundary_contracts import (
    _load_bundle as _load_contract_bundle,
)

PATH_SCHEMA_VERSION = 1
_RECORD = Path('symbolic-paths.json')
_MANIFEST = Path('symbolic-paths-manifest.json')


class SymbolicPathError(ValueError):
    pass


@dataclass(frozen=True)
class SymbolicPathBundle:
    path_id: str
    directory: Path
    manifest: Path
    manifest_sha256: str
    record_sha256: str
    path_count: int
    branch_count: int
    explored_branch_count: int
    blocker_count: int
    gap_count: int
    readiness: str

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'path_id': self.path_id,
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'record_sha256': self.record_sha256,
            'path_count': self.path_count,
            'branch_count': self.branch_count,
            'explored_branch_count': self.explored_branch_count,
            'blocker_count': self.blocker_count,
            'gap_count': self.gap_count,
            'readiness': self.readiness,
        }


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(',', ':'), sort_keys=True
    ).encode('utf-8')


def _stable(prefix: str, value: object, length: int = 16) -> str:
    return prefix + hashlib.sha256(_canonical(value)).hexdigest()[:length]


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise SymbolicPathError(f'无法读取路径输入：{path}') from error


def _read(path: Path, label: str) -> dict[str, Any]:
    try:
        value: Any = json.loads(path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        OSError,
        UnicodeError,
        json.JSONDecodeError,
    ) as error:
        raise SymbolicPathError(f'无法读取{label}：{path}') from error
    if not isinstance(value, dict):
        raise SymbolicPathError(f'{label}根节点必须是对象')
    return value


def _project_path(root: Path, value: object, label: str) -> Path:
    if not isinstance(value, (str, Path)) or not value:
        raise SymbolicPathError(f'{label}路径无效')
    candidate = Path(value)
    path = (
        (root / candidate).resolve()
        if not candidate.is_absolute()
        else candidate.resolve()
    )
    if not path.is_relative_to(root.resolve()):
        raise SymbolicPathError(f'{label}必须位于 project-root 内')
    return path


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


def _constant_bool(expression: object) -> bool | None:
    if not isinstance(expression, dict):
        return None
    kind = expression.get('kind')
    if kind == 'integer' and isinstance(expression.get('value'), int):
        return expression['value'] != 0
    if kind == 'cast':
        return _constant_bool(expression.get('value'))
    if kind == 'unary':
        value = _constant_bool(expression.get('value'))
        if value is None:
            return None
        return (
            not value if expression.get('operator') in {'!', 'not'} else value
        )
    if kind != 'binary':
        return None
    left = expression.get('left')
    right = expression.get('right')
    if (
        isinstance(left, dict)
        and isinstance(right, dict)
        and left.get('kind') == 'integer'
        and right.get('kind') == 'integer'
        and isinstance(left.get('value'), int)
        and isinstance(right.get('value'), int)
    ):
        left_value = left['value']
        right_value = right['value']
        operator = expression.get('operator')
        if operator == '==':
            return left_value == right_value
        if operator == '!=':
            return left_value != right_value
        if operator == '<':
            return left_value < right_value
        if operator == '<=':
            return left_value <= right_value
        if operator == '>':
            return left_value > right_value
        if operator == '>=':
            return left_value >= right_value
    left_bool = _constant_bool(left)
    right_bool = _constant_bool(right)
    if left_bool is None or right_bool is None:
        return None
    if expression.get('operator') == '&&':
        return left_bool and right_bool
    if expression.get('operator') == '||':
        return left_bool or right_bool
    return None


def _z3_expression(
    expression: object, variables: dict[str, object]
) -> object | None:
    """Lower the small, structured expression vocabulary emitted by the IR."""
    if not isinstance(expression, dict):
        return None
    kind = expression.get('kind')
    if kind == 'integer' and isinstance(expression.get('value'), int):
        return IntVal(expression['value'])
    if kind == 'variable' and isinstance(expression.get('name'), str):
        return variables.setdefault(expression['name'], Int(expression['name']))
    if kind == 'cast':
        return _z3_expression(expression.get('value'), variables)
    if kind == 'unary':
        value = _z3_expression(expression.get('value'), variables)
        if value is None:
            return None
        operator = expression.get('operator')
        if operator == '-':
            return -value
        if operator == '+':
            return value
        if operator in {'!', 'not'}:
            return ~value if isinstance(value, BoolRef) else None
        return None
    if kind != 'binary':
        return None
    left = _z3_expression(expression.get('left'), variables)
    right = _z3_expression(expression.get('right'), variables)
    if left is None or right is None:
        return None
    operator = expression.get('operator')
    operations = {
        '+': lambda: left + right,
        '-': lambda: left - right,
        '*': lambda: left * right,
        '/': lambda: left / right,
        '%': lambda: left % right,
        '==': lambda: left == right,
        '!=': lambda: left != right,
        '<': lambda: left < right,
        '<=': lambda: left <= right,
        '>': lambda: left > right,
        '>=': lambda: left >= right,
        '&&': lambda: And(left, right),
        '||': lambda: Or(left, right),
    }
    operation = operations.get(operator)
    if operation is None:
        return None
    try:
        return operation()
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _integer_range(expression: object) -> tuple[int, int] | None:
    """Recover finite ranges emitted by the semantic frontend."""
    if not isinstance(expression, dict):
        return None
    value = range_from(expression.get('range'))
    if value is not None:
        return value.minimum, value.maximum
    kind = expression.get('kind')
    if kind == 'cast':
        nested = _integer_range(expression.get('value'))
        target = domain_for_type(expression.get('type'))
        if nested is None or target is None:
            return None
        from_range = range_from({'min': nested[0], 'max': nested[1]})
        return (
            (from_range.minimum, from_range.maximum)
            if from_range is not None and interval_fits(from_range, target)
            else None
        )
    if kind == 'unary' and expression.get('operator') == '-':
        nested = _integer_range(expression.get('value'))
        if nested is not None:
            return -nested[1], -nested[0]
    if kind == 'binary':
        left = _integer_range(expression.get('left'))
        right = _integer_range(expression.get('right'))
        operator = expression.get('operator')
        if left is None or right is None:
            return None
        left_range = range_from({'min': left[0], 'max': left[1]})
        right_range = range_from({'min': right[0], 'max': right[1]})
        if left_range is None or right_range is None:
            return None
        result = interval_for_operator(operator, left_range, right_range)
        if result is not None:
            return result.minimum, result.maximum
    return None


def _range_proves_arithmetic(expression: object) -> bool:
    if not isinstance(expression, dict):
        return False
    bounds = _integer_range(expression)
    domain = domain_for_type(expression.get('type'))
    if bounds is None or domain is None:
        return False
    interval = range_from({'min': bounds[0], 'max': bounds[1]})
    return interval_fits(interval, domain)


def _expression_blockers(
    expression: object, condition_id: str
) -> list[dict[str, object]]:
    blockers: list[dict[str, object]] = []
    if not isinstance(expression, dict):
        return blockers
    if expression.get('kind') == 'binary':
        operator = expression.get('operator')
        if operator in {'+', '-', '*'} and not _range_proves_arithmetic(
            expression
        ):
            blockers.append(
                {
                    'code': 'integer-overflow-unproven',
                    'message': '整数算术的位宽和溢出条件尚未证明。',
                    'condition_id': condition_id,
                }
            )
        if operator in {'/', '%'}:
            divisor = _integer_range(expression.get('right'))
            if divisor is None or divisor[0] <= 0 <= divisor[1]:
                blockers.append(
                    {
                        'code': 'division-safety-unproven',
                        'message': '除法或取模的除数非零及溢出条件尚未证明。',
                        'condition_id': condition_id,
                    }
                )
        blockers.extend(
            _expression_blockers(expression.get('left'), condition_id)
        )
        blockers.extend(
            _expression_blockers(expression.get('right'), condition_id)
        )
    elif expression.get('kind') in {'unary', 'cast'}:
        if expression.get('kind') == 'cast':
            safety = expression.get('integer_safety')
            if not isinstance(safety, dict) or safety.get('status') != 'proved':
                blockers.append(
                    {
                        'code': 'integer-cast-unproven',
                        'message': '整数转换的源值范围和目标域尚未证明。',
                        'condition_id': condition_id,
                    }
                )
        blockers.extend(
            _expression_blockers(expression.get('value'), condition_id)
        )
    return blockers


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


def _build_paths(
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
        for blocker in _expression_blockers(
            condition.get('expression'), condition_id
        ):
            gaps.append({'gap_id': _stable('gap-', blocker), **blocker})
        if (
            condition.get('expression') is not None
            and _z3_expression(condition.get('expression'), {}) is None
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
            term = _z3_expression(decision.get('expression_value'), variables)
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


def _load_bundle(
    *, directory: Path, project_root: Path, contracts: BoundaryContractBundle
) -> SymbolicPathBundle:
    manifest_path = directory / _MANIFEST
    record_path = directory / _RECORD
    manifest = _read(manifest_path, '符号路径 manifest')
    record = _read(record_path, '符号路径记录')
    if manifest.get('schema_version') != PATH_SCHEMA_VERSION:
        raise SymbolicPathError('符号路径 manifest 版本无效')
    if _sha256(record_path) != (manifest.get('record') or {}).get('sha256'):
        raise SymbolicPathError('符号路径记录哈希不一致')
    semantic = manifest.get('semantic')
    if not isinstance(semantic, dict):
        raise SymbolicPathError('符号路径缺少语义引用')
    semantic_path = _project_path(
        project_root, semantic.get('path'), '语义 artifact'
    )
    if _sha256(semantic_path) != semantic.get('sha256'):
        raise SymbolicPathError('符号路径语义 artifact 发生变化')
    if manifest.get('contracts') != {
        'contract_id': contracts.contract_id,
        'manifest_sha256': contracts.manifest_sha256,
        'record_sha256': contracts.record_sha256,
    }:
        raise SymbolicPathError('符号路径边界契约引用不一致')
    expected = _build_record(
        semantic_path=semantic_path,
        semantic_ref=semantic,
        contracts=contracts,
    )
    if record != expected:
        raise SymbolicPathError('符号路径记录与输入 artifact 不一致')
    identity = {
        'semantic': semantic,
        'contracts': manifest['contracts'],
        'paths': expected['paths'],
        'gaps': expected['gaps'],
        'coverage': expected['coverage'],
    }
    expected_id = (
        'paths-' + hashlib.sha256(_canonical(identity)).hexdigest()[:24]
    )
    if manifest.get('path_id') != expected_id or directory.name != expected_id:
        raise SymbolicPathError('符号路径稳定身份不一致')
    summary = manifest.get('record')
    if not isinstance(summary, dict):
        raise SymbolicPathError('符号路径摘要无效')
    counts = {
        'path_count': len(expected['paths']),
        'branch_count': expected['coverage']['branch_count'],
        'explored_branch_count': expected['coverage']['explored_branch_count'],
        'blocker_count': len(expected['gaps']),
        'gap_count': len(expected['gaps']),
        'readiness': expected['readiness'],
    }
    for field, value in counts.items():
        if summary.get(field) != value:
            raise SymbolicPathError(f'符号路径摘要的 {field} 不一致')
    return SymbolicPathBundle(
        path_id=str(manifest['path_id']),
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        record_sha256=_sha256(record_path),
        **counts,
    )


def _build_record(
    *,
    semantic_path: Path,
    semantic_ref: dict[str, object],
    contracts: BoundaryContractBundle,
) -> dict[str, object]:
    semantic = _read(semantic_path, '语义 artifact')
    model = semantic.get('kernel_model')
    if not isinstance(model, dict):
        if (
            semantic.get('analysis_format')
            == 'generic-kernel-semantic-model-v1'
        ):
            model = semantic
        else:
            raise SymbolicPathError('语义 artifact 缺少 generic Kernel model')
    contract_record = _read(
        contracts.directory / 'boundary-contracts.json', '边界契约记录'
    )
    contract_values = contract_record.get('contracts')
    upstream_gaps = contract_record.get('gaps')
    if not isinstance(contract_values, list) or not all(
        isinstance(item, dict) for item in contract_values
    ):
        raise SymbolicPathError('边界契约记录 contracts 字段无效')
    if not isinstance(upstream_gaps, list) or not all(
        isinstance(item, dict) for item in upstream_gaps
    ):
        raise SymbolicPathError('边界契约记录 gaps 字段无效')
    paths, gaps, branch_count, explored_branch_count = _build_paths(
        model=model,
        contracts=contract_values,
        upstream_gaps=upstream_gaps,
    )
    coverage = {
        'branch_count': branch_count,
        'explored_branch_count': explored_branch_count,
        'path_count': len(paths),
        'complete': explored_branch_count == branch_count and not gaps,
    }
    return {
        'schema_version': PATH_SCHEMA_VERSION,
        'semantic': semantic_ref,
        'contracts': {
            'contract_id': contracts.contract_id,
            'manifest_sha256': contracts.manifest_sha256,
            'record_sha256': contracts.record_sha256,
        },
        'solver': {
            'engine': 'z3',
            'version': get_version_string(),
            'timeout_ms': 1000,
            'sat_means': 'path_constraints_satisfiable_only',
        },
        'paths': paths,
        'gaps': gaps,
        'coverage': coverage,
        'readiness': 'complete' if not gaps else 'with_gaps',
    }


def prepare_symbolic_paths(
    *, project_root: Path, semantic: Path, contracts: Path
) -> SymbolicPathBundle:
    root = project_root.resolve()
    semantic_path = _project_path(root, semantic, '语义 artifact')
    contracts_directory = _project_path(root, contracts, '边界契约目录')
    try:
        contract_bundle = _load_contract_bundle(
            directory=contracts_directory, project_root=root
        )
    except BoundaryContractError as error:
        raise SymbolicPathError(str(error)) from error
    semantic_ref = {
        'path': semantic_path.relative_to(root).as_posix(),
        'sha256': _sha256(semantic_path),
    }
    contract_reference = {
        'contract_id': contract_bundle.contract_id,
        'manifest_sha256': contract_bundle.manifest_sha256,
        'record_sha256': contract_bundle.record_sha256,
    }
    record = _build_record(
        semantic_path=semantic_path,
        semantic_ref=semantic_ref,
        contracts=contract_bundle,
    )
    identity = {
        'semantic': semantic_ref,
        'contracts': contract_reference,
        'paths': record['paths'],
        'gaps': record['gaps'],
        'coverage': record['coverage'],
    }
    path_id = 'paths-' + hashlib.sha256(_canonical(identity)).hexdigest()[:24]
    root_directory = root / '.workspace' / 'symbolic-paths'
    root_directory.mkdir(parents=True, exist_ok=True)
    directory = root_directory / path_id
    if directory.exists():
        return _load_bundle(
            directory=directory, project_root=root, contracts=contract_bundle
        )
    temporary = Path(
        tempfile.mkdtemp(prefix='.symbolic-paths.', dir=root_directory)
    )
    try:
        record_path = temporary / _RECORD
        record_path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        summary = {
            'path': _RECORD.as_posix(),
            'sha256': _sha256(record_path),
            'path_count': len(record['paths']),
            'branch_count': record['coverage']['branch_count'],
            'explored_branch_count': record['coverage'][
                'explored_branch_count'
            ],
            'blocker_count': len(record['gaps']),
            'gap_count': len(record['gaps']),
            'readiness': record['readiness'],
        }
        manifest = {
            'schema_version': PATH_SCHEMA_VERSION,
            'path_id': path_id,
            'semantic': semantic_ref,
            'contracts': contract_reference,
            'record': summary,
        }
        (temporary / _MANIFEST).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        temporary.rename(directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return _load_bundle(
        directory=directory, project_root=root, contracts=contract_bundle
    )
