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

"""Kernel-independent boundary contract extraction from semantic evidence."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..modeling.integer_ranges import domain_for_type, interval_fits

CONTRACT_SCHEMA_VERSION = 1
_RECORD = Path('boundary-contracts.json')
_MANIFEST = Path('boundary-contracts-manifest.json')


class BoundaryContractError(ValueError):
    pass


@dataclass(frozen=True)
class BoundaryContractBundle:
    contract_id: str
    directory: Path
    manifest: Path
    manifest_sha256: str
    record_sha256: str
    contract_count: int
    observed_count: int
    unknown_count: int
    gap_count: int
    readiness: str

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'contract_id': self.contract_id,
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'record_sha256': self.record_sha256,
            'contract_count': self.contract_count,
            'observed_count': self.observed_count,
            'unknown_count': self.unknown_count,
            'gap_count': self.gap_count,
            'readiness': self.readiness,
        }


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(',', ':'), sort_keys=True
    ).encode('utf-8')


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise BoundaryContractError(f'无法读取语义 artifact：{path}') from error


def _read(path: Path, label: str) -> dict[str, Any]:
    try:
        value: Any = json.loads(path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        OSError,
        UnicodeError,
        json.JSONDecodeError,
    ) as error:
        raise BoundaryContractError(f'无法读取{label}：{path}') from error
    if not isinstance(value, dict):
        raise BoundaryContractError(f'{label}根节点必须是对象')
    return value


def _path(root: Path, value: str, label: str) -> Path:
    path = (
        (root / value).resolve()
        if not Path(value).is_absolute()
        else Path(value).resolve()
    )
    if not path.is_relative_to(root.resolve()):
        raise BoundaryContractError(f'{label}必须位于 project-root 内')
    return path


def _stable(prefix: str, value: object) -> str:
    return prefix + hashlib.sha256(_canonical(value)).hexdigest()[:16]


def _location(value: object) -> dict[str, object] | None:
    return value if isinstance(value, dict) else None


def _contract(
    *,
    kind: str,
    subject: str,
    status: str,
    observation: object,
    location: object,
    reason: str | None = None,
) -> dict[str, object]:
    payload = {
        'kind': kind,
        'subject': subject,
        'status': status,
        'observation': observation,
        'location': _location(location),
        'reason': reason,
    }
    return {'contract_id': _stable('contract-', payload), **payload}


def _status(value: object, *, observed_values: set[str]) -> str:
    if isinstance(value, str) and value in observed_values:
        return value
    return 'unknown'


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
        if expression.get('operator') in {'!', 'not'}:
            return not value
        return value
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


def _structured_expression(expression: object) -> bool:
    if not isinstance(expression, dict):
        return False
    kind = expression.get('kind')
    if kind in {'integer', 'variable'}:
        return True
    if kind in {'cast', 'unary'}:
        return _structured_expression(expression.get('value'))
    if kind == 'binary':
        return _structured_expression(
            expression.get('left')
        ) and _structured_expression(expression.get('right'))
    return False


_SAFE_CAST_KINDS = {
    'NoOp',
    'LValueToRValue',
    'ArrayToPointerDecay',
    'FunctionToPointerDecay',
    'BuiltinFnToFnPtr',
    'IntegralToBoolean',
    'NullToPointer',
    'DerivedToBase',
    'UncheckedDerivedToBase',
}
_INTEGER_WIDTHS = {
    'bool': 1,
    'char': 8,
    'signed char': 8,
    'unsigned char': 8,
    'short': 16,
    'unsigned short': 16,
    'int': 32,
    'unsigned int': 32,
    'long': 64,
    'unsigned long': 64,
    'long long': 64,
    'unsigned long long': 64,
    'int32_t': 32,
    'uint32_t': 32,
    'int64_t': 64,
    'uint64_t': 64,
    'size_t': 64,
}


def _integer_width(value: object) -> int | None:
    if not isinstance(value, str):
        return None
    normalized = ' '.join(value.replace('const ', '').split())
    return _INTEGER_WIDTHS.get(normalized)


def _cast_status(cast: dict[str, object]) -> str:
    kind = cast.get('cast_kind')
    source_type = cast.get('source_type')
    target_type = cast.get('target_type')
    if isinstance(source_type, str) and isinstance(target_type, str):
        source_normalized = ' '.join(source_type.replace('const ', '').split())
        target_normalized = ' '.join(target_type.replace('const ', '').split())
        if source_normalized == target_normalized:
            return 'observed'
    if kind in _SAFE_CAST_KINDS:
        return 'observed'
    if kind == 'IntegralCast':
        source = domain_for_type(cast.get('source_type'))
        target = domain_for_type(cast.get('target_type'))
        if source is not None and target is not None:
            return (
                'observed' if interval_fits(source.range, target) else 'unknown'
            )
    return 'unknown'


def _extract_contracts(
    semantic: dict[str, Any], *, semantic_path: Path
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    model = semantic.get('kernel_model')
    if not isinstance(model, dict):
        if (
            semantic.get('analysis_format')
            == 'generic-kernel-semantic-model-v1'
        ):
            model = semantic
        else:
            raise BoundaryContractError(
                '语义 artifact 缺少 generic Kernel model'
            )
    contracts: list[dict[str, object]] = []
    gaps: list[dict[str, object]] = []

    def add_gap(code: str, message: str, evidence: object = None) -> None:
        payload = {'code': code, 'message': message, 'evidence': evidence}
        gaps.append({'gap_id': _stable('gap-', payload), **payload})

    coverage = model.get('coverage')
    if not isinstance(coverage, dict) or coverage.get('complete') is not True:
        add_gap(
            'semantic-coverage-incomplete',
            '语义 lowering 覆盖不完整，不能闭合边界契约。',
        )
    upstream = model.get('gaps')
    if isinstance(upstream, list):
        for item in upstream:
            if isinstance(item, dict):
                source_gap_id = item.get('gap_id')
                if isinstance(source_gap_id, str) and source_gap_id:
                    gaps.append(
                        {
                            'gap_id': source_gap_id,
                            'code': 'semantic-gap',
                            'message': str(
                                item.get('message') or '上游语义缺口。'
                            ),
                            'evidence': item,
                            'source_gap_id': source_gap_id,
                        }
                    )
                else:
                    add_gap(
                        'semantic-gap',
                        str(item.get('message') or '上游语义缺口。'),
                        item,
                    )
    else:
        add_gap('semantic-gaps-missing', '语义模型缺少 gaps 数组。')

    inputs = model.get('inputs')
    if not isinstance(inputs, list):
        add_gap('input-contracts-missing', '语义模型缺少 inputs 数组。')
    else:
        for item in inputs:
            if not isinstance(item, dict) or not isinstance(
                item.get('name'), str
            ):
                add_gap('input-contract-invalid', '输入契约条目无效。', item)
                continue
            status = 'observed' if item.get('type') != 'unknown' else 'unknown'
            contracts.append(
                _contract(
                    kind='input',
                    subject=item['name'],
                    status=status,
                    observation=item,
                    location=item.get('location'),
                    reason=(
                        None if status == 'observed' else '输入类型或角色未知。'
                    ),
                )
            )
            if status == 'unknown':
                add_gap('input-contract-unknown', '输入类型或角色未知。', item)

    observations = model.get('observations')
    if not isinstance(observations, dict):
        add_gap('observations-missing', '语义模型缺少 observations 对象。')
    else:
        for field, kind in (
            ('shape_queries', 'shape'),
            ('byte_offset_calls', 'offset'),
        ):
            values = observations.get(field)
            if not isinstance(values, list):
                add_gap(f'{field}-missing', f'语义模型缺少 {field} 数组。')
                continue
            for value in values:
                if not isinstance(value, dict):
                    add_gap(f'{field}-invalid', f'{field} 条目无效。', value)
                    continue
                contracts.append(
                    _contract(
                        kind=kind,
                        subject=str(
                            value.get('query') or value.get('target') or field
                        ),
                        status='observed',
                        observation=value,
                        location=value.get('location'),
                    )
                )
        memory_ranges = observations.get('memory_ranges')
        if memory_ranges is not None:
            if not isinstance(memory_ranges, list):
                add_gap(
                    'memory-ranges-invalid',
                    '内存 bytes/offset 观察资料不是数组。',
                    memory_ranges,
                )
            else:
                for memory_range in memory_ranges:
                    if not isinstance(memory_range, dict):
                        add_gap(
                            'memory-range-invalid',
                            '内存 bytes/offset 观察条目无效。',
                            memory_range,
                        )
                        continue
                    memory_id = str(
                        memory_range.get('memory_range_id') or 'memory-range'
                    )
                    for field, kind, code, message in (
                        (
                            'bytes',
                            'memory-bytes',
                            'memory-bytes-unknown',
                            '内存 bytes 范围尚未证明。',
                        ),
                        (
                            'offset',
                            'memory-offset',
                            'memory-offset-unknown',
                            '内存 offset 范围尚未证明。',
                        ),
                        (
                            'capacity',
                            'memory-capacity',
                            'memory-capacity-unknown',
                            '内存容量、指针来源或生命周期尚未证明。',
                        ),
                    ):
                        evidence = memory_range.get(field)
                        status = (
                            'observed'
                            if isinstance(evidence, dict)
                            and evidence.get('status') == 'observed'
                            else 'unknown'
                        )
                        contracts.append(
                            _contract(
                                kind=kind,
                                subject=memory_id,
                                status=status,
                                observation=evidence or memory_range,
                                location=memory_range.get('location'),
                                reason=None
                                if status == 'observed'
                                else message,
                            )
                        )
                        if status == 'unknown':
                            add_gap(code, message, memory_range)
        launch_contracts = observations.get('launch_contracts')
        has_launches = isinstance(model.get('launches'), list) and bool(
            model.get('launches')
        )
        if launch_contracts is None:
            if has_launches:
                add_gap(
                    'launch-contracts-missing',
                    '语义模型包含 launch 但缺少 launch_contracts。',
                )
        elif not isinstance(launch_contracts, list):
            add_gap(
                'launch-contracts-invalid',
                'launch contract 观察资料不是数组。',
                launch_contracts,
            )
        else:
            for launch in launch_contracts:
                if not isinstance(launch, dict):
                    add_gap(
                        'launch-contract-invalid',
                        'launch contract 条目无效。',
                        launch,
                    )
                    continue
                launch_id = str(launch.get('launch_id') or 'launch-contract')
                geometry_status = (
                    'observed'
                    if launch.get('geometry_status') == 'observed'
                    else 'unknown'
                )
                contracts.append(
                    _contract(
                        kind='launch-geometry',
                        subject=launch_id,
                        status=geometry_status,
                        observation=launch,
                        location=launch.get('location'),
                        reason=(
                            None
                            if geometry_status == 'observed'
                            else 'launch grid/block 几何范围尚未证明。'
                        ),
                    )
                )
                geometry = launch.get('geometry')
                if isinstance(geometry, dict):
                    for axis, dimensions in (
                        ('grid', geometry.get('grid')),
                        ('block', geometry.get('block')),
                    ):
                        if not isinstance(dimensions, list):
                            add_gap(
                                'launch-dimensions-invalid',
                                f'launch {axis} 维度条目无效。',
                                launch,
                            )
                            continue
                        for index, dimension in enumerate(dimensions):
                            status = (
                                'observed'
                                if isinstance(dimension, dict)
                                and dimension.get('status') == 'observed'
                                else 'unknown'
                            )
                            contracts.append(
                                _contract(
                                    kind='launch-dimension',
                                    subject=f'{launch_id}:{axis}[{index}]',
                                    status=status,
                                    observation=dimension,
                                    location=launch.get('location'),
                                    reason=(
                                        None
                                        if status == 'observed'
                                        else 'launch 维度可能为零、负数或未知。'
                                    ),
                                )
                            )
                            if status == 'unknown':
                                add_gap(
                                    'launch-dimension-unknown',
                                    'launch 维度可能为零、负数或未知。',
                                    dimension,
                                )
                indices = launch.get('thread_indices')
                if not isinstance(indices, list):
                    add_gap(
                        'thread-indices-missing',
                        'launch contract 缺少 thread_indices 数组。',
                        launch,
                    )
                    indices = []
                for index in indices:
                    if not isinstance(index, dict):
                        add_gap(
                            'thread-index-invalid',
                            'thread/block index 条目无效。',
                            index,
                        )
                        continue
                    status = (
                        'observed'
                        if index.get('status') == 'observed'
                        else 'unknown'
                    )
                    contracts.append(
                        _contract(
                            kind='thread-index',
                            subject=f'{launch_id}:{index.get("name", "unknown")}',
                            status=status,
                            observation=index,
                            location=launch.get('location'),
                            reason=(
                                None
                                if status == 'observed'
                                else 'thread/block index 与 launch geometry 的覆盖关系尚未证明。'
                            ),
                        )
                    )
                    if status == 'unknown':
                        add_gap(
                            'thread-index-unknown',
                            'thread/block index 与 launch geometry 的覆盖关系尚未证明。',
                            index,
                        )
        dependency_closure = observations.get('dependency_closure')
        has_dependencies = isinstance(model.get('dependencies'), list) and bool(
            model.get('dependencies')
        )
        if dependency_closure is None:
            if has_dependencies:
                add_gap(
                    'dependency-closure-missing',
                    '语义模型包含依赖但缺少 dependency_closure。',
                )
        elif not isinstance(dependency_closure, dict):
            add_gap(
                'dependency-closure-invalid',
                'dependency closure 观察资料无效。',
                dependency_closure,
            )
        else:
            closure_status = (
                'observed'
                if dependency_closure.get('status') == 'observed'
                else 'unknown'
            )
            contracts.append(
                _contract(
                    kind='dependency-closure',
                    subject='dependency-closure',
                    status=closure_status,
                    observation=dependency_closure,
                    location=None,
                    reason=(
                        None
                        if closure_status == 'observed'
                        else '依赖传递闭包尚未完整解析。'
                    ),
                )
            )
            if closure_status == 'unknown':
                add_gap(
                    'dependency-closure-unknown',
                    '依赖传递闭包尚未完整解析。',
                    dependency_closure,
                )
            nodes = dependency_closure.get('nodes')
            if not isinstance(nodes, list):
                add_gap(
                    'dependency-nodes-missing',
                    'dependency closure 缺少 nodes 数组。',
                    dependency_closure,
                )
                nodes = []
            for node in nodes:
                if not isinstance(node, dict):
                    add_gap(
                        'dependency-node-invalid',
                        'dependency closure node 无效。',
                        node,
                    )
                    continue
                target = str(node.get('target') or 'unknown')
                status = (
                    'observed'
                    if node.get('status') == 'observed'
                    else 'unknown'
                )
                contracts.append(
                    _contract(
                        kind='dependency-node',
                        subject=target,
                        status=status,
                        observation=node,
                        location=None,
                        reason=(
                            None
                            if status == 'observed'
                            else str(
                                node.get('reason') or '依赖节点仍包含未决契约。'
                            )
                        ),
                    )
                )
                if status == 'unknown':
                    add_gap(
                        'dependency-node-unknown',
                        '依赖节点仍包含未决契约。',
                        node,
                    )
            boundaries = dependency_closure.get('external_boundaries')
            if not isinstance(boundaries, list):
                add_gap(
                    'external-boundaries-missing',
                    'dependency closure 缺少 external_boundaries 数组。',
                    dependency_closure,
                )
                boundaries = []
            for boundary in boundaries:
                if not isinstance(boundary, dict):
                    add_gap(
                        'external-boundary-invalid',
                        'external boundary 条目无效。',
                        boundary,
                    )
                    continue
                target = str(boundary.get('target') or 'unknown')
                status = (
                    'observed'
                    if boundary.get('status') == 'observed'
                    else 'unknown'
                )
                contracts.append(
                    _contract(
                        kind='external-boundary',
                        subject=target,
                        status=status,
                        observation=boundary,
                        location=None,
                        reason=(
                            None
                            if status == 'observed'
                            else '外部 public contract 尚未完整闭合。'
                        ),
                    )
                )
                if status == 'unknown':
                    add_gap(
                        'external-boundary-unknown',
                        '外部 public contract 尚未完整闭合。',
                        boundary,
                    )
        dtype = observations.get('dtype')
        if not isinstance(dtype, dict):
            add_gap('dtype-observation-missing', 'dtype 观察资料缺失。')
        else:
            dtype_status = (
                'observed' if dtype.get('status') == 'observed' else 'unknown'
            )
            contracts.append(
                _contract(
                    kind='dtype',
                    subject='dtype',
                    status=dtype_status,
                    observation=dtype,
                    location=dtype.get('location'),
                    reason=(
                        None
                        if dtype_status == 'observed'
                        else str(dtype.get('reason') or 'dtype 未绑定。')
                    ),
                )
            )
            if dtype_status == 'unknown':
                add_gap(
                    'dtype-observation-unknown',
                    str(dtype.get('reason') or 'dtype 未绑定。'),
                    dtype,
                )
        integer_operations = observations.get('integer_operations')
        if integer_operations is not None:
            if not isinstance(integer_operations, list):
                add_gap(
                    'integer-operations-invalid',
                    '整数运算观察资料不是数组。',
                    integer_operations,
                )
            else:
                for operation in integer_operations:
                    if not isinstance(operation, dict):
                        add_gap(
                            'integer-operation-invalid',
                            '整数运算观察条目无效。',
                            operation,
                        )
                        continue
                    status = (
                        'observed'
                        if operation.get('status') == 'observed'
                        else 'unknown'
                    )
                    contracts.append(
                        _contract(
                            kind='integer-range',
                            subject=str(
                                operation.get('operator') or 'integer-operation'
                            ),
                            status=status,
                            observation=operation,
                            location=operation.get('location'),
                            reason=(
                                None
                                if status == 'observed'
                                else '整数运算的类型域或范围尚未证明。'
                            ),
                        )
                    )
                    if status == 'unknown':
                        add_gap(
                            'integer-range-unknown',
                            '整数运算的类型域或范围尚未证明。',
                            operation,
                        )
        loop_summaries = observations.get('loop_summaries')
        has_loops = any(
            isinstance(condition, dict)
            and condition.get('kind') in {'for', 'while', 'do', 'range'}
            for condition in model.get('conditions', [])
        )
        if loop_summaries is None:
            if has_loops:
                add_gap(
                    'loop-summaries-missing',
                    '语义模型包含循环但缺少 loop_summaries。',
                )
        elif not isinstance(loop_summaries, list):
            add_gap(
                'loop-summaries-invalid',
                '循环摘要观察资料不是数组。',
                loop_summaries,
            )
        else:
            for loop in loop_summaries:
                if not isinstance(loop, dict):
                    add_gap('loop-summary-invalid', '循环摘要条目无效。', loop)
                    continue
                loop_id = str(loop.get('loop_id') or 'loop-summary')
                bound = loop.get('iteration_bound')
                bound_status = (
                    'observed'
                    if isinstance(bound, dict)
                    and bound.get('status') == 'observed'
                    else 'unknown'
                )
                contracts.append(
                    _contract(
                        kind='loop-bound',
                        subject=loop_id,
                        status=bound_status,
                        observation=loop,
                        location=loop.get('location'),
                        reason=(
                            None
                            if bound_status == 'observed'
                            else '循环有限迭代上界尚未证明。'
                        ),
                    )
                )
                if bound_status == 'unknown':
                    add_gap(
                        'loop-bound-unknown',
                        '循环有限迭代上界尚未证明。',
                        loop,
                    )
                invariants = loop.get('invariants')
                if not isinstance(invariants, list):
                    add_gap(
                        'loop-invariants-missing',
                        '循环摘要缺少 invariants 数组。',
                        loop,
                    )
                    continue
                for invariant in invariants:
                    if not isinstance(invariant, dict):
                        add_gap(
                            'loop-invariant-invalid',
                            '循环不变量条目无效。',
                            invariant,
                        )
                        continue
                    invariant_status = (
                        'observed'
                        if invariant.get('status') == 'observed'
                        else 'unknown'
                    )
                    contracts.append(
                        _contract(
                            kind='loop-invariant',
                            subject=f'{loop_id}:{invariant.get("kind", "unknown")}',
                            status=invariant_status,
                            observation=invariant,
                            location=loop.get('location'),
                            reason=(
                                None
                                if invariant_status == 'observed'
                                else '循环归纳不变量尚未证明。'
                            ),
                        )
                    )
                    if invariant_status == 'unknown':
                        add_gap(
                            'loop-invariant-unknown',
                            '循环归纳不变量尚未证明。',
                            invariant,
                        )

    for field, kind, reason in (
        ('dependencies', 'call', '调用目标或参数契约未完全绑定。'),
        ('conditions', 'control-flow', '分支条件尚未形成全路径覆盖契约。'),
        (
            'memory_operations',
            'memory',
            '内存 bytes、offset 或生命周期契约尚未证明。',
        ),
        ('launches', 'launch', 'launch 配置和参数契约尚未证明。'),
    ):
        values = model.get(field)
        if not isinstance(values, list):
            add_gap(f'{field}-missing', f'语义模型缺少 {field} 数组。')
            continue
        for value in values:
            if not isinstance(value, dict):
                add_gap(f'{field}-invalid', f'{field} 条目无效。', value)
                continue
            condition_expression = value.get('expression')
            condition_supported = (
                field == 'conditions'
                and _structured_expression(condition_expression)
            )
            constant_value = (
                _constant_bool(condition_expression)
                if field == 'conditions'
                else None
            )
            condition_status = 'observed' if condition_supported else 'unknown'
            if field == 'conditions' and condition_status == 'observed':
                value = {**value, 'constant_value': constant_value}
            contracts.append(
                _contract(
                    kind=kind,
                    subject=str(
                        value.get('target')
                        or value.get('kernel')
                        or value.get('condition_id')
                        or kind
                    ),
                    status=(
                        'observed'
                        if field == 'dependencies'
                        and value.get('resolved') is True
                        and value.get('contract_status') == 'observed'
                        else condition_status
                        if field == 'conditions'
                        else 'unknown'
                    ),
                    observation=value,
                    location=value.get('location'),
                    reason=(
                        None
                        if (
                            field == 'dependencies'
                            and value.get('resolved') is True
                            and value.get('contract_status') == 'observed'
                        )
                        or (
                            field == 'conditions'
                            and condition_status == 'observed'
                        )
                        else reason
                    ),
                )
            )
            if not (
                (
                    field == 'dependencies'
                    and value.get('resolved') is True
                    and value.get('contract_status') == 'observed'
                )
                or (field == 'conditions' and condition_status == 'observed')
            ):
                add_gap(f'{kind}-contract-unknown', reason, value)

    facts = semantic.get('facts')
    cast_count = facts.get('cast_count', 0) if isinstance(facts, dict) else 0
    casts = facts.get('casts') if isinstance(facts, dict) else None
    if isinstance(casts, list) and casts:
        for cast in casts:
            if not isinstance(cast, dict):
                add_gap(
                    'cast-contract-unknown',
                    '类型转换记录无效。',
                    cast,
                )
                continue
            status = _cast_status(cast)
            contracts.append(
                _contract(
                    kind='cast',
                    subject=str(cast.get('cast_kind') or 'type-conversion'),
                    status=status,
                    observation=cast,
                    location=cast.get('location'),
                    reason=(
                        None
                        if status == 'observed'
                        else '类型转换尚未绑定范围和目标类型契约。'
                    ),
                )
            )
            if status != 'observed':
                add_gap(
                    'cast-contract-unknown',
                    '类型转换尚未绑定范围和目标类型契约。',
                    cast,
                )
    elif isinstance(cast_count, int) and cast_count:
        contracts.append(
            _contract(
                kind='cast',
                subject='type-conversion',
                status='unknown',
                observation={'count': cast_count},
                location=None,
                reason='类型转换尚未绑定范围和目标类型契约。',
            )
        )
        add_gap('cast-contract-unknown', '类型转换尚未绑定范围和目标类型契约。')
    contracts.sort(key=lambda item: str(item['contract_id']))
    gaps.sort(key=lambda item: str(item['gap_id']))
    return contracts, gaps


def _load_bundle(
    *, directory: Path, project_root: Path
) -> BoundaryContractBundle:
    manifest_path = directory / _MANIFEST
    record_path = directory / _RECORD
    manifest = _read(manifest_path, '边界契约 manifest')
    record = _read(record_path, '边界契约记录')
    if set(manifest) != {
        'schema_version',
        'contract_id',
        'semantic',
        'record',
    }:
        raise BoundaryContractError('边界契约 manifest 字段无效')
    if manifest.get('schema_version') != CONTRACT_SCHEMA_VERSION:
        raise BoundaryContractError('边界契约 manifest 版本无效')
    semantic = manifest.get('semantic')
    summary = manifest.get('record')
    if not isinstance(semantic, dict) or not isinstance(summary, dict):
        raise BoundaryContractError('边界契约 manifest 结构无效')
    if _sha256(record_path) != summary.get('sha256'):
        raise BoundaryContractError('边界契约记录哈希不一致')
    semantic_path = _path(
        project_root, str(semantic.get('path')), '语义 artifact'
    )
    if _sha256(semantic_path) != semantic.get('sha256'):
        raise BoundaryContractError('语义 artifact 发生变化')
    expected_contracts, expected_gaps = _extract_contracts(
        _read(semantic_path, '语义 artifact'), semantic_path=semantic_path
    )
    expected_record = {
        'schema_version': CONTRACT_SCHEMA_VERSION,
        'semantic': semantic,
        'contracts': expected_contracts,
        'gaps': expected_gaps,
        'readiness': 'with_gaps' if expected_gaps else 'complete',
    }
    if record != expected_record:
        raise BoundaryContractError('边界契约记录与语义 artifact 不一致')
    identity = {
        'semantic': semantic,
        'contracts': expected_contracts,
        'gaps': expected_gaps,
        'readiness': expected_record['readiness'],
    }
    contract_id = manifest.get('contract_id')
    expected_id = (
        'contracts-' + hashlib.sha256(_canonical(identity)).hexdigest()[:24]
    )
    if contract_id != expected_id or directory.name != contract_id:
        raise BoundaryContractError('边界契约稳定身份不一致')
    counts = {
        'contract_count': len(expected_contracts),
        'observed_count': sum(
            item['status'] == 'observed' for item in expected_contracts
        ),
        'unknown_count': sum(
            item['status'] == 'unknown' for item in expected_contracts
        ),
        'gap_count': len(expected_gaps),
        'readiness': expected_record['readiness'],
    }
    if summary.get('path') != _RECORD.as_posix() or summary.get(
        'sha256'
    ) != _sha256(record_path):
        raise BoundaryContractError('边界契约摘要无效')
    for field, value in counts.items():
        if summary.get(field) != value:
            raise BoundaryContractError(f'边界契约摘要的 {field} 不一致')
    return BoundaryContractBundle(
        contract_id=str(contract_id),
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        record_sha256=_sha256(record_path),
        **counts,
    )


def prepare_boundary_contracts(
    *, project_root: Path, semantic: Path
) -> BoundaryContractBundle:
    root = project_root.resolve()
    semantic_path = _path(root, str(semantic), '语义 artifact')
    semantic_ref = {
        'path': semantic_path.relative_to(root).as_posix(),
        'sha256': _sha256(semantic_path),
    }
    contracts, gaps = _extract_contracts(
        _read(semantic_path, '语义 artifact'), semantic_path=semantic_path
    )
    readiness = 'with_gaps' if gaps else 'complete'
    identity = {
        'semantic': semantic_ref,
        'contracts': contracts,
        'gaps': gaps,
        'readiness': readiness,
    }
    contract_id = (
        'contracts-' + hashlib.sha256(_canonical(identity)).hexdigest()[:24]
    )
    root_directory = root / '.workspace' / 'boundary-contracts'
    root_directory.mkdir(parents=True, exist_ok=True)
    directory = root_directory / contract_id
    if directory.exists():
        return _load_bundle(directory=directory, project_root=root)
    temporary = Path(
        tempfile.mkdtemp(prefix='.boundary-contracts.', dir=root_directory)
    )
    try:
        record = {
            'schema_version': CONTRACT_SCHEMA_VERSION,
            'semantic': semantic_ref,
            'contracts': contracts,
            'gaps': gaps,
            'readiness': readiness,
        }
        record_path = temporary / _RECORD
        record_path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        manifest = {
            'schema_version': CONTRACT_SCHEMA_VERSION,
            'contract_id': contract_id,
            'semantic': semantic_ref,
            'record': {
                'path': _RECORD.as_posix(),
                'sha256': _sha256(record_path),
                'contract_count': len(contracts),
                'observed_count': sum(
                    item['status'] == 'observed' for item in contracts
                ),
                'unknown_count': sum(
                    item['status'] == 'unknown' for item in contracts
                ),
                'gap_count': len(gaps),
                'readiness': readiness,
            },
        }
        (temporary / _MANIFEST).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        temporary.rename(directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return _load_bundle(directory=directory, project_root=root)
