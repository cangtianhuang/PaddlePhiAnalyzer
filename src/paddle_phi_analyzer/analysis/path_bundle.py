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

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from z3 import Bool, Int, Not, Solver, get_version_string, sat, unknown

from ..frontend.workspace import AnalysisTarget
from .boundary_condition_bundle import BoundaryConditionBundle

PATH_SCHEMA_VERSION = 1
PATH_RULE_SET = 'load-kernel-v1'
_RECORD = Path('paths.json')
_MANIFEST = Path('paths-manifest.json')
_SHA256 = re.compile(r'^[0-9a-f]{64}$')
_MANIFEST_FIELDS = {
    'schema_version',
    'run_id',
    'target_id',
    'paddle_commit',
    'rule_set',
    'boundary_condition_evidence_id',
    'boundary_condition_manifest_sha256',
    'boundary_condition_record_sha256',
    'record',
}
_SUMMARY_FIELDS = {
    'path',
    'sha256',
    'readiness',
    'solver_engine',
    'path_count',
    'rejected_path_count',
    'unknown_path_count',
    'upstream_gap_count',
    'new_gap_count',
    'gap_count',
}


class PathBundleError(ValueError):
    pass


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(',', ':'), sort_keys=True
    ).encode()


def _stable_id(prefix: str, value: object) -> str:
    return prefix + hashlib.sha256(_canonical_json(value)).hexdigest()[:16]


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise PathBundleError(f'无法读取路径资料文件：{path}') from error


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload: Any = json.loads(path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        json.JSONDecodeError,
        OSError,
        UnicodeError,
    ) as error:
        raise PathBundleError(f'无法读取{label}：{path}') from error
    if not isinstance(payload, dict):
        raise PathBundleError(f'{label}根节点必须是对象')
    return payload


def _required_list(
    payload: dict[str, Any], field: str, label: str
) -> list[Any]:
    value = payload.get(field)
    if not isinstance(value, list):
        raise PathBundleError(f'{label}缺少数组字段 {field}')
    return value


def _check_target(target: AnalysisTarget) -> None:
    identity = (
        target.kernel_name,
        target.backend,
        target.layout,
        target.dtype,
        target.entry,
    )
    expected = ('load', 'GPU', 'ALL_LAYOUT', 'float', 'phi::LoadKernel')
    if identity != expected:
        raise PathBundleError(
            'load-kernel-v1 只适用于 load/GPU/ALL_LAYOUT/float/phi::LoadKernel'
        )


def _solver_result(constraints: list[object]) -> str:
    solver = Solver()
    solver.set(timeout=1000)
    solver.add(*constraints)
    result = solver.check()
    if result == sat:
        return 'sat'
    if result == unknown:
        return 'unknown'
    return 'unsat'


def _missing_gap(kind: str, value: str) -> dict[str, str]:
    payload = {
        'scope_id': 'entry',
        'code': 'path-rule-input-missing',
        'message': f'路径规则需要的{kind}没有出现在边界条件资料中：{value}',
        'required_kind': kind,
        'required_value': value,
    }
    return {'gap_id': _stable_id('gap-', payload), **payload}


def _compose_record(
    *,
    run_directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    boundary_condition_bundle: BoundaryConditionBundle,
) -> dict[str, object]:
    _check_target(target)
    boundary_path = (
        boundary_condition_bundle.directory / 'boundary-conditions.json'
    )
    if _sha256(boundary_path) != boundary_condition_bundle.record_sha256:
        raise PathBundleError('边界条件记录发生变化')
    boundary = _read_json(boundary_path, '边界条件记录')
    conditions = _required_list(boundary, 'conditions', '边界条件记录')
    bindings = _required_list(boundary, 'bindings', '边界条件记录')
    upstream_gaps = _required_list(boundary, 'gaps', '边界条件记录')
    if not all(isinstance(item, dict) for item in conditions):
        raise PathBundleError('边界条件条目无效')
    if not all(isinstance(item, dict) for item in bindings):
        raise PathBundleError('调用对应条目无效')
    if not all(isinstance(item, dict) for item in upstream_gaps):
        raise PathBundleError('上游缺口条目无效')

    conditions_by_expression: dict[str, list[dict[str, Any]]] = {}
    for item in conditions:
        expression = item.get('expression')
        if isinstance(expression, str):
            conditions_by_expression.setdefault(expression, []).append(item)
    bindings_by_function = {
        str(item.get('function')): item
        for item in bindings
        if isinstance(item.get('function'), str)
    }
    gaps_by_condition: dict[str, list[str]] = {}
    gaps_by_scope: dict[str, list[str]] = {}
    for item in upstream_gaps:
        gap_id = item.get('gap_id')
        if not isinstance(gap_id, str):
            raise PathBundleError('上游缺口缺少编号')
        condition_id = item.get('condition_id')
        scope_id = item.get('scope_id')
        if isinstance(condition_id, str):
            gaps_by_condition.setdefault(condition_id, []).append(gap_id)
        if isinstance(scope_id, str):
            gaps_by_scope.setdefault(scope_id, []).append(gap_id)

    new_gap_by_key: dict[tuple[str, str], dict[str, str]] = {}

    def condition_ids(*expressions: str) -> list[str]:
        result = []
        for expression in expressions:
            matched = conditions_by_expression.get(expression, [])
            confirmed = [
                item for item in matched if item.get('status') == 'confirmed'
            ]
            if not confirmed:
                new_gap_by_key.setdefault(
                    ('condition', expression),
                    _missing_gap('已确认条件', expression),
                )
                continue
            result.extend(
                str(item['condition_id'])
                for item in confirmed
                if isinstance(item.get('condition_id'), str)
            )
        return sorted(set(result))

    def binding_ids(*functions: str) -> list[str]:
        result = []
        for function in functions:
            item = bindings_by_function.get(function)
            binding_id = item.get('binding_id') if item is not None else None
            if not isinstance(binding_id, str):
                new_gap_by_key.setdefault(
                    ('binding', function),
                    _missing_gap('调用对应', function),
                )
                continue
            result.append(binding_id)
        return sorted(set(result))

    def missing_condition_gap_ids(*expressions: str) -> list[str]:
        return sorted(
            {
                new_gap_by_key[('condition', expression)]['gap_id']
                for expression in expressions
                if ('condition', expression) in new_gap_by_key
            }
        )

    def blockers(
        *,
        unresolved_expressions: tuple[str, ...] = (),
        functions: tuple[str, ...] = (),
        extra: tuple[str, ...] = (),
    ) -> list[str]:
        result = list(extra)
        for expression in unresolved_expressions:
            matched = conditions_by_expression.get(expression, [])
            if not matched:
                gap = new_gap_by_key.setdefault(
                    ('condition', expression),
                    _missing_gap('条件', expression),
                )
                result.append(gap['gap_id'])
                continue
            for condition in matched:
                condition_id = condition.get('condition_id')
                if isinstance(condition_id, str):
                    result.extend(gaps_by_condition.get(condition_id, []))
        for function in functions:
            binding = bindings_by_function.get(function)
            if binding is None:
                gap = new_gap_by_key.setdefault(
                    ('binding', function),
                    _missing_gap('调用对应', function),
                )
                result.append(gap['gap_id'])
                continue
            scope_id = binding.get('callee_scope_id')
            if isinstance(scope_id, str):
                result.extend(gaps_by_scope.get(scope_id, []))
        return sorted(set(result))

    open_condition = condition_ids('std::ifstream(file_path, std::ios::binary)')
    output_condition = condition_ids('out != null')
    seek_condition = condition_ids('seek == -1 or seek >= 0')
    deserialize_condition = condition_ids(
        'seek != -1 => DeserializeFromStream(..., seek, shape)'
    )
    dtype_condition = condition_ids(
        'out_dtype = load_as_fp16 ? FLOAT16 : in_dtype'
    )
    cast_condition = condition_ids(
        'in_dtype != out_dtype => CastKernel(dev_ctx, *out, out_dtype, out)'
    )
    offset_condition = condition_ids(
        'byte_offset = seek * SizeOfType(data_type())'
    )
    shape_condition = condition_ids('tensor.Resize(make_ddim(shape))')
    byte_count_condition = condition_ids(
        'byte_count = numel() * SizeOfType(data_type())'
    )

    file_open = Bool('file_open')
    out_nonnull = Bool('out_nonnull')
    seek = Int('seek')
    needs_conversion = Bool('needs_conversion')

    file_guard = condition_ids(
        'file_open == false => reject before output access'
    )

    def step(
        order: int,
        action: str,
        result: str,
        *,
        condition_ids: list[str] | None = None,
        binding_ids: list[str] | None = None,
    ) -> dict[str, object]:
        return {
            'order': order,
            'action': action,
            'result': result,
            'condition_ids': condition_ids or [],
            'binding_ids': binding_ids or [],
        }

    raw_paths = [
        {
            'name': 'file-open-failure',
            'description': '文件没有成功打开，入口检查会在访问输出前拒绝。',
            'profile': {
                'file_open': False,
                'out_nonnull': None,
                'seek_mode': 'not_reached',
                'conversion': 'not_reached',
            },
            'constraint_text': ['file_open == false'],
            'solver_constraints': [Not(file_open)],
            'steps': [
                step(
                    1,
                    '用 file_path 打开二进制文件',
                    '文件流未打开',
                    condition_ids=open_condition,
                    binding_ids=binding_ids('std::ifstream::<constructor>'),
                ),
                step(2, '检查文件流', '提前拒绝', condition_ids=file_guard),
            ],
            'outcome': 'rejected' if file_guard else 'unknown',
            'terminal_reason': (
                '文件打开失败时，入口检查在访问输出前结束该路径。'
                if file_guard
                else '缺少文件打开失败后的拒绝条件。'
            ),
            'condition_ids': sorted(set(open_condition + file_guard)),
            'binding_ids': binding_ids('std::ifstream::<constructor>'),
            'blocking_gap_ids': blockers(
                functions=('std::ifstream::<constructor>',),
                extra=tuple(
                    missing_condition_gap_ids(
                        'file_open == false => reject before output access'
                    )
                ),
            ),
        },
        {
            'name': 'null-output',
            'description': '文件已打开，但输出指针为空。',
            'profile': {
                'file_open': True,
                'out_nonnull': False,
                'seek_mode': 'not_reached',
                'conversion': 'not_reached',
            },
            'constraint_text': ['file_open == true', 'out != null is false'],
            'solver_constraints': [file_open, Not(out_nonnull)],
            'steps': [
                step(1, '打开二进制文件', '继续', condition_ids=open_condition),
                step(
                    2,
                    '检查 out 是否为空',
                    '提前拒绝',
                    condition_ids=output_condition,
                ),
            ],
            'outcome': 'rejected' if output_condition else 'unknown',
            'terminal_reason': (
                '入口在反序列化前拒绝空输出指针。'
                if output_condition
                else '缺少空输出拒绝条件，不能确认该路径如何结束。'
            ),
            'condition_ids': sorted(set(open_condition + output_condition)),
            'binding_ids': binding_ids('std::ifstream::<constructor>'),
            'blocking_gap_ids': missing_condition_gap_ids('out != null'),
        },
        {
            'name': 'invalid-seek',
            'description': '输出有效，但 seek 既不是 -1，也小于 0。',
            'profile': {
                'file_open': True,
                'out_nonnull': True,
                'seek_mode': 'invalid_negative',
                'conversion': 'not_reached',
            },
            'constraint_text': [
                'file_open == true',
                'out != null',
                'seek != -1',
                'seek < 0',
            ],
            'solver_constraints': [
                file_open,
                out_nonnull,
                seek != -1,
                seek < 0,
            ],
            'steps': [
                step(1, '检查 out', '继续', condition_ids=output_condition),
                step(
                    2,
                    '进入带偏移读取分支',
                    '继续',
                    condition_ids=seek_condition,
                ),
                step(
                    3,
                    '检查 seek 非负',
                    '提前拒绝',
                    condition_ids=seek_condition,
                ),
            ],
            'outcome': (
                'rejected' if output_condition and seek_condition else 'unknown'
            ),
            'terminal_reason': (
                '入口在反序列化前拒绝非法负偏移。'
                if output_condition and seek_condition
                else '缺少输出或偏移拒绝条件，不能确认该路径如何结束。'
            ),
            'condition_ids': sorted(set(output_condition + seek_condition)),
            'binding_ids': [],
            'blocking_gap_ids': missing_condition_gap_ids(
                'out != null', 'seek == -1 or seek >= 0'
            ),
        },
    ]

    common_unknown = (
        'required_file_bytes <= available_file_bytes',
        'numel * element_size fits size_t',
        'all output allocation and copy sizes are valid',
    )
    shaped_unknown = (
        'seek * element_size fits size_t and stream offset',
        'all shape dimensions and numel are valid',
    )
    conversion_unknown = (
        'CastCUDAKernel completes for the selected dtype and size',
    )
    read_functions = (
        'DeserializeFromStream',
        'TensorFromStream',
        'read',
        'resize',
    )

    for name, seek_mode, conversion in (
        ('full-record-no-conversion', 'full_record', False),
        ('full-record-conversion', 'full_record', True),
        ('shaped-no-conversion', 'shaped', False),
        ('shaped-conversion', 'shaped', True),
    ):
        shaped = seek_mode == 'shaped'
        constraints = [file_open, out_nonnull]
        constraint_text = ['file_open == true', 'out != null']
        if shaped:
            constraints.append(seek >= 0)
            constraint_text.append('seek >= 0')
        else:
            constraints.append(seek == -1)
            constraint_text.append('seek == -1')
        constraints.append(
            needs_conversion if conversion else Not(needs_conversion)
        )
        constraint_text.append(
            'in_dtype != out_dtype' if conversion else 'in_dtype == out_dtype'
        )
        path_conditions = [
            *open_condition,
            *output_condition,
            *seek_condition,
            *dtype_condition,
            *cast_condition,
        ]
        if shaped:
            path_conditions.extend(
                [
                    *deserialize_condition,
                    *offset_condition,
                    *shape_condition,
                    *byte_count_condition,
                ]
            )
        path_functions = [*read_functions]
        if conversion:
            path_functions.extend(('CastKernel', 'CastCUDAKernel'))
        path_blockers = blockers(
            unresolved_expressions=(
                *common_unknown,
                *(shaped_unknown if shaped else ()),
                *(conversion_unknown if conversion else ()),
            ),
            functions=tuple(path_functions),
            extra=tuple(
                missing_condition_gap_ids(
                    'std::ifstream(file_path, std::ios::binary)',
                    'out != null',
                    'seek == -1 or seek >= 0',
                    'out_dtype = load_as_fp16 ? FLOAT16 : in_dtype',
                    'in_dtype != out_dtype => CastKernel(dev_ctx, *out, out_dtype, out)',
                    *(
                        (
                            'seek != -1 => DeserializeFromStream(..., seek, shape)',
                            'byte_offset = seek * SizeOfType(data_type())',
                            'tensor.Resize(make_ddim(shape))',
                            'byte_count = numel() * SizeOfType(data_type())',
                        )
                        if shaped
                        else ()
                    ),
                )
            ),
        )
        steps = [
            step(
                1,
                '检查文件和输出',
                '继续',
                condition_ids=sorted(set(open_condition + output_condition)),
            ),
            step(
                2,
                '按 seek 选择反序列化方式',
                '带 shape 和偏移读取' if shaped else '读取完整记录',
                condition_ids=sorted(
                    set(
                        seek_condition
                        + (deserialize_condition if shaped else [])
                    )
                ),
                binding_ids=binding_ids('DeserializeFromStream'),
            ),
            step(
                3,
                '计算并读取 Tensor 数据',
                '存在尚未确认的大小、文件范围或调用行为',
                condition_ids=sorted(
                    set(
                        (offset_condition + shape_condition if shaped else [])
                        + byte_count_condition
                    )
                ),
                binding_ids=binding_ids('TensorFromStream', 'read', 'resize'),
            ),
            step(
                4,
                '比较输入和输出类型',
                '需要转换' if conversion else '不需要转换',
                condition_ids=sorted(set(dtype_condition + cast_condition)),
                binding_ids=binding_ids('dtype'),
            ),
        ]
        if conversion:
            steps.append(
                step(
                    5,
                    '执行 GPU 类型转换',
                    '底层转换仍未确认',
                    binding_ids=binding_ids('CastKernel', 'CastCUDAKernel'),
                )
            )
        raw_paths.append(
            {
                'name': name,
                'description': (
                    ('带 shape 和偏移读取' if shaped else '读取完整记录')
                    + (
                        '，随后执行类型转换。'
                        if conversion
                        else '，不执行类型转换。'
                    )
                ),
                'profile': {
                    'file_open': True,
                    'out_nonnull': True,
                    'seek_mode': seek_mode,
                    'conversion': 'required' if conversion else 'skipped',
                },
                'constraint_text': constraint_text,
                'solver_constraints': constraints,
                'steps': steps,
                'outcome': 'unknown',
                'terminal_reason': '读取或转换仍受明确缺口阻塞，不能得到分类结论。',
                'condition_ids': sorted(set(path_conditions)),
                'binding_ids': binding_ids(*path_functions, 'dtype'),
                'blocking_gap_ids': path_blockers,
            }
        )

    paths = []
    for item in raw_paths:
        constraints = item.pop('solver_constraints')
        constraint_text = item.pop('constraint_text')
        payload = {
            **item,
            'constraints': constraint_text,
            'solver_result': _solver_result(constraints),
            'classification': None,
        }
        paths.append(
            {
                'path_id': _stable_id(
                    'path-',
                    {
                        'rule_set': PATH_RULE_SET,
                        'name': payload['name'],
                        'profile': payload['profile'],
                        'constraints': constraint_text,
                    },
                ),
                **payload,
            }
        )
    paths.sort(key=lambda item: str(item['path_id']))
    new_gaps = sorted(new_gap_by_key.values(), key=lambda item: item['gap_id'])
    gaps = sorted(
        [*upstream_gaps, *new_gaps], key=lambda item: str(item['gap_id'])
    )
    return {
        'schema_version': PATH_SCHEMA_VERSION,
        'run_id': run_directory.name,
        'target_id': target.target_id,
        'paddle_commit': paddle_commit,
        'entry': target.entry,
        'rule_set': PATH_RULE_SET,
        'readiness': 'with_gaps' if gaps else 'complete',
        'solver': {
            'engine': 'z3',
            'version': get_version_string(),
            'timeout_ms': 1000,
        },
        'paths': paths,
        'upstream_gaps': upstream_gaps,
        'new_gaps': new_gaps,
        'gaps': gaps,
        'classification': None,
    }


@dataclass(frozen=True)
class PathBundle:
    directory: Path
    manifest: Path
    manifest_sha256: str
    record_sha256: str
    readiness: str
    solver_engine: str
    path_count: int
    rejected_path_count: int
    unknown_path_count: int
    upstream_gap_count: int
    new_gap_count: int
    gap_count: int

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'record_sha256': self.record_sha256,
            'readiness': self.readiness,
            'solver_engine': self.solver_engine,
            'path_count': self.path_count,
            'rejected_path_count': self.rejected_path_count,
            'unknown_path_count': self.unknown_path_count,
            'upstream_gap_count': self.upstream_gap_count,
            'new_gap_count': self.new_gap_count,
            'gap_count': self.gap_count,
        }


def _summary(record: dict[str, Any], record_sha256: str) -> dict[str, object]:
    paths = _required_list(record, 'paths', '路径记录')
    upstream = _required_list(record, 'upstream_gaps', '路径记录')
    new_gaps = _required_list(record, 'new_gaps', '路径记录')
    gaps = _required_list(record, 'gaps', '路径记录')
    solver = record.get('solver')
    if not isinstance(solver, dict):
        raise PathBundleError('路径记录缺少求解器信息')
    return {
        'path': _RECORD.as_posix(),
        'sha256': record_sha256,
        'readiness': record.get('readiness'),
        'solver_engine': solver.get('engine'),
        'path_count': len(paths),
        'rejected_path_count': sum(
            item.get('outcome') == 'rejected'
            for item in paths
            if isinstance(item, dict)
        ),
        'unknown_path_count': sum(
            item.get('outcome') == 'unknown'
            for item in paths
            if isinstance(item, dict)
        ),
        'upstream_gap_count': len(upstream),
        'new_gap_count': len(new_gaps),
        'gap_count': len(gaps),
    }


def prepare_path_bundle(
    *,
    project_root: Path,
    run_directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    boundary_condition_bundle: BoundaryConditionBundle,
    boundary_condition_evidence_id: str,
) -> PathBundle:
    directory = run_directory / 'paths'
    arguments = {
        'project_root': project_root,
        'run_directory': run_directory,
        'target': target,
        'paddle_commit': paddle_commit,
        'boundary_condition_bundle': boundary_condition_bundle,
        'boundary_condition_evidence_id': boundary_condition_evidence_id,
    }
    if directory.exists():
        return load_path_bundle(directory=directory, **arguments)
    record = _compose_record(
        run_directory=run_directory,
        target=target,
        paddle_commit=paddle_commit,
        boundary_condition_bundle=boundary_condition_bundle,
    )
    temporary = Path(tempfile.mkdtemp(prefix='.paths.', dir=run_directory))
    try:
        record_path = temporary / _RECORD
        _write_json(record_path, record)
        manifest = {
            'schema_version': PATH_SCHEMA_VERSION,
            'run_id': run_directory.name,
            'target_id': target.target_id,
            'paddle_commit': paddle_commit,
            'rule_set': PATH_RULE_SET,
            'boundary_condition_evidence_id': boundary_condition_evidence_id,
            'boundary_condition_manifest_sha256': (
                boundary_condition_bundle.manifest_sha256
            ),
            'boundary_condition_record_sha256': (
                boundary_condition_bundle.record_sha256
            ),
            'record': _summary(record, _sha256(record_path)),
        }
        _write_json(temporary / _MANIFEST, manifest)
        temporary.rename(directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return load_path_bundle(directory=directory, **arguments)


def load_path_bundle(
    *,
    project_root: Path,
    directory: Path,
    run_directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    boundary_condition_bundle: BoundaryConditionBundle,
    boundary_condition_evidence_id: str,
) -> PathBundle:
    manifest_path = directory / _MANIFEST
    record_path = directory / _RECORD
    manifest = _read_json(manifest_path, '路径 manifest')
    record = _read_json(record_path, '路径记录')
    if set(manifest) != _MANIFEST_FIELDS or manifest.get('schema_version') != 1:
        raise PathBundleError('路径 manifest 字段或版本无效')
    expected = {
        'run_id': run_directory.name,
        'target_id': target.target_id,
        'paddle_commit': paddle_commit,
        'rule_set': PATH_RULE_SET,
        'boundary_condition_evidence_id': boundary_condition_evidence_id,
        'boundary_condition_manifest_sha256': (
            boundary_condition_bundle.manifest_sha256
        ),
        'boundary_condition_record_sha256': (
            boundary_condition_bundle.record_sha256
        ),
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise PathBundleError(f'路径 manifest 的 {field} 不一致')
    if _SHA256.fullmatch(boundary_condition_evidence_id) is None:
        raise PathBundleError('边界条件证据编号无效')
    recomposed = _compose_record(
        run_directory=run_directory,
        target=target,
        paddle_commit=paddle_commit,
        boundary_condition_bundle=boundary_condition_bundle,
    )
    if record != recomposed:
        raise PathBundleError('路径记录与边界条件资料不一致')
    summary = manifest.get('record')
    if not isinstance(summary, dict) or set(summary) != _SUMMARY_FIELDS:
        raise PathBundleError('路径记录摘要无效')
    actual_summary = _summary(record, _sha256(record_path))
    if summary != actual_summary:
        raise PathBundleError('路径记录或摘要发生变化')
    if record.get('readiness') not in {'complete', 'with_gaps'}:
        raise PathBundleError('路径资料完整度无效')
    if record.get('classification') is not None:
        raise PathBundleError('路径阶段不能写入分类')
    return PathBundle(
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        record_sha256=str(actual_summary['sha256']),
        readiness=str(actual_summary['readiness']),
        solver_engine=str(actual_summary['solver_engine']),
        path_count=int(actual_summary['path_count']),
        rejected_path_count=int(actual_summary['rejected_path_count']),
        unknown_path_count=int(actual_summary['unknown_path_count']),
        upstream_gap_count=int(actual_summary['upstream_gap_count']),
        new_gap_count=int(actual_summary['new_gap_count']),
        gap_count=int(actual_summary['gap_count']),
    )
