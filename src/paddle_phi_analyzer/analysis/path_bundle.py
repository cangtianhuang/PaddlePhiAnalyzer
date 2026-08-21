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

"""Persistent, Kernel-independent path evidence."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..frontend.workspace import AnalysisTarget
from .boundary_condition_bundle import BoundaryConditionBundle
from .generic_path import GenericPathError, compose_generic_path_record
from .rules import rule_pack_for_kernel

PATH_SCHEMA_VERSION = 1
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
        value: Any = json.loads(path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        OSError,
        UnicodeError,
        json.JSONDecodeError,
    ) as error:
        raise PathBundleError(f'无法读取{label}：{path}') from error
    if not isinstance(value, dict):
        raise PathBundleError(f'{label}根节点必须是对象')
    return value


def _list(record: dict[str, Any], field: str) -> list[Any]:
    value = record.get(field)
    if not isinstance(value, list):
        raise PathBundleError(f'路径记录缺少数组字段：{field}')
    return value


def _compose_record(
    *,
    run_directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    boundary_condition_bundle: BoundaryConditionBundle,
) -> dict[str, object]:
    try:
        return compose_generic_path_record(
            run_directory=run_directory,
            target=target,
            paddle_commit=paddle_commit,
            boundary_condition_bundle=boundary_condition_bundle,
        )
    except GenericPathError as error:
        raise PathBundleError(str(error)) from error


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
    paths = _list(record, 'paths')
    upstream = _list(record, 'upstream_gaps')
    new_gaps = _list(record, 'new_gaps')
    gaps = _list(record, 'gaps')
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
    rule_pack = rule_pack_for_kernel(target)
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
            'rule_set': rule_pack.rule_set,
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
    rule_pack = rule_pack_for_kernel(target)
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
        'rule_set': rule_pack.rule_set,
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
