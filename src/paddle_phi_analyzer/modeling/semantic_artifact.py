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

"""Persistent semantic artifacts bound to a normalized AST input."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..frontend.semantic_analysis import load_ast_artifact
from .contracts import ContractEvidenceError, load_contract_index
from .semantic_analysis import analyze_semantic_ast

SEMANTIC_ARTIFACT_SCHEMA_VERSION = 1
_RECORD = Path('semantic.json')
_MANIFEST = Path('semantic-manifest.json')


class SemanticArtifactError(ValueError):
    pass


@dataclass(frozen=True)
class SemanticArtifactBundle:
    artifact_id: str
    directory: Path
    manifest: Path
    semantic: Path
    manifest_sha256: str
    semantic_sha256: str
    ast_sha256: str
    source_sha256: str
    command_sha256: str
    entry: str | None
    entry_type: str | None
    target_dtype: str | None
    gap_count: int
    readiness: str
    from_cache: bool

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'artifact_id': self.artifact_id,
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'semantic': self.semantic.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'semantic_sha256': self.semantic_sha256,
            'ast_sha256': self.ast_sha256,
            'source_sha256': self.source_sha256,
            'command_sha256': self.command_sha256,
            'entry': self.entry,
            'entry_type': self.entry_type,
            'target_dtype': self.target_dtype,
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
        raise SemanticArtifactError(f'无法读取语义 artifact：{path}') from error


def _read(path: Path, label: str) -> dict[str, Any]:
    try:
        value: Any = json.loads(path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        OSError,
        UnicodeError,
        json.JSONDecodeError,
    ) as error:
        raise SemanticArtifactError(f'无法读取{label}：{path}') from error
    if not isinstance(value, dict):
        raise SemanticArtifactError(f'{label}根节点必须是对象')
    return value


def _project_path(root: Path, value: object, label: str) -> Path:
    if not isinstance(value, (str, Path)) or not value:
        raise SemanticArtifactError(f'{label}路径无效')
    candidate = Path(value)
    path = (
        (root / candidate).resolve()
        if not candidate.is_absolute()
        else candidate.resolve()
    )
    if not path.is_relative_to(root.resolve()):
        raise SemanticArtifactError(f'{label}必须位于 project-root 内')
    return path


def _semantic_payload(
    *,
    project_root: Path,
    ast_path: Path,
    entry: str | None,
    entry_type: str | None,
    target_dtype: str | None,
    contract_records: tuple[Path, ...] = (),
) -> tuple[dict[str, object], dict[str, str]]:
    unit = load_ast_artifact(ast_path)
    source = _project_path(project_root, unit.source, 'AST source')
    ast_sha256 = _sha256(ast_path)
    source_sha256 = _sha256(source)
    command_sha256 = hashlib.sha256(_canonical(list(unit.command))).hexdigest()
    try:
        contracts = load_contract_index(
            contract_records, project_root=project_root
        )
    except ContractEvidenceError as error:
        raise SemanticArtifactError(str(error)) from error
    result = analyze_semantic_ast(
        unit,
        project_root=project_root,
        entry=entry,
        entry_type=entry_type,
        target_dtype=target_dtype,
        contracts=contracts,
    )
    result['ast'] = {
        'path': ast_path.relative_to(project_root).as_posix(),
        'sha256': ast_sha256,
    }
    result['source_sha256'] = source_sha256
    result['command_sha256'] = command_sha256
    result['contract_sources'] = [dict(item) for item in contracts.sources]
    result['readiness'] = 'complete' if not result.get('gaps') else 'with_gaps'
    refs = {
        'ast_sha256': ast_sha256,
        'source_sha256': source_sha256,
        'command_sha256': command_sha256,
    }
    return result, refs


def _identity(
    payload: dict[str, object], refs: dict[str, str]
) -> dict[str, object]:
    return {'semantic': payload, 'refs': refs}


def _load_bundle(
    *,
    directory: Path,
    project_root: Path,
    ast: Path,
    entry: str | None,
    from_cache: bool,
    entry_type: str | None = None,
    target_dtype: str | None = None,
    contract_records: tuple[Path, ...] = (),
) -> SemanticArtifactBundle:
    manifest_path = directory / _MANIFEST
    semantic_path = directory / _RECORD
    manifest = _read(manifest_path, '语义 artifact manifest')
    record = _read(semantic_path, '语义 artifact 记录')
    if manifest.get('schema_version') != SEMANTIC_ARTIFACT_SCHEMA_VERSION:
        raise SemanticArtifactError('语义 artifact manifest 版本无效')
    if manifest.get('entry_type') != entry_type:
        raise SemanticArtifactError('语义 artifact 入口类型不一致')
    if manifest.get('target_dtype') != target_dtype:
        raise SemanticArtifactError('语义 artifact 目标 dtype 不一致')
    if _sha256(semantic_path) != (manifest.get('semantic') or {}).get('sha256'):
        raise SemanticArtifactError('语义 artifact 记录哈希不一致')
    ast_path = _project_path(project_root, ast, 'AST artifact')
    expected, refs = _semantic_payload(
        project_root=project_root,
        ast_path=ast_path,
        entry=entry,
        entry_type=entry_type,
        target_dtype=target_dtype,
        contract_records=contract_records,
    )
    if record != expected:
        raise SemanticArtifactError('语义 artifact 与 AST 输入不一致')
    identity = _identity(expected, refs)
    expected_id = (
        'semantic-' + hashlib.sha256(_canonical(identity)).hexdigest()[:24]
    )
    if (
        manifest.get('artifact_id') != expected_id
        or directory.name != expected_id
    ):
        raise SemanticArtifactError('语义 artifact 稳定身份不一致')
    semantic_summary = manifest.get('semantic')
    ast_summary = manifest.get('ast')
    if not isinstance(semantic_summary, dict) or not isinstance(
        ast_summary, dict
    ):
        raise SemanticArtifactError('语义 artifact manifest 摘要无效')
    if ast_summary.get('path') != ast_path.relative_to(project_root).as_posix():
        raise SemanticArtifactError('语义 artifact AST 路径不一致')
    gaps = record.get('gaps')
    if not isinstance(gaps, list):
        raise SemanticArtifactError('语义 artifact gaps 字段无效')
    for field, value in {
        'sha256': refs['ast_sha256'],
        'source_sha256': refs['source_sha256'],
        'command_sha256': refs['command_sha256'],
    }.items():
        if ast_summary.get(field) != value:
            raise SemanticArtifactError(f'语义 artifact 摘要的 {field} 不一致')
    if semantic_summary.get('gap_count') != len(gaps):
        raise SemanticArtifactError('语义 artifact 摘要的 gap_count 不一致')
    return SemanticArtifactBundle(
        artifact_id=str(manifest['artifact_id']),
        directory=directory,
        manifest=manifest_path,
        semantic=semantic_path,
        manifest_sha256=_sha256(manifest_path),
        semantic_sha256=_sha256(semantic_path),
        ast_sha256=refs['ast_sha256'],
        source_sha256=refs['source_sha256'],
        command_sha256=refs['command_sha256'],
        entry=entry,
        entry_type=entry_type,
        target_dtype=target_dtype,
        gap_count=len(gaps),
        readiness=str(record['readiness']),
        from_cache=from_cache,
    )


def prepare_semantic_artifact(
    *,
    project_root: Path,
    ast: Path,
    entry: str | None,
    entry_type: str | None = None,
    target_dtype: str | None = None,
    contract_records: tuple[Path, ...] = (),
) -> SemanticArtifactBundle:
    root = project_root.resolve()
    ast_path = _project_path(root, ast, 'AST artifact')
    payload, refs = _semantic_payload(
        project_root=root,
        ast_path=ast_path,
        entry=entry,
        entry_type=entry_type,
        target_dtype=target_dtype,
        contract_records=contract_records,
    )
    artifact_id = (
        'semantic-'
        + hashlib.sha256(_canonical(_identity(payload, refs))).hexdigest()[:24]
    )
    root_directory = root / '.workspace' / 'semantic-artifacts'
    root_directory.mkdir(parents=True, exist_ok=True)
    directory = root_directory / artifact_id
    if directory.exists():
        return _load_bundle(
            directory=directory,
            project_root=root,
            ast=ast_path,
            entry=entry,
            from_cache=True,
            entry_type=entry_type,
            target_dtype=target_dtype,
            contract_records=contract_records,
        )
    temporary = Path(
        tempfile.mkdtemp(prefix='.semantic-artifact.', dir=root_directory)
    )
    try:
        semantic_path = temporary / _RECORD
        semantic_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        manifest = {
            'schema_version': SEMANTIC_ARTIFACT_SCHEMA_VERSION,
            'artifact_id': artifact_id,
            'ast': {
                'path': ast_path.relative_to(root).as_posix(),
                'sha256': refs['ast_sha256'],
                'source_sha256': refs['source_sha256'],
                'command_sha256': refs['command_sha256'],
            },
            'semantic': {
                'path': _RECORD.as_posix(),
                'sha256': _sha256(semantic_path),
                'gap_count': len(payload.get('gaps', [])),
                'readiness': payload['readiness'],
            },
            'entry': entry,
            'entry_type': entry_type,
            'target_dtype': target_dtype,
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
        directory=directory,
        project_root=root,
        ast=ast_path,
        entry=entry,
        from_cache=False,
        entry_type=entry_type,
        target_dtype=target_dtype,
        contract_records=contract_records,
    )
