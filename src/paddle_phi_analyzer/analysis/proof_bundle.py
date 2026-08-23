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

"""Recoverable, contract-driven generic static proof artifacts."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..frontend.artifact_materialization import (
    MaterializationError,
    canonical_json,
    project_path,
    read_json_object,
    sha256_file,
    stage_directory,
    write_json,
)
from .boundary_contracts import (
    BoundaryContractBundle,
    BoundaryContractError,
)
from .boundary_contracts import (
    _load_bundle as _load_contract_bundle,
)
from .evidence_coverage import (
    gap_ids_from_records,
    project_evidence_provenance,
    project_proof_evidence,
)
from .symbolic_paths import (
    SymbolicPathBundle,
    SymbolicPathError,
)
from .symbolic_paths import (
    _load_bundle as _load_path_bundle,
)

PROOF_SCHEMA_VERSION = 1
PROOF_FORMAT = 'generic-static-proof-v1'
_RECORD = Path('generic-proof.json')
_MANIFEST = Path('generic-proof-manifest.json')


class GenericProofError(ValueError):
    pass


@dataclass(frozen=True)
class GenericProofBundle:
    proof_id: str
    directory: Path
    manifest: Path
    manifest_sha256: str
    record_sha256: str
    result: str
    eligible: bool
    obligation_count: int
    blocker_count: int

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'proof_id': self.proof_id,
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'record_sha256': self.record_sha256,
            'result': self.result,
            'eligible': self.eligible,
            'obligation_count': self.obligation_count,
            'blocker_count': self.blocker_count,
        }


def _canonical(value: object) -> bytes:
    return canonical_json(value)


def _sha256(path: Path) -> str:
    try:
        return sha256_file(path)
    except MaterializationError as error:
        raise GenericProofError(f'无法读取证明输入：{path}') from error


def _read(path: Path, label: str) -> dict[str, Any]:
    try:
        value = read_json_object(path, label)
    except MaterializationError as error:
        raise GenericProofError(f'无法读取{label}：{path}') from error
    return value


def _project_path(root: Path, value: object, label: str) -> Path:
    try:
        return project_path(root, value, label)
    except MaterializationError as error:
        raise GenericProofError(str(error)) from error


def _obligation(
    obligation_id: str,
    satisfied: bool,
    reason: str,
    evidence: list[str],
    *,
    gap_ids: list[str] | None = None,
) -> dict[str, object]:
    value: dict[str, object] = {
        'id': obligation_id,
        'status': 'satisfied' if satisfied else 'blocked',
        'reason': reason,
        'evidence': evidence,
    }
    if gap_ids:
        value['gap_ids'] = sorted(set(gap_ids))
    return value


def _blocker(
    code: str, message: str, *, gap_ids: list[str] | None = None
) -> dict[str, object]:
    value: dict[str, object] = {'code': code, 'message': message}
    if gap_ids:
        value['gap_ids'] = sorted(set(gap_ids))
    return value


def _semantic_ref(root: Path, path: Path) -> dict[str, str]:
    resolved = _project_path(root, path, '语义 artifact')
    return {
        'path': resolved.relative_to(root).as_posix(),
        'sha256': _sha256(resolved),
    }


def build_proof_record(
    *,
    semantic: dict[str, object],
    semantic_ref: dict[str, object],
    contract_record: dict[str, object],
    contract_reference: dict[str, object],
    path_record: dict[str, object],
    path_reference: dict[str, object],
) -> dict[str, object]:
    model = semantic.get('kernel_model')
    if not isinstance(model, dict):
        if (
            semantic.get('analysis_format')
            == 'generic-kernel-semantic-model-v1'
        ):
            model = semantic
        else:
            model = None
    semantic_gap_ids = gap_ids_from_records(semantic)
    contract_gap_ids = gap_ids_from_records(contract_record)
    path_gap_ids = gap_ids_from_records(path_record)
    gap_ids = gap_ids_from_records(semantic, contract_record, path_record)
    obligations: list[dict[str, object]] = []
    blockers: list[dict[str, object]] = []
    evidence = [
        semantic_ref['sha256'],
        contract_reference['contract_id'],
        path_reference['path_id'],
    ]

    semantic_complete = (
        isinstance(semantic.get('coverage'), dict)
        and semantic['coverage'].get('complete') is True
        and isinstance(model, dict)
        and isinstance(model.get('coverage'), dict)
        and model['coverage'].get('complete') is True
        and not semantic.get('gaps')
        and not model.get('gaps')
    )
    obligations.append(
        _obligation(
            'semantic-complete',
            semantic_complete,
            '语义 artifact 和通用 Kernel model 必须完整且没有 gap。',
            evidence,
            gap_ids=semantic_gap_ids,
        )
    )
    if not semantic_complete:
        blockers.append(
            _blocker(
                'proof-semantic-incomplete',
                '语义模型存在缺口或未绑定。',
                gap_ids=semantic_gap_ids,
            )
        )

    contract_values = contract_record.get('contracts')
    contract_gaps = contract_record.get('gaps')
    contracts_complete = (
        contract_record.get('readiness') == 'complete'
        and isinstance(contract_values, list)
        and all(
            isinstance(item, dict) and item.get('status') == 'observed'
            for item in contract_values
        )
        and isinstance(contract_gaps, list)
        and not contract_gaps
    )
    obligations.append(
        _obligation(
            'boundary-contracts-observed',
            contracts_complete,
            '所有边界契约必须为 observed，且不能存在契约 gap。',
            [str(contract_reference['contract_id'])],
            gap_ids=contract_gap_ids,
        )
    )
    if not contracts_complete:
        blockers.append(
            _blocker(
                'proof-boundary-contracts-incomplete',
                '边界契约存在 unknown 或未解决 gap。',
                gap_ids=contract_gap_ids,
            )
        )

    path_values = path_record.get('paths')
    path_coverage = path_record.get('coverage')
    paths_complete = (
        path_record.get('readiness') == 'complete'
        and isinstance(path_values, list)
        and bool(path_values)
        and isinstance(path_coverage, dict)
        and path_coverage.get('complete') is True
        and any(
            isinstance(item, dict) and item.get('solver_result') == 'sat'
            for item in path_values
        )
        and all(
            isinstance(item, dict)
            and (
                (
                    item.get('solver_result') == 'sat'
                    and item.get('safety') == 'unknown'
                )
                or (
                    item.get('solver_result') == 'unsat'
                    and item.get('safety') == 'infeasible'
                )
            )
            and not item.get('blocker_ids')
            for item in path_values
        )
        and not path_record.get('gaps')
    )
    obligations.append(
        _obligation(
            'symbolic-paths-covered',
            paths_complete,
            '所有有限路径必须覆盖且可满足；sat 仍不单独代表安全。',
            [str(path_reference['path_id'])],
            gap_ids=path_gap_ids,
        )
    )
    if not paths_complete:
        blockers.append(
            _blocker(
                'proof-path-coverage-incomplete',
                '符号路径存在 blocker、覆盖缺口或非 sat 结果。',
                gap_ids=path_gap_ids,
            )
        )

    eligible = not blockers
    evidence_projection = project_proof_evidence(
        result='supported_static' if eligible else 'unknown',
        obligations=obligations,
        blockers=blockers,
        gap_ids=gap_ids,
    )
    evidence_provenance = project_evidence_provenance(
        (
            ('semantic', semantic_ref, semantic_ref.get('path')),
            (
                'contracts',
                contract_reference,
                contract_reference.get('contract_id'),
            ),
            ('paths', path_reference, path_reference.get('path_id')),
        )
    )
    return {
        'format': PROOF_FORMAT,
        'eligible': eligible,
        'result': 'supported_static' if eligible else 'unknown',
        'scope': 'generic-boundary-contracts-and-symbolic-paths',
        'claim': (
            '仅在当前语义、边界契约和有限路径 artifact 完整时，证明范围内的通用入口边界义务已闭合。'
        ),
        'obligations': obligations,
        'blockers': blockers,
        **evidence_projection,
        'evidence_provenance': evidence_provenance,
        'evidence': {
            'semantic': semantic_ref,
            'contracts': contract_reference,
            'paths': path_reference,
        },
        'reason': (
            '所有通用证明义务已满足。'
            if eligible
            else f'仍有 {len(blockers)} 个通用证明义务未满足。'
        ),
    }


def _build_proof(
    *,
    semantic_path: Path,
    semantic_ref: dict[str, str],
    contracts: BoundaryContractBundle,
    paths: SymbolicPathBundle,
) -> dict[str, object]:
    """Build a filesystem proof record through the shared record seam."""
    return build_proof_record(
        semantic=_read(semantic_path, '语义 artifact'),
        semantic_ref=semantic_ref,
        contract_record=_read(
            contracts.directory / 'boundary-contracts.json', '边界契约记录'
        ),
        contract_reference={
            'contract_id': contracts.contract_id,
            'manifest_sha256': contracts.manifest_sha256,
            'record_sha256': contracts.record_sha256,
        },
        path_record=_read(
            paths.directory / 'symbolic-paths.json', '符号路径记录'
        ),
        path_reference={
            'path_id': paths.path_id,
            'manifest_sha256': paths.manifest_sha256,
            'record_sha256': paths.record_sha256,
        },
    )


def _load_bundle(
    *,
    directory: Path,
    project_root: Path,
    contracts: BoundaryContractBundle,
    paths: SymbolicPathBundle,
) -> GenericProofBundle:
    manifest_path = directory / _MANIFEST
    record_path = directory / _RECORD
    manifest = _read(manifest_path, '通用证明 manifest')
    record = _read(record_path, '通用证明记录')
    if manifest.get('schema_version') != PROOF_SCHEMA_VERSION:
        raise GenericProofError('通用证明 manifest 版本无效')
    summary = manifest.get('record')
    if not isinstance(summary, dict) or _sha256(record_path) != summary.get(
        'sha256'
    ):
        raise GenericProofError('通用证明记录哈希不一致')
    semantic = manifest.get('semantic')
    if not isinstance(semantic, dict):
        raise GenericProofError('通用证明缺少语义引用')
    semantic_path = _project_path(
        project_root, semantic.get('path'), '语义 artifact'
    )
    if _sha256(semantic_path) != semantic.get('sha256'):
        raise GenericProofError('通用证明语义 artifact 发生变化')
    references = {
        'contracts': {
            'contract_id': contracts.contract_id,
            'manifest_sha256': contracts.manifest_sha256,
            'record_sha256': contracts.record_sha256,
        },
        'paths': {
            'path_id': paths.path_id,
            'manifest_sha256': paths.manifest_sha256,
            'record_sha256': paths.record_sha256,
        },
    }
    if manifest.get('references') != references:
        raise GenericProofError('通用证明输入引用不一致')
    expected = _build_proof(
        semantic_path=semantic_path,
        semantic_ref=semantic,
        contracts=contracts,
        paths=paths,
    )
    if record != expected:
        raise GenericProofError('通用证明记录与输入 artifact 不一致')
    identity = {
        'semantic': semantic,
        'references': references,
        'proof': expected,
    }
    expected_id = (
        'proof-' + hashlib.sha256(_canonical(identity)).hexdigest()[:24]
    )
    if manifest.get('proof_id') != expected_id or directory.name != expected_id:
        raise GenericProofError('通用证明稳定身份不一致')
    counts = {
        'result': str(expected['result']),
        'eligible': bool(expected['eligible']),
        'obligation_count': len(expected['obligations']),
        'blocker_count': len(expected['blockers']),
    }
    for field, value in counts.items():
        if summary.get(field) != value:
            raise GenericProofError(f'通用证明摘要的 {field} 不一致')
    return GenericProofBundle(
        proof_id=str(manifest['proof_id']),
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        record_sha256=_sha256(record_path),
        **counts,
    )


def prepare_generic_proof(
    *, project_root: Path, semantic: Path, contracts: Path, paths: Path
) -> GenericProofBundle:
    root = project_root.resolve()
    semantic_path = _project_path(root, semantic, '语义 artifact')
    contracts_directory = _project_path(root, contracts, '边界契约目录')
    paths_directory = _project_path(root, paths, '符号路径目录')
    try:
        contract_bundle = _load_contract_bundle(
            directory=contracts_directory, project_root=root
        )
        path_bundle = _load_path_bundle(
            directory=paths_directory,
            project_root=root,
            contracts=contract_bundle,
        )
    except (BoundaryContractError, SymbolicPathError) as error:
        raise GenericProofError(str(error)) from error
    semantic_ref = _semantic_ref(root, semantic_path)
    references = {
        'contracts': {
            'contract_id': contract_bundle.contract_id,
            'manifest_sha256': contract_bundle.manifest_sha256,
            'record_sha256': contract_bundle.record_sha256,
        },
        'paths': {
            'path_id': path_bundle.path_id,
            'manifest_sha256': path_bundle.manifest_sha256,
            'record_sha256': path_bundle.record_sha256,
        },
    }
    record = _build_proof(
        semantic_path=semantic_path,
        semantic_ref=semantic_ref,
        contracts=contract_bundle,
        paths=path_bundle,
    )
    identity = {
        'semantic': semantic_ref,
        'references': references,
        'proof': record,
    }
    proof_id = 'proof-' + hashlib.sha256(_canonical(identity)).hexdigest()[:24]
    root_directory = root / '.workspace' / 'generic-proofs'
    root_directory.mkdir(parents=True, exist_ok=True)
    directory = root_directory / proof_id
    if directory.exists():
        return _load_bundle(
            directory=directory,
            project_root=root,
            contracts=contract_bundle,
            paths=path_bundle,
        )
    with stage_directory(directory, prefix='.generic-proof.') as temporary:
        record_path = temporary / _RECORD
        write_json(record_path, record)
        summary = {
            'path': _RECORD.as_posix(),
            'sha256': _sha256(record_path),
            'result': record['result'],
            'eligible': record['eligible'],
            'obligation_count': len(record['obligations']),
            'blocker_count': len(record['blockers']),
        }
        manifest = {
            'schema_version': PROOF_SCHEMA_VERSION,
            'proof_id': proof_id,
            'semantic': semantic_ref,
            'references': references,
            'record': summary,
        }
        write_json(temporary / _MANIFEST, manifest)
    return _load_bundle(
        directory=directory,
        project_root=root,
        contracts=contract_bundle,
        paths=path_bundle,
    )
