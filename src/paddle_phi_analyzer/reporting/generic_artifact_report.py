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

"""Deterministic report and cache wrapper for generic analysis artifacts."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..analysis.boundary_contracts import (
    BoundaryContractBundle,
    BoundaryContractError,
)
from ..analysis.boundary_contracts import (
    _load_bundle as _load_contract_bundle,
)
from ..analysis.evidence_coverage import (
    classify_unknown_blockers,
    gap_ids_from_records,
    obligation_coverage,
    provenance_reference,
    recovery_recommendations,
)
from ..analysis.proof_bundle import (
    GenericProofBundle,
    GenericProofError,
)
from ..analysis.proof_bundle import (
    _load_bundle as _load_proof_bundle,
)
from ..analysis.symbolic_paths import (
    SymbolicPathBundle,
    SymbolicPathError,
)
from ..analysis.symbolic_paths import (
    _load_bundle as _load_path_bundle,
)

REPORT_SCHEMA_VERSION = 1
REPORT_FORMAT = 'generic-kernel-analysis-report-v1'
_JSON = Path('report.json')
_MARKDOWN = Path('report.md')
_MANIFEST = Path('generic-report-manifest.json')


class GenericReportError(ValueError):
    pass


@dataclass(frozen=True)
class GenericArtifactReportBundle:
    report_id: str
    directory: Path
    manifest: Path
    report_json: Path
    report_markdown: Path
    manifest_sha256: str
    json_sha256: str
    markdown_sha256: str
    result: str
    blocker_count: int
    cached: bool

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'report_id': self.report_id,
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'report_json': self.report_json.relative_to(
                project_root
            ).as_posix(),
            'report_markdown': self.report_markdown.relative_to(
                project_root
            ).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'json_sha256': self.json_sha256,
            'markdown_sha256': self.markdown_sha256,
            'result': self.result,
            'blocker_count': self.blocker_count,
        }


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(',', ':'), sort_keys=True
    ).encode('utf-8')


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise GenericReportError(f'无法读取报告输入：{path}') from error


def _read(path: Path, label: str) -> dict[str, Any]:
    try:
        value: Any = json.loads(path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        OSError,
        UnicodeError,
        json.JSONDecodeError,
    ) as error:
        raise GenericReportError(f'无法读取{label}：{path}') from error
    if not isinstance(value, dict):
        raise GenericReportError(f'{label}根节点必须是对象')
    return value


def _project_path(root: Path, value: object, label: str) -> Path:
    if not isinstance(value, (str, Path)) or not value:
        raise GenericReportError(f'{label}路径无效')
    candidate = Path(value)
    path = (
        (root / candidate).resolve()
        if not candidate.is_absolute()
        else candidate.resolve()
    )
    if not path.is_relative_to(root.resolve()):
        raise GenericReportError(f'{label}必须位于 project-root 内')
    return path


def _load_inputs(
    *, project_root: Path, contracts: Path, paths: Path, proof: Path
) -> tuple[BoundaryContractBundle, SymbolicPathBundle, GenericProofBundle]:
    try:
        contract_bundle = _load_contract_bundle(
            directory=_project_path(project_root, contracts, '边界契约目录'),
            project_root=project_root,
        )
        path_bundle = _load_path_bundle(
            directory=_project_path(project_root, paths, '符号路径目录'),
            project_root=project_root,
            contracts=contract_bundle,
        )
        proof_bundle = _load_proof_bundle(
            directory=_project_path(project_root, proof, '通用证明目录'),
            project_root=project_root,
            contracts=contract_bundle,
            paths=path_bundle,
        )
    except (
        BoundaryContractError,
        SymbolicPathError,
        GenericProofError,
    ) as error:
        raise GenericReportError(str(error)) from error
    return contract_bundle, path_bundle, proof_bundle


def _report_record(
    *,
    project_root: Path,
    contracts: BoundaryContractBundle,
    paths: SymbolicPathBundle,
    proof: GenericProofBundle,
) -> dict[str, object]:
    contract_record = _read(
        contracts.directory / 'boundary-contracts.json', '边界契约记录'
    )
    path_record = _read(paths.directory / 'symbolic-paths.json', '符号路径记录')
    proof_record = _read(proof.directory / 'generic-proof.json', '通用证明记录')
    semantic = proof_record.get('evidence', {}).get('semantic')
    if not isinstance(semantic, dict):
        raise GenericReportError('通用证明缺少语义证据引用')
    obligations = proof_record.get('obligations', [])
    blockers = proof_record.get('blockers', [])
    coverage = obligation_coverage(obligations)
    unknown_classification = classify_unknown_blockers(
        str(proof_record.get('result', 'unknown')), blockers
    )
    gap_ids = gap_ids_from_records(
        contract_record,
        path_record,
        proof_record,
    )
    provenance: list[dict[str, str]] = []
    for role, reference, fallback_id in (
        ('semantic', semantic, semantic.get('path')),
        (
            'contracts',
            proof_record.get('evidence', {}).get('contracts'),
            contracts.contract_id,
        ),
        (
            'paths',
            proof_record.get('evidence', {}).get('paths'),
            paths.path_id,
        ),
        (
            'proof',
            {'proof_id': proof.proof_id, 'record_sha256': proof.record_sha256},
            proof.proof_id,
        ),
    ):
        if not isinstance(reference, dict):
            continue
        identifier = (
            reference.get('artifact_id')
            or reference.get('contract_id')
            or reference.get('path_id')
            or reference.get('proof_id')
            or fallback_id
        )
        sha256 = (
            reference.get('sha256')
            or reference.get('record_sha256')
            or reference.get('manifest_sha256')
        )
        if isinstance(identifier, str) and isinstance(sha256, str):
            provenance.append(
                provenance_reference(
                    role=role,
                    artifact_id=identifier,
                    sha256=sha256,
                )
            )
    report = {
        'schema_version': REPORT_SCHEMA_VERSION,
        'format': REPORT_FORMAT,
        'result': proof_record.get('result', 'unknown'),
        'scope': proof_record.get('scope'),
        'claim': proof_record.get('claim'),
        'semantic': semantic,
        'artifacts': {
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
            'proof': {
                'proof_id': proof.proof_id,
                'manifest_sha256': proof.manifest_sha256,
                'record_sha256': proof.record_sha256,
            },
        },
        'summary': {
            'contract_count': len(contract_record.get('contracts', [])),
            'contract_gap_count': len(contract_record.get('gaps', [])),
            'path_count': len(path_record.get('paths', [])),
            'path_gap_count': len(path_record.get('gaps', [])),
            'branch_count': path_record.get('coverage', {}).get(
                'branch_count', 0
            ),
            'explored_branch_count': path_record.get('coverage', {}).get(
                'explored_branch_count', 0
            ),
            'obligation_count': len(proof_record.get('obligations', [])),
            'blocker_count': len(proof_record.get('blockers', [])),
        },
        'paths': [
            {
                'path_id': item.get('path_id'),
                'solver_result': item.get('solver_result'),
                'safety': item.get('safety'),
                'coverage': item.get('coverage'),
                'blocker_ids': item.get('blocker_ids', []),
            }
            for item in path_record.get('paths', [])
            if isinstance(item, dict)
        ],
        'obligations': obligations,
        'blockers': blockers,
        'gap_ids': gap_ids,
        'obligation_coverage': coverage,
        'evidence_provenance': provenance,
        'unknown_classification': unknown_classification,
        'recovery_recommendations': proof_record.get(
            'recovery_recommendations', recovery_recommendations(blockers)
        ),
    }
    return report


def _markdown(report: dict[str, object]) -> str:
    summary = report['summary']
    lines = [
        '# Generic Kernel Analysis Report',
        '',
        f'- Result: `{report["result"]}`',
        f'- Scope: `{report["scope"]}`',
        f'- Contracts: {summary["contract_count"]} (gaps: {summary["contract_gap_count"]})',
        f'- Paths: {summary["path_count"]} (gaps: {summary["path_gap_count"]})',
        f'- Branch coverage: {summary["explored_branch_count"]}/{summary["branch_count"]}',
        f'- Proof obligations: {summary["obligation_count"]}',
        f'- Blockers: {summary["blocker_count"]}',
        f'- Obligation coverage: {report["obligation_coverage"]["satisfied"]}/'
        f'{report["obligation_coverage"]["total"]}',
        f'- Unknown classification: {", ".join(report["unknown_classification"]["categories"]) or "none"}',
        f'- Stable gaps: {len(report["gap_ids"])}',
        '',
        '## Paths',
        '',
        '| Path | Solver | Safety | Coverage | Blockers |',
        '| --- | --- | --- | --- | --- |',
    ]
    for item in report['paths']:
        lines.append(
            f'| `{item["path_id"]}` | `{item["solver_result"]}` | `{item["safety"]}` | '
            f'`{item["coverage"]}` | {len(item["blocker_ids"])} |'
        )
    lines.extend(['', '## Proof Obligations', ''])
    for item in report['obligations']:
        lines.append(f'- `{item["id"]}`: `{item["status"]}` - {item["reason"]}')
    lines.extend(['', '## Blockers', ''])
    if report['blockers']:
        for item in report['blockers']:
            lines.append(f'- `{item["code"]}`: {item["message"]}')
    else:
        lines.append('- None')
    lines.extend(['', '## Evidence Provenance', ''])
    for item in report['evidence_provenance']:
        lines.append(
            f'- `{item["role"]}`: `{item["artifact_id"]}` (`{item["sha256"]}`)'
        )
    lines.extend(['', '## Recovery Recommendations', ''])
    if report['recovery_recommendations']:
        for item in report['recovery_recommendations']:
            lines.append(
                f'- `{item["blocker_code"]}`: '
                f'{len(item["obligations"])} obligation contract(s)'
            )
    else:
        lines.append('- None')
    lines.extend(['', 'The report is generated from hashed generic artifacts.'])
    return '\n'.join(lines) + '\n'


def _load_report(
    *,
    directory: Path,
    project_root: Path,
    inputs: tuple[
        BoundaryContractBundle, SymbolicPathBundle, GenericProofBundle
    ],
) -> GenericArtifactReportBundle:
    manifest_path = directory / _MANIFEST
    json_path = directory / _JSON
    markdown_path = directory / _MARKDOWN
    manifest = _read(manifest_path, '通用报告 manifest')
    report = _read(json_path, '通用报告 JSON')
    if _sha256(json_path) != (manifest.get('json') or {}).get('sha256'):
        raise GenericReportError('通用报告 JSON 哈希不一致')
    if _sha256(markdown_path) != (manifest.get('markdown') or {}).get('sha256'):
        raise GenericReportError('通用报告 Markdown 哈希不一致')
    contracts, paths, proof = inputs
    expected = _report_record(
        project_root=project_root,
        contracts=contracts,
        paths=paths,
        proof=proof,
    )
    if report != expected:
        raise GenericReportError('通用报告与输入 artifact 不一致')
    markdown = _markdown(expected)
    if markdown_path.read_text(encoding='utf-8') != markdown:
        raise GenericReportError('通用报告 Markdown 内容不一致')
    identity = {
        'report': expected,
        'markdown_sha256': _sha256(markdown_path),
    }
    expected_id = (
        'report-' + hashlib.sha256(_canonical(identity)).hexdigest()[:24]
    )
    if (
        manifest.get('report_id') != expected_id
        or directory.name != expected_id
    ):
        raise GenericReportError('通用报告稳定身份不一致')
    summary = manifest.get('summary')
    if not isinstance(summary, dict):
        raise GenericReportError('通用报告摘要无效')
    expected_summary = {
        'result': expected['result'],
        'blocker_count': expected['summary']['blocker_count'],
        'gap_count': len(expected['gap_ids']),
        'obligation_count': expected['obligation_coverage']['total'],
        'unknown_categories': expected['unknown_classification']['categories'],
    }
    if any(
        summary.get(field) != value for field, value in expected_summary.items()
    ):
        raise GenericReportError('通用报告摘要不一致')
    return GenericArtifactReportBundle(
        report_id=str(manifest['report_id']),
        directory=directory,
        manifest=manifest_path,
        report_json=json_path,
        report_markdown=markdown_path,
        manifest_sha256=_sha256(manifest_path),
        json_sha256=_sha256(json_path),
        markdown_sha256=_sha256(markdown_path),
        result=str(expected['result']),
        blocker_count=int(expected['summary']['blocker_count']),
        cached=True,
    )


def prepare_generic_artifact_report(
    *, project_root: Path, contracts: Path, paths: Path, proof: Path
) -> GenericArtifactReportBundle:
    root = project_root.resolve()
    inputs = _load_inputs(
        project_root=root, contracts=contracts, paths=paths, proof=proof
    )
    contract_bundle, path_bundle, proof_bundle = inputs
    report = _report_record(
        project_root=root,
        contracts=contract_bundle,
        paths=path_bundle,
        proof=proof_bundle,
    )
    markdown = _markdown(report)
    identity = {
        'report': report,
        'markdown_sha256': hashlib.sha256(markdown.encode('utf-8')).hexdigest(),
    }
    report_id = (
        'report-' + hashlib.sha256(_canonical(identity)).hexdigest()[:24]
    )
    root_directory = root / '.workspace' / 'generic-reports'
    root_directory.mkdir(parents=True, exist_ok=True)
    directory = root_directory / report_id
    if directory.exists():
        return _load_report(
            directory=directory, project_root=root, inputs=inputs
        )
    temporary = Path(
        tempfile.mkdtemp(prefix='.generic-report.', dir=root_directory)
    )
    try:
        json_path = temporary / _JSON
        markdown_path = temporary / _MARKDOWN
        json_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        markdown_path.write_text(markdown, encoding='utf-8')
        manifest = {
            'schema_version': REPORT_SCHEMA_VERSION,
            'report_id': report_id,
            'json': {'path': _JSON.as_posix(), 'sha256': _sha256(json_path)},
            'markdown': {
                'path': _MARKDOWN.as_posix(),
                'sha256': _sha256(markdown_path),
            },
            'summary': {
                'result': report['result'],
                'blocker_count': report['summary']['blocker_count'],
                'gap_count': len(report['gap_ids']),
                'obligation_count': report['obligation_coverage']['total'],
                'unknown_categories': report['unknown_classification'][
                    'categories'
                ],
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
    bundle = _load_report(directory=directory, project_root=root, inputs=inputs)
    return GenericArtifactReportBundle(**{**bundle.__dict__, 'cached': False})
