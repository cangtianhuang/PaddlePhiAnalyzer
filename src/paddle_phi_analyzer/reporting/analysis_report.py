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

"""Deterministic JSON and Markdown reports for analysis artifacts."""

from __future__ import annotations

from ..analysis.evidence_coverage import (
    EvidenceProjectionError,
    project_evidence_provenance,
    validate_proof_evidence,
)

REPORT_SCHEMA_VERSION = 1
REPORT_FORMAT = 'analysis-report-v1'


class GenericReportError(ValueError):
    pass


def _model_target_name(model: dict[str, object]) -> str | None:
    target = model.get('target')
    if isinstance(target, dict):
        value = target.get('qualified_name')
        if isinstance(value, str) and value:
            return value
    value = model.get('function')
    return value if isinstance(value, str) and value else None


def _target_display_name(target: object) -> str:
    if isinstance(target, dict):
        qualified_name = target.get('qualified_name')
        signature = target.get('signature')
        if isinstance(qualified_name, str) and qualified_name:
            if isinstance(signature, str) and signature:
                return f'{qualified_name} [{signature}]'
            return qualified_name
    if isinstance(target, str) and target:
        return target
    return '<unknown target>'


def build_report_record(
    *,
    contract_record: dict[str, object],
    path_record: dict[str, object],
    proof_record: dict[str, object],
    contract_reference: dict[str, object],
    path_reference: dict[str, object],
    proof_reference: dict[str, object],
    function_models: tuple[dict[str, object], ...] = (),
    dependency_closures: tuple[dict[str, object], ...] = (),
    function_model_references: tuple[dict[str, object], ...] = (),
    dependency_closure_references: tuple[dict[str, object], ...] = (),
    contract_evidence: tuple[dict[str, object], ...] = (),
    contract_evidence_references: tuple[dict[str, object], ...] = (),
) -> dict[str, object]:
    try:
        projection = validate_proof_evidence(proof_record)
    except EvidenceProjectionError as error:
        raise GenericReportError(str(error)) from error
    evidence = proof_record.get('evidence')
    semantic = evidence.get('semantic') if isinstance(evidence, dict) else None
    if not isinstance(semantic, dict):
        raise GenericReportError('通用证明缺少语义证据引用')
    obligations = projection['obligations']
    blockers = projection['blockers']
    proof_provenance = proof_record.get('evidence_provenance')
    if not isinstance(proof_provenance, list):
        proof_provenance = project_evidence_provenance(
            (
                ('semantic', semantic, semantic.get('path')),
                (
                    'contracts',
                    evidence.get('contracts')
                    if isinstance(evidence, dict)
                    else None,
                    contract_reference.get('contract_id'),
                ),
                (
                    'paths',
                    evidence.get('paths')
                    if isinstance(evidence, dict)
                    else None,
                    path_reference.get('path_id'),
                ),
            )
        )
    provenance = [
        *proof_provenance,
        *project_evidence_provenance(
            (('proof', proof_reference, proof_reference.get('proof_id')),)
        ),
        *[
            {
                'role': 'function-model',
                'artifact_id': item['artifact_id'],
                'sha256': item['sha256'],
            }
            for item in function_model_references
        ],
        *[
            {
                'role': 'dependency-closure',
                'artifact_id': item['artifact_id'],
                'sha256': item['sha256'],
            }
            for item in dependency_closure_references
        ],
        *[
            {
                'role': 'contract-evidence',
                'artifact_id': item['artifact_id'],
                'sha256': item['sha256'],
            }
            for item in contract_evidence_references
        ],
    ]
    closure_summaries = [
        {
            'root_target': item.get('root_target'),
            'status': item.get('status'),
            'node_count': item.get('completeness', {}).get('node_count', 0)
            if isinstance(item.get('completeness'), dict)
            else 0,
            'edge_count': item.get('completeness', {}).get('edge_count', 0)
            if isinstance(item.get('completeness'), dict)
            else 0,
            'gap_count': len(item.get('gaps', []))
            if isinstance(item.get('gaps'), list)
            else 0,
        }
        for item in dependency_closures
    ]
    closure_by_target = {
        item.get('root_target'): item
        for item in dependency_closures
        if isinstance(item.get('root_target'), str)
    }
    model_summaries = []
    for item in function_models:
        target = _model_target_name(item)
        closure = closure_by_target.get(target)
        model_gap_count = (
            len(item.get('gaps', []))
            if isinstance(item.get('gaps'), list)
            else 0
        )
        closure_gap_count = (
            len(closure.get('gaps', []))
            if isinstance(closure, dict)
            and isinstance(closure.get('gaps'), list)
            else 0
        )
        status = item.get('status')
        if isinstance(closure, dict) and closure.get('status') != 'observed':
            status = 'incomplete' if status == 'observed' else status
        model_summaries.append(
            {
                'target': item.get('target'),
                'status': status,
                'gap_count': model_gap_count,
                'closure_gap_count': closure_gap_count,
            }
        )
    contract_summaries = [
        {
            'kind': item.get('kind'),
            'subject': item.get('subject'),
            'status': item.get('status'),
            'source': item.get('source'),
            'missing_effects': item.get('missing_effects', []),
        }
        for item in contract_evidence
    ]
    report = {
        'schema_version': REPORT_SCHEMA_VERSION,
        'format': REPORT_FORMAT,
        'result': proof_record.get('result', 'unknown'),
        'scope': proof_record.get('scope'),
        'claim': proof_record.get('claim'),
        'semantic': semantic,
        'artifacts': {
            'contracts': contract_reference,
            'paths': path_reference,
            'proof': proof_reference,
            'function_models': list(function_model_references),
            'dependency_closures': list(dependency_closure_references),
            'contract_evidence': list(contract_evidence_references),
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
            'blocker_count': len(blockers),
            'function_model_count': len(function_models),
            'function_model_gap_count': sum(
                item['gap_count'] for item in model_summaries
            ),
            'dependency_closure_count': len(dependency_closures),
            'dependency_closure_gap_count': sum(
                item['gap_count'] for item in closure_summaries
            ),
            'contract_evidence_count': len(contract_summaries),
            'contract_evidence_unknown_count': sum(
                1
                for item in contract_summaries
                if item['status'] not in {'observed', 'derived'}
            ),
        },
        'dependency_models': model_summaries,
        'dependency_closures': closure_summaries,
        'contract_evidence': contract_summaries,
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
        'gap_ids': projection['gap_ids'],
        'obligation_coverage': projection['obligation_coverage'],
        'evidence_provenance': provenance,
        'unknown_classification': projection['unknown_classification'],
        'recovery_recommendations': projection['recovery_recommendations'],
    }
    return report


def render_markdown(report: dict[str, object]) -> str:
    summary = report['summary']
    lines = [
        '# Kernel Analysis Report',
        '',
        f'- Result: `{report["result"]}`',
        f'- Scope: `{report["scope"]}`',
        f'- Contracts: {summary["contract_count"]} (gaps: {summary["contract_gap_count"]})',
        f'- Paths: {summary["path_count"]} (gaps: {summary["path_gap_count"]})',
        f'- Branch coverage: {summary["explored_branch_count"]}/{summary["branch_count"]}',
        f'- Proof obligations: {summary["obligation_count"]}',
        f'- Blockers: {summary["blocker_count"]}',
        f'- Function models: {summary["function_model_count"]} (gaps: {summary["function_model_gap_count"]})',
        f'- Dependency closures: {summary["dependency_closure_count"]} (gaps: {summary["dependency_closure_gap_count"]})',
        f'- Contract evidence: {summary["contract_evidence_count"]} '
        f'(unknown: {summary["contract_evidence_unknown_count"]})',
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
    lines.extend(['', '## Dependency Evidence', ''])
    for item in report['dependency_models']:
        lines.append(
            f'- Function model `{_target_display_name(item["target"])}`: '
            f'`{item["status"]}` '
            f'(gaps: {item["gap_count"]}, closure gaps: '
            f'{item["closure_gap_count"]})'
        )
    for item in report['dependency_closures']:
        lines.append(
            f'- Closure `{item["root_target"]}`: `{item["status"]}` '
            f'(nodes: {item["node_count"]}, gaps: {item["gap_count"]})'
        )
    for item in report['contract_evidence']:
        lines.append(
            f'- Contract `{item["subject"]}`: `{item["status"]}` '
            f'(kind: `{item["kind"]}`, source: `{item["source"]}`, '
            f'missing effects: {len(item["missing_effects"])})'
        )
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
    lines.extend(
        ['', 'The report is generated from hashed analysis artifacts.']
    )
    return '\n'.join(lines) + '\n'
