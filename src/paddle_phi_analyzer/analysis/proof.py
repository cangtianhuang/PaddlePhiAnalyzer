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

"""Recoverable, contract-driven static proof records."""

from __future__ import annotations

from .evidence_coverage import (
    gap_ids_from_records,
    project_evidence_provenance,
    project_proof_evidence,
)

PROOF_FORMAT = 'proof-v1'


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
        'scope': 'kernel-boundary-contracts-and-symbolic-paths',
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
