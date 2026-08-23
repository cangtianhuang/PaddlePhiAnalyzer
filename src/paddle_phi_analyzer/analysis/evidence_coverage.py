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

"""Canonical proof evidence projections shared by proof, report and acceptance."""

from __future__ import annotations

from collections.abc import Iterable

_UNKNOWN_CATEGORIES = (
    ('conflict', lambda code: code.startswith('evidence-conflict')),
    (
        'coverage-incomplete',
        lambda code: any(
            token in code
            for token in ('coverage', 'truncated', 'path-coverage')
        ),
    ),
    (
        'missing-evidence',
        lambda code: any(
            token in code
            for token in ('missing', 'incomplete', 'unknown', 'upstream-gaps')
        ),
    ),
    (
        'unmodeled-boundary',
        lambda code: any(
            token in code
            for token in (
                'dependency',
                'control-flow',
                'cast',
                'memory',
                'launch',
                'boundary',
            )
        ),
    ),
)


class EvidenceProjectionError(ValueError):
    """Raised when a proof evidence projection is missing or inconsistent."""


def _ids(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return sorted({item for item in value if isinstance(item, str) and item})


def obligation_coverage(obligations: object) -> dict[str, object]:
    """Return a stable count and ID projection without copying evidence facts."""
    items = obligations if isinstance(obligations, list) else []
    satisfied: list[str] = []
    blocked: list[str] = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get('id'), str):
            continue
        if item.get('status') == 'satisfied':
            satisfied.append(item['id'])
        elif item.get('status') == 'blocked':
            blocked.append(item['id'])
    satisfied = sorted(set(satisfied))
    blocked = sorted(set(blocked))
    return {
        'total': len(items),
        'satisfied': len(satisfied),
        'blocked': len(blocked),
        'satisfied_ids': satisfied,
        'blocked_ids': blocked,
    }


def classify_unknown_blockers(
    result: str, blockers: object
) -> dict[str, object]:
    """Classify UNKNOWN reasons from blocker codes only.

    The projection deliberately contains no inferred facts.  BUG,
    CLEAN_REJECT and SUPPORTED_STATIC have an explicit not-applicable state.
    """
    items = blockers if isinstance(blockers, list) else []
    codes = sorted(
        {
            item.get('code')
            for item in items
            if isinstance(item, dict) and isinstance(item.get('code'), str)
        }
    )
    if result != 'unknown' and result != 'UNKNOWN':
        return {
            'status': 'not_applicable',
            'categories': [],
            'blocker_codes': codes,
        }
    categories = {
        category
        for category, matches in _UNKNOWN_CATEGORIES
        for code in codes
        if matches(code)
    }
    if not categories:
        categories.add('unclassified')
    return {
        'status': 'classified',
        'categories': sorted(categories),
        'blocker_codes': codes,
    }


def gap_ids_from_records(*records: object) -> list[str]:
    """Collect stable gap IDs from stage records in deterministic order."""
    result: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            continue
        value = record.get('gap_ids')
        result.update(_ids(value))
        gaps = record.get('gaps')
        if isinstance(gaps, list):
            for gap in gaps:
                if isinstance(gap, dict):
                    gap_id = gap.get('gap_id')
                    if isinstance(gap_id, str) and gap_id:
                        result.add(gap_id)
    return sorted(result)


def recovery_recommendations(
    blockers: object, *, default_obligations: Iterable[dict[str, object]] = ()
) -> list[dict[str, object]]:
    """Project recovery contracts attached to blockers without planning actions."""
    items = blockers if isinstance(blockers, list) else []
    defaults = list(default_obligations)
    recommendations: list[dict[str, object]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        obligations = item.get('recovery_obligations')
        if not isinstance(obligations, list):
            obligations = defaults
        obligations = [
            value for value in obligations if isinstance(value, dict)
        ]
        if not obligations:
            continue
        gap_ids = _ids(item.get('gap_ids'))
        recommendations.append(
            {
                'blocker_code': str(item.get('code') or 'unknown-blocker'),
                'gap_ids': gap_ids,
                'obligations': obligations,
            }
        )
    recommendations.sort(
        key=lambda item: (
            str(item['blocker_code']),
            tuple(item['gap_ids']),
        )
    )
    return recommendations


def provenance_reference(
    *, role: str, artifact_id: str, sha256: str
) -> dict[str, str]:
    """Create the intentionally small provenance reference used in reports."""
    return {'role': role, 'artifact_id': artifact_id, 'sha256': sha256}


def project_evidence_provenance(
    references: Iterable[tuple[str, object, object | None]],
) -> list[dict[str, str]]:
    """Project artifact references into the stable provenance presentation."""
    result: list[dict[str, str]] = []
    for role, reference, fallback_id in references:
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
            result.append(
                provenance_reference(
                    role=role,
                    artifact_id=identifier,
                    sha256=sha256,
                )
            )
    return result


def project_proof_evidence(
    *,
    result: str,
    obligations: object,
    blockers: object,
    gap_ids: object,
) -> dict[str, object]:
    """Build the canonical derived evidence fields owned by a proof record."""
    return {
        'gap_ids': _ids(gap_ids),
        'obligation_coverage': obligation_coverage(obligations),
        'unknown_classification': classify_unknown_blockers(result, blockers),
        'recovery_recommendations': recovery_recommendations(blockers),
    }


def validate_proof_evidence(
    proof: dict[str, object],
) -> dict[str, object]:
    """Validate and return the proof-owned projection without rewriting it."""
    result = proof.get('result')
    obligations = proof.get('obligations')
    blockers = proof.get('blockers')
    if not isinstance(result, str):
        raise EvidenceProjectionError('proof result is missing')
    if not isinstance(obligations, list) or not isinstance(blockers, list):
        raise EvidenceProjectionError(
            'proof obligations or blockers are invalid'
        )
    fields = (
        'gap_ids',
        'obligation_coverage',
        'unknown_classification',
        'recovery_recommendations',
    )
    if not any(field in proof for field in fields):
        return {
            **project_proof_evidence(
                result=result,
                obligations=obligations,
                blockers=blockers,
                gap_ids=(),
            ),
            'obligations': obligations,
            'blockers': blockers,
            'result': result,
        }
    if not all(field in proof for field in fields):
        raise EvidenceProjectionError('proof evidence projection is incomplete')
    projection = project_proof_evidence(
        result=result,
        obligations=obligations,
        blockers=blockers,
        gap_ids=proof.get('gap_ids'),
    )
    for field, expected in projection.items():
        if proof.get(field) != expected:
            raise EvidenceProjectionError(
                f'proof evidence projection field is inconsistent: {field}'
            )
    evidence = proof.get('evidence')
    evidence_provenance = proof.get('evidence_provenance')
    if evidence_provenance is not None:
        if not isinstance(evidence, dict) or not isinstance(
            evidence_provenance, list
        ):
            raise EvidenceProjectionError(
                'proof evidence provenance is invalid'
            )
        expected_provenance = project_evidence_provenance(
            (
                (
                    'semantic',
                    evidence.get('semantic'),
                    evidence.get('semantic', {}).get('path')
                    if isinstance(evidence.get('semantic'), dict)
                    else None,
                ),
                (
                    'contracts',
                    evidence.get('contracts'),
                    evidence.get('contracts', {}).get('contract_id')
                    if isinstance(evidence.get('contracts'), dict)
                    else None,
                ),
                (
                    'paths',
                    evidence.get('paths'),
                    evidence.get('paths', {}).get('path_id')
                    if isinstance(evidence.get('paths'), dict)
                    else None,
                ),
            )
        )
        if evidence_provenance != expected_provenance:
            raise EvidenceProjectionError(
                'proof evidence provenance is inconsistent'
            )
    return {
        **projection,
        'obligations': obligations,
        'blockers': blockers,
        'result': result,
        'evidence_provenance': evidence_provenance,
    }


def extend_proof_evidence(
    projection: dict[str, object], *, result: str, blockers: object
) -> dict[str, object]:
    """Project acceptance-only blockers while preserving proof-owned fields."""
    if not isinstance(projection.get('gap_ids'), list) or not isinstance(
        projection.get('obligation_coverage'), dict
    ):
        raise EvidenceProjectionError('proof evidence projection is invalid')
    return {
        'gap_ids': list(projection['gap_ids']),
        'obligation_coverage': dict(projection['obligation_coverage']),
        'unknown_classification': classify_unknown_blockers(result, blockers),
        'recovery_recommendations': recovery_recommendations(blockers),
    }
