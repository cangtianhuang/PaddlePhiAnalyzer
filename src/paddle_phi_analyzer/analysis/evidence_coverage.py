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

"""Small, deterministic projections used by proof, report and acceptance."""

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
