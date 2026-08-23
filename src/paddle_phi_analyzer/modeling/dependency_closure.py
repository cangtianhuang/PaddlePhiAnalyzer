"""Materialize conservative dependency closure and external-boundary evidence."""

from __future__ import annotations

from collections.abc import Iterable


def _name_keys(value: object) -> tuple[str, ...]:
    if not isinstance(value, str) or not value:
        return ()
    short = value.rsplit('::', 1)[-1]
    return tuple(dict.fromkeys((value, short)))


def _source_map(
    sources: Iterable[dict[str, object]],
) -> dict[str, list[dict[str, object]]]:
    result: dict[str, list[dict[str, object]]] = {}
    for source in sources:
        function = source.get('function')
        for name in _name_keys(function):
            result.setdefault(name, []).append(source)
    return result


def summarize_dependency_closure(
    dependencies: list[dict[str, object]],
    sources: list[dict[str, object]],
) -> dict[str, object]:
    """Return closure nodes, external boundaries, and explicit unresolved gaps."""
    by_name = _source_map(sources)
    nodes: dict[str, dict[str, object]] = {}
    external_boundaries: list[dict[str, object]] = []
    edges: dict[str, set[str]] = {}
    gaps: list[dict[str, object]] = []

    def add_gap(code: str, message: str, target: str) -> None:
        payload = {'code': code, 'message': message, 'target': target}
        if payload not in gaps:
            gaps.append(payload)

    for dependency in dependencies:
        target = dependency.get('target')
        if not isinstance(target, str) or not target:
            add_gap(
                'dependency-target-invalid',
                '依赖记录缺少 target。',
                '<unknown>',
            )
            continue
        evidence_ids = dependency.get('contract_evidence_ids')
        evidence_ids = (
            [item for item in evidence_ids if isinstance(item, str)]
            if isinstance(evidence_ids, list)
            else []
        )
        matched = [
            source
            for source in sources
            if source.get('evidence_id') in evidence_ids
        ]
        if not matched:
            matched = [
                item
                for name in _name_keys(target)
                for item in by_name.get(name, [])
            ]
        boundary = 'unknown'
        if matched and any(
            item.get('boundary') == 'external' for item in matched
        ):
            boundary = 'external'
        elif matched:
            boundary = 'internal'
        status = (
            'observed'
            if dependency.get('resolved') is True
            and dependency.get('contract_status') == 'observed'
            and matched
            and all(item.get('status') == 'observed' for item in matched)
            else 'unknown'
        )
        reason = None
        if dependency.get('resolved') is not True:
            reason = '依赖目标未解析。'
            add_gap('dependency-unresolved', reason, target)
        elif not matched:
            reason = '依赖缺少可追溯函数模型或外部契约。'
            add_gap('dependency-model-missing', reason, target)
        elif status != 'observed':
            reason = '依赖函数模型或其传递闭包仍包含缺口。'
            add_gap('dependency-closure-unknown', reason, target)
        effects: list[dict[str, object]] = []
        nested_targets: set[str] = set()
        for source in matched:
            value = source.get('effects')
            if isinstance(value, dict):
                effects.append(value)
                nested = value.get('nested_targets')
                if isinstance(nested, list):
                    nested_targets.update(
                        item for item in nested if isinstance(item, str)
                    )
        edges[target] = nested_targets
        node = {
            'target': target,
            'status': status,
            'boundary': boundary,
            'resolved': dependency.get('resolved') is True,
            'contract_evidence_ids': evidence_ids,
            'nested_targets': sorted(nested_targets),
            'effects': effects,
            'reason': reason,
            'locations': dependency.get('locations', []),
        }
        nodes[target] = node
        if boundary == 'external':
            external_boundaries.append(
                {
                    'target': target,
                    'status': status,
                    'contract_evidence_ids': evidence_ids,
                    'reason': reason
                    or '依赖由显式 public contract 作为外部边界提供。',
                }
            )

    queue = list(sorted(edges))
    expanded: set[str] = set()
    while queue:
        target = queue.pop(0)
        if target in expanded:
            continue
        expanded.add(target)
        nested_targets = edges.get(target, set())
        for nested in sorted(nested_targets):
            matched = [
                item
                for name in _name_keys(nested)
                for item in by_name.get(name, [])
            ]
            if not matched:
                add_gap(
                    'dependency-nested-model-missing',
                    '传递依赖缺少函数模型或外部契约。',
                    nested,
                )
                continue
            nested_effects = [
                item.get('effects')
                for item in matched
                if isinstance(item.get('effects'), dict)
            ]
            nested_children = {
                child
                for effect in nested_effects
                if isinstance(effect, dict)
                for child in effect.get('nested_targets', [])
                if isinstance(child, str)
            }
            edges[nested] = nested_children
            queue.append(nested)
            nested_status = (
                'observed'
                if all(item.get('status') == 'observed' for item in matched)
                else 'unknown'
            )
            nested_boundary = (
                'external'
                if any(item.get('boundary') == 'external' for item in matched)
                else 'internal'
            )
            nodes.setdefault(
                nested,
                {
                    'target': nested,
                    'status': nested_status,
                    'boundary': nested_boundary,
                    'resolved': True,
                    'contract_evidence_ids': sorted(
                        {
                            str(item.get('evidence_id'))
                            for item in matched
                            if item.get('evidence_id')
                        }
                    ),
                    'nested_targets': sorted(nested_children),
                    'effects': nested_effects,
                    'reason': (
                        None
                        if nested_status == 'observed'
                        else '依赖函数模型或其传递闭包仍包含缺口。'
                    ),
                    'locations': [],
                },
            )
            if nested_status != 'observed':
                add_gap(
                    'dependency-closure-unknown',
                    '依赖函数模型或其传递闭包仍包含缺口。',
                    nested,
                )
            if nested_boundary == 'external' and not any(
                item.get('target') == nested for item in external_boundaries
            ):
                external_boundaries.append(
                    {
                        'target': nested,
                        'status': nested_status,
                        'contract_evidence_ids': nodes[nested][
                            'contract_evidence_ids'
                        ],
                        'reason': '依赖由显式 public contract 作为外部边界提供。',
                    }
                )

    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(target: str) -> None:
        if target in visiting:
            add_gap('dependency-cycle', '依赖传递闭包包含递归环。', target)
            return
        if target in visited:
            return
        visiting.add(target)
        for nested in sorted(edges.get(target, ())):
            visit(nested)
        visiting.remove(target)
        visited.add(target)

    for target in sorted(edges):
        visit(target)

    gaps.sort(key=lambda item: (str(item['code']), str(item['target'])))
    external_boundaries.sort(key=lambda item: str(item['target']))
    ordered_nodes = [nodes[key] for key in sorted(nodes)]
    return {
        'kind': 'dependency-closure',
        'status': 'observed' if not gaps else 'unknown',
        'nodes': ordered_nodes,
        'external_boundaries': external_boundaries,
        'gaps': gaps,
        'summary': {
            'node_count': len(ordered_nodes),
            'edge_count': sum(len(value) for value in edges.values()),
            'external_boundary_count': len(external_boundaries),
            'gap_count': len(gaps),
        },
    }
