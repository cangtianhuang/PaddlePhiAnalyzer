"""Build a conservative Dependency Closure from FunctionModel artifacts."""

from __future__ import annotations

from collections.abc import Iterable

from ..canonical_io import canonical_json
from .dependency_names import dependency_name_keys as _name_keys


def _target(model: dict[str, object]) -> str | None:
    target = model.get('target')
    if isinstance(target, dict) and isinstance(
        target.get('qualified_name'), str
    ):
        return target['qualified_name']
    signature = model.get('signature')
    if isinstance(signature, dict) and isinstance(signature.get('name'), str):
        return signature['name']
    return None


def _signature(model: dict[str, object]) -> str | None:
    signature = model.get('signature')
    if isinstance(signature, dict) and isinstance(signature.get('type'), str):
        return signature['type']
    target = model.get('target')
    if isinstance(target, dict) and isinstance(target.get('signature'), str):
        return target['signature']
    return None


def _evidence_target(record: dict[str, object]) -> str | None:
    target = _target(record)
    if target:
        return target
    for value in (record.get('subject'), record.get('function')):
        if isinstance(value, str) and value:
            return value
    applicability = record.get('applicability')
    if isinstance(applicability, dict):
        value = applicability.get('target')
        if isinstance(value, str) and value:
            return value
    return None


def _trusted_external(
    record: dict[str, object], trusted_contract_ids: set[str]
) -> bool:
    if record.get('kind') == 'external-contract-review':
        return (
            record.get('authority') == 'derived'
            and record.get('status') == 'derived'
            and isinstance(record.get('facts'), dict)
            and isinstance(record.get('effects'), dict)
            and not record.get('missing_effects')
            and record.get('contract_artifact') in trusted_contract_ids
        )
    return (
        record.get('kind') == 'external-contract'
        and record.get('extraction_mode') == 'deterministic'
        and record.get('status') == 'observed'
        and isinstance(record.get('facts'), dict)
        and isinstance(record.get('effects'), dict)
        and not record.get('missing_effects')
    )


def _unqualified_name(value: str) -> str | None:
    if (
        not value
        or '::' in value
        or value.startswith('construct:')
        or value.startswith('member:')
    ):
        return None
    return value


def _lookup_keys(target: str) -> tuple[str, ...]:
    keys = _name_keys(target)
    if _unqualified_name(target) is not None:
        return keys
    return tuple(key for key in keys if _unqualified_name(key) is None)


def _canonical_name(value: str) -> str:
    name = value
    if name.startswith('construct:'):
        name = name.removeprefix('construct:')
    elif name.startswith('member:'):
        name = name.removeprefix('member:')
    if name.endswith('::<constructor>'):
        name = name.removesuffix('::<constructor>')
    parts = [part for part in name.split('::') if part]
    if len(parts) >= 2 and parts[-1] == parts[-2]:
        name = '::'.join(parts[:-1])
    return name


def _suffix_matches(name: str, target: str) -> bool:
    if not name or not target:
        return False
    if name == target:
        return True
    canonical_name = _canonical_name(name)
    canonical_target = _canonical_name(target)
    if canonical_name == canonical_target:
        return True
    if canonical_name.endswith('::' + canonical_target):
        return True
    return canonical_name.endswith('::' + target) or name.endswith(
        '::' + target
    )


def _calls(record: dict[str, object]) -> list[dict[str, object]] | None:
    calls = record.get('direct_calls')
    if isinstance(calls, list):
        return [item for item in calls if isinstance(item, dict)]
    effects = record.get('effects')
    if isinstance(effects, dict) and isinstance(
        effects.get('direct_calls'), list
    ):
        return [
            item
            if isinstance(item, dict)
            else {'target': item, 'resolved': True}
            for item in effects['direct_calls']
        ]
    if record.get('kind') in {'external-contract', 'external-contract-review'}:
        return []
    return None


def build_dependency_closure(
    root_model: tuple[str, dict[str, object]],
    model_artifacts: Iterable[tuple[str, dict[str, object]]],
    evidence_artifacts: Iterable[tuple[str, dict[str, object]]] = (),
) -> dict[str, object]:
    """Aggregate reachable function models without guessing missing nodes."""
    artifact_records = list(model_artifacts)
    evidence_records = list(evidence_artifacts)
    trusted_contract_ids = {
        artifact_id
        for artifact_id, record in evidence_records
        if record.get('kind') == 'external-contract'
        and record.get('extraction_mode') == 'deterministic'
        and record.get('status') == 'observed'
        and isinstance(record.get('facts'), dict)
        and isinstance(record.get('effects'), dict)
        and not record.get('missing_effects')
    }
    by_name: dict[str, list[tuple[str, dict[str, object]]]] = {}
    for artifact_id, model in artifact_records:
        target = _evidence_target(model)
        if target is None:
            continue
        for key in _name_keys(target):
            by_name.setdefault(key, []).append((artifact_id, model))
    for artifact_id, record in evidence_records:
        target = _evidence_target(record)
        if target:
            for key in _name_keys(target):
                by_name.setdefault(key, []).append((artifact_id, record))

    gaps: list[dict[str, object]] = []
    nodes: dict[str, dict[str, object]] = {}
    edges: list[dict[str, object]] = []
    queued: list[tuple[str, dict[str, object]]] = [root_model]
    visited: set[str] = set()

    def add_gap(code: str, target: str, message: str) -> None:
        record = {'code': code, 'target': target, 'message': message}
        if record not in gaps:
            gaps.append(record)

    def choose(
        target: str, signature: str | None
    ) -> tuple[str, dict[str, object]] | None:
        candidates = []
        # Filtered AST references may omit one or more namespace owners. Keep
        # suffix candidates, then require signature agreement or a unique
        # semantic model before selecting one.
        keys = _lookup_keys(target)
        for key in keys:
            candidates.extend(by_name.get(key, ()))
        unique = {artifact_id: model for artifact_id, model in candidates}
        if _unqualified_name(target) is None:
            unique = {
                artifact_id: model
                for artifact_id, model in unique.items()
                if (name := _evidence_target(model))
                and _suffix_matches(name, target)
            }
        reviewed_ids = {
            str(item.get('contract_artifact'))
            for item in unique.values()
            if item.get('kind') == 'external-contract-review'
            and isinstance(item.get('contract_artifact'), str)
        }
        if reviewed_ids:
            unique = {
                artifact_id: model
                for artifact_id, model in unique.items()
                if artifact_id not in reviewed_ids
            } | {
                artifact_id: model
                for artifact_id, model in unique.items()
                if model.get('kind') == 'external-contract-review'
            }
        if not unique:
            return None
        values = list(unique.items())
        if signature is not None:
            matching = [
                item for item in values if _signature(item[1]) == signature
            ]
            if matching:
                values = matching
        short = _unqualified_name(target)
        if short is not None:
            qualified_names = {
                name
                for _, model in values
                if (name := _evidence_target(model))
                and '::' in name
                and name.rsplit('::', 1)[-1] == short
            }
        else:
            qualified_names = {
                name
                for _, model in values
                if (name := _evidence_target(model))
                and _suffix_matches(name, target)
            }
        if len(qualified_names) > 1:
            add_gap(
                'dependency-model-conflict',
                target,
                '同一依赖目标存在冲突的函数模型。',
            )
            return None
        if len(qualified_names) == 1:
            selected_name = next(iter(qualified_names))
            named = [
                item
                for item in values
                if _evidence_target(item[1]) == selected_name
            ]
            signatures = {_signature(model) for _, model in named}
            signatures.discard(None)
            if len(signatures) > 1:
                add_gap(
                    'dependency-model-conflict',
                    target,
                    '同一依赖目标存在冲突的函数模型。',
                )
                return None
            return named[0]
        if len({canonical_json(model) for _, model in values}) > 1:
            add_gap(
                'dependency-model-conflict',
                target,
                '同一依赖目标存在冲突的函数模型。',
            )
            return None
        return values[0]

    while queued:
        artifact_id, model = queued.pop(0)
        target = _evidence_target(model)
        if target is None:
            add_gap(
                'function-model-target-invalid',
                '<unknown>',
                '函数模型缺少精确 target。',
            )
            continue
        if target in visited:
            continue
        visited.add(target)
        status = model.get('status')
        if (
            model.get('kind') == 'external-contract-review'
            and status == 'derived'
        ):
            status = 'observed'
        status = (
            status
            if status in {'observed', 'incomplete', 'unknown', 'conflict'}
            else 'unknown'
        )
        if model.get('gaps'):
            status = 'incomplete' if status == 'observed' else status
        is_external = model.get('kind') in {
            'external-contract',
            'external-contract-review',
        }
        node = {'target': target, 'status': status}
        node['contract_evidence' if is_external else 'function_model'] = (
            artifact_id
        )
        nodes[target] = node
        if is_external and not _trusted_external(model, trusted_contract_ids):
            add_gap(
                'dependency-contract-untrusted',
                target,
                '外部契约不是可审计的 deterministic/derived evidence。',
            )
        if model.get('gaps'):
            add_gap(
                'dependency-model-incomplete',
                target,
                '依赖函数模型包含未闭合缺口。',
            )
        calls = _calls(model)
        if not isinstance(calls, list):
            add_gap(
                'function-model-calls-missing',
                target,
                '函数模型缺少 direct_calls。',
            )
            continue
        for call in calls:
            if not isinstance(call, dict) or not isinstance(
                call.get('target'), str
            ):
                add_gap(
                    'dependency-target-invalid',
                    target,
                    '直接调用记录缺少 target。',
                )
                continue
            callee = call['target']
            resolved = call.get('resolved') is True
            edge = {'caller': target, 'callee': callee, 'resolved': resolved}
            signature = call.get('signature')
            if isinstance(signature, str) and signature:
                edge['signature'] = signature
            edges.append(edge)
            if not resolved:
                add_gap('dependency-unresolved', callee, '直接调用目标未解析。')
                continue
            selected = choose(
                callee, signature if isinstance(signature, str) else None
            )
            if selected is None:
                if not any(item['target'] == callee for item in gaps):
                    add_gap(
                        'dependency-model-missing', callee, '依赖缺少函数模型。'
                    )
                continue
            selected_target = _evidence_target(selected[1])
            if selected_target:
                edge['callee'] = selected_target
            queued.append(selected)

    graph: dict[str, list[str]] = {}
    for edge in edges:
        graph.setdefault(edge['caller'], []).append(edge['callee'])
    visiting: set[str] = set()
    complete: set[str] = set()

    def visit(target: str) -> None:
        if target in visiting:
            add_gap('dependency-cycle', target, '依赖传递闭包包含递归环。')
            return
        if target in complete:
            return
        visiting.add(target)
        for child in graph.get(target, ()):
            visit(child)
        visiting.remove(target)
        complete.add(target)

    visit(_target(root_model[1]) or '<unknown>')
    gaps.sort(key=lambda item: (str(item['code']), str(item['target'])))
    edges.sort(key=lambda item: (item['caller'], item['callee']))
    ordered_nodes = [nodes[key] for key in sorted(nodes)]
    status = (
        'observed'
        if not gaps
        and all(item['status'] == 'observed' for item in ordered_nodes)
        else 'unknown'
    )
    return {
        'schema_version': 1,
        'kind': 'dependency-closure',
        'root_target': _target(root_model[1]) or '<unknown>',
        'nodes': ordered_nodes,
        'edges': edges,
        'gaps': gaps,
        'status': status,
        'completeness': {
            'complete': status == 'observed',
            'node_count': len(ordered_nodes),
            'edge_count': len(edges),
        },
        'provenance': {
            'function_model_artifacts': sorted(
                {artifact_id for artifact_id, _ in artifact_records}
                | {root_model[0]}
            ),
            'contract_artifacts': sorted(
                {artifact_id for artifact_id, _ in evidence_records}
            ),
        },
    }
