"""Kernel-independent function contract evidence.

The semantic frontend only observes calls.  This module binds those calls to
already-produced function models or explicitly supplied public contracts.  It
never infers a contract from a function name alone: a binding is observed only
when the source evidence is complete and contains no gaps.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ContractEvidenceError(ValueError):
    """Invalid or unverifiable contract evidence."""


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(',', ':'), sort_keys=True
    ).encode('utf-8')


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise ContractEvidenceError(f'无法读取契约资料：{path}') from error


def _read(path: Path) -> dict[str, Any]:
    try:
        value: Any = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ContractEvidenceError(f'无法读取契约资料：{path}') from error
    if not isinstance(value, dict):
        raise ContractEvidenceError(f'契约资料根节点必须是对象：{path}')
    return value


def _name_keys(value: object) -> tuple[str, ...]:
    if not isinstance(value, str) or not value:
        return ()
    names = {value}
    if value.startswith('construct:'):
        names.add(value.removeprefix('construct:'))
    if value.endswith('::<constructor>'):
        names.add(value.removesuffix('::<constructor>'))
        names.add('construct:' + value.removesuffix('::<constructor>'))
    if value.startswith('member:'):
        names.add(value.removeprefix('member:'))
    short = value.rsplit('::', 1)[-1]
    if short and short != value and not short.startswith('<'):
        names.add(short)
    return tuple(sorted(names))


def _record_names(record: dict[str, Any]) -> tuple[str, ...]:
    values: list[object] = [record.get('function'), record.get('target')]
    candidate = record.get('candidate')
    if isinstance(candidate, dict):
        values.extend((candidate.get('function'), candidate.get('target')))
    functions = record.get('functions')
    if isinstance(functions, list):
        values.extend(
            item.get('function') for item in functions if isinstance(item, dict)
        )
    names: set[str] = set()
    for value in values:
        names.update(_name_keys(value))
    return tuple(sorted(names))


def _is_complete(record: dict[str, Any]) -> bool:
    resolution = record.get('resolution')
    functions = record.get('functions')
    gaps = record.get('gaps')
    parse = record.get('parse')
    if resolution not in {'modeled', 'observed', 'public_contract'}:
        return False
    if not isinstance(functions, list) or not functions:
        return False
    if not isinstance(gaps, list) or gaps:
        return False
    if isinstance(parse, dict) and parse.get('status') in {
        'failed',
        'not_applicable',
    }:
        return False
    return all(isinstance(item, dict) for item in functions)


def _nested_targets(record: dict[str, Any]) -> tuple[str, ...]:
    values: list[object] = []
    functions = record.get('functions')
    if isinstance(functions, list):
        for function in functions:
            if not isinstance(function, dict):
                continue
            nested = function.get('new_dependency_candidates')
            if isinstance(nested, list):
                values.extend(
                    item.get('function')
                    for item in nested
                    if isinstance(item, dict)
                )
    return tuple(sorted({value for value in values if isinstance(value, str)}))


def _function_effects(record: dict[str, Any]) -> dict[str, object]:
    """Keep a small, generic summary for transitive proof obligations."""
    functions = record.get('functions')
    if not isinstance(functions, list):
        return {
            'function_count': 0,
            'branch_count': 0,
            'return_count': 0,
            'direct_call_count': 0,
            'parameter_access': [],
            'returns': [],
            'direct_calls': [],
            'nested_targets': [],
        }
    parameter_access = [
        access
        for item in functions
        if isinstance(item, dict)
        for access in item.get('parameter_access', [])
        if isinstance(access, dict)
    ]
    returns = [
        result
        for item in functions
        if isinstance(item, dict)
        for result in item.get('returns', [])
        if isinstance(result, dict)
    ]
    direct_calls = [
        call
        for item in functions
        if isinstance(item, dict)
        for call in item.get('direct_calls', [])
        if isinstance(call, dict)
    ]
    return {
        'function_count': len(functions),
        'branch_count': sum(
            len(item.get('branches', []))
            for item in functions
            if isinstance(item, dict)
            and isinstance(item.get('branches', []), list)
        ),
        'return_count': sum(
            len(item.get('returns', []))
            for item in functions
            if isinstance(item, dict)
            and isinstance(item.get('returns', []), list)
        ),
        'direct_call_count': sum(
            len(item.get('direct_calls', []))
            for item in functions
            if isinstance(item, dict)
            and isinstance(item.get('direct_calls', []), list)
        ),
        'parameter_access': parameter_access,
        'returns': returns,
        'direct_calls': direct_calls,
        'nested_targets': list(_nested_targets(record)),
    }


@dataclass(frozen=True)
class ContractBinding:
    """One normalized target binding and its evidence identity."""

    target: str
    status: str
    evidence_ids: tuple[str, ...]
    effects: tuple[dict[str, object], ...] = ()
    reason: str | None = None


@dataclass(frozen=True)
class ContractIndex:
    """Immutable index used while lowering a semantic artifact."""

    bindings: dict[str, tuple[dict[str, object], ...]]
    sources: tuple[dict[str, object], ...]

    def bind(self, target: str) -> ContractBinding:
        keys = _name_keys(target)
        records = tuple(
            item for key in keys for item in self.bindings.get(key, ())
        )
        unique: dict[str, dict[str, object]] = {
            str(item['evidence_id']): item for item in records
        }
        records = tuple(unique.values())
        if not records:
            return ContractBinding(
                target=target,
                status='unknown',
                evidence_ids=(),
                reason='没有提供匹配的函数契约证据。',
            )
        effects = tuple(
            dict(item.get('effects', {}))
            for item in records
            if isinstance(item.get('effects'), dict)
        )
        if all(item.get('status') == 'observed' for item in records):
            return ContractBinding(
                target=target,
                status='observed',
                evidence_ids=tuple(
                    sorted(str(item['evidence_id']) for item in records)
                ),
                effects=effects,
            )
        return ContractBinding(
            target=target,
            status='unknown',
            evidence_ids=tuple(
                sorted(str(item['evidence_id']) for item in records)
            ),
            effects=effects,
            reason='匹配的函数模型仍包含缺口，不能闭合调用契约。',
        )


def build_contract_index(
    records: Iterable[tuple[Path | None, dict[str, Any]]],
    *,
    project_root: Path | None = None,
) -> ContractIndex:
    """Build an index from model records and public contract artifacts."""
    bindings: dict[str, list[dict[str, object]]] = {}
    sources: list[dict[str, object]] = []
    entries: dict[str, dict[str, Any]] = {}
    for path, record in records:
        names = _record_names(record)
        if not names:
            continue
        if path is not None:
            evidence_id = _sha256(path)
            if project_root is not None:
                source = path.relative_to(project_root.resolve()).as_posix()
            else:
                source = path.as_posix()
        else:
            evidence_id = hashlib.sha256(_canonical(record)).hexdigest()
            source = None
        evidence = {
            'evidence_id': evidence_id,
            'source': source,
            'status': 'unknown',
            'function': record.get('function')
            or (record.get('candidate') or {}).get('function')
            if isinstance(record.get('candidate'), dict)
            else record.get('function'),
            'resolution': record.get('resolution'),
            'boundary': (
                'external'
                if isinstance(record.get('parse'), dict)
                and record['parse'].get('status') == 'public_contract'
                else 'internal'
            ),
            'effects': _function_effects(record),
        }
        entries[evidence_id] = {
            'record': record,
            'names': names,
            'evidence': evidence,
        }

    names_to_ids: dict[str, set[str]] = {}
    for evidence_id, entry in entries.items():
        for name in entry['names']:
            names_to_ids.setdefault(name, set()).add(evidence_id)

    status_cache: dict[str, str] = {}

    def status_for(evidence_id: str, stack: tuple[str, ...] = ()) -> str:
        cached = status_cache.get(evidence_id)
        if cached is not None:
            return cached
        if evidence_id in stack:
            return 'unknown'
        entry = entries[evidence_id]
        record = entry['record']
        if not _is_complete(record):
            status_cache[evidence_id] = 'unknown'
            return 'unknown'
        nested_statuses: list[str] = []
        for target in _nested_targets(record):
            candidate_ids = set()
            for key in _name_keys(target):
                candidate_ids.update(names_to_ids.get(key, set()))
            if not candidate_ids:
                nested_statuses.append('unknown')
                continue
            nested_statuses.append(
                'observed'
                if all(
                    status_for(candidate, (*stack, evidence_id)) == 'observed'
                    for candidate in candidate_ids
                )
                else 'unknown'
            )
        status = (
            'observed'
            if all(value == 'observed' for value in nested_statuses)
            else 'unknown'
        )
        status_cache[evidence_id] = status
        return status

    for evidence_id, entry in entries.items():
        entry['evidence']['status'] = status_for(evidence_id)
        item = entry['evidence']
        sources.append(item)
        for name in entry['names']:
            bindings.setdefault(name, []).append(item)
    frozen = {
        key: tuple(
            sorted(
                values,
                key=lambda item: str(item['evidence_id']),
            )
        )
        for key, values in bindings.items()
    }
    sources.sort(key=lambda item: str(item['evidence_id']))
    return ContractIndex(bindings=frozen, sources=tuple(sources))


def load_contract_index(
    paths: Iterable[Path], *, project_root: Path
) -> ContractIndex:
    """Load JSON model records while enforcing project-root containment."""
    records: list[tuple[Path, dict[str, Any]]] = []
    root = project_root.resolve()
    for raw_path in sorted({Path(path) for path in paths}, key=str):
        path = raw_path.resolve()
        try:
            path.relative_to(root)
        except ValueError as error:
            raise ContractEvidenceError(
                '契约资料必须位于 project-root 内'
            ) from error
        records.append((path, _read(path)))
    return build_contract_index(records, project_root=root)


def contract_source_digest(index: ContractIndex) -> str:
    """Return a stable digest for artifact identity and cache validation."""
    return hashlib.sha256(_canonical(index.sources)).hexdigest()


def contract_source_records(index: ContractIndex) -> list[dict[str, object]]:
    return [dict(item) for item in index.sources]
