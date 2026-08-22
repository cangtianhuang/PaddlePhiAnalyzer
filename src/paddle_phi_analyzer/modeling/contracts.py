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


@dataclass(frozen=True)
class ContractBinding:
    """One normalized target binding and its evidence identity."""

    target: str
    status: str
    evidence_ids: tuple[str, ...]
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
        if all(item.get('status') == 'observed' for item in records):
            return ContractBinding(
                target=target,
                status='observed',
                evidence_ids=tuple(
                    sorted(str(item['evidence_id']) for item in records)
                ),
            )
        return ContractBinding(
            target=target,
            status='unknown',
            evidence_ids=tuple(
                sorted(str(item['evidence_id']) for item in records)
            ),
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
        status = 'observed' if _is_complete(record) else 'unknown'
        item = {
            'evidence_id': evidence_id,
            'source': source,
            'status': status,
            'function': record.get('function')
            or (record.get('candidate') or {}).get('function')
            if isinstance(record.get('candidate'), dict)
            else record.get('function'),
            'resolution': record.get('resolution'),
        }
        sources.append(item)
        for name in names:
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
