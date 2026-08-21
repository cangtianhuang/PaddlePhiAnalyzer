"""Generic file analysis record composed from a deterministic inventory."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from ..frontend.file_inventory import FileInventory
from ..frontend.language_analysis import analyze_file, frontend_metadata
from .generic_proof import assess_generic_static_proof
from .rules import rule_pack_for_target

GENERIC_ANALYSIS_SCHEMA_VERSION = 1


class GenericAnalysisError(ValueError):
    pass


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(',', ':'), sort_keys=True
    ).encode('utf-8')


def _stable_id(prefix: str, value: object) -> str:
    return prefix + hashlib.sha256(_canonical_json(value)).hexdigest()[:16]


def _verify_entry(path: Path, *, size: int, sha256: str) -> None:
    try:
        content = path.read_bytes()
    except OSError as error:
        raise GenericAnalysisError(f'清单文件无法读取：{path}') from error
    if len(content) != size or hashlib.sha256(content).hexdigest() != sha256:
        raise GenericAnalysisError(f'清单文件在分析期间发生变化：{path}')


def _normalize_facts(
    facts: dict[str, object], *, project_root: Path
) -> dict[str, object]:
    result = dict(facts)
    registrations = result.get('kernel_registrations')
    if isinstance(registrations, list):
        normalized = []
        for item in registrations:
            if not isinstance(item, dict):
                continue
            record = dict(item)
            source = record.get('source')
            if isinstance(source, str):
                try:
                    record['source'] = (
                        Path(source)
                        .resolve()
                        .relative_to(project_root.resolve())
                        .as_posix()
                    )
                except ValueError:
                    record['source'] = None
            normalized.append(record)
        result['kernel_registrations'] = normalized
    return result


def _normalize_diagnostic(
    diagnostic: dict[str, object], *, path: Path, project_root: Path
) -> dict[str, object]:
    result = dict(diagnostic)
    source = result.get('source')
    if isinstance(source, str):
        try:
            result['source'] = (
                Path(source)
                .resolve()
                .relative_to(project_root.resolve())
                .as_posix()
            )
        except ValueError:
            result['source'] = None
    result['path'] = path.relative_to(project_root.resolve()).as_posix()
    return result


def compose_generic_analysis(
    inventory: FileInventory,
    *,
    project_root: Path,
    semantic: dict[str, object] | None = None,
) -> dict[str, object]:
    root = project_root.resolve()
    rule_pack = rule_pack_for_target(inventory.target)
    inventory_record = inventory.to_dict(root)
    inventory_sha256 = hashlib.sha256(
        _canonical_json(inventory_record)
    ).hexdigest()
    files = []
    gaps = []
    diagnostics = list(inventory.diagnostics)
    statuses: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    for entry in inventory.entries:
        _verify_entry(entry.path, size=entry.size, sha256=entry.sha256)
        analysis = analyze_file(entry.path, language=entry.language)
        _verify_entry(entry.path, size=entry.size, sha256=entry.sha256)
        record = analysis.to_dict(root)
        record['facts'] = _normalize_facts(analysis.facts, project_root=root)
        files.append(record)
        statuses[analysis.parse_status] += 1
        languages[analysis.language] += 1
        diagnostics.extend(
            _normalize_diagnostic(item, path=entry.path, project_root=root)
            for item in analysis.diagnostics
        )
        for item in analysis.gaps:
            identity = {
                'path': entry.path.relative_to(root).as_posix(),
                **item,
            }
            gaps.append(
                {
                    'gap_id': _stable_id('gap-', identity),
                    **identity,
                }
            )
    semantic_record: dict[str, object] | None = None
    semantic_sha256: str | None = None
    if semantic is not None:
        semantic_record = dict(semantic)
        semantic_source = semantic_record.get('source')
        entry_paths = {
            entry.path.relative_to(root).as_posix()
            for entry in inventory.entries
        }
        if (
            not isinstance(semantic_source, str)
            or semantic_source not in entry_paths
        ):
            raise GenericAnalysisError('语义 AST 的 source 不属于当前目标清单')
        semantic_target_id = semantic_record.get('target_id')
        if (
            semantic_target_id is not None
            and semantic_target_id != inventory.target.target_id
        ):
            raise GenericAnalysisError('语义 AST 的 target_id 与当前目标不一致')
        semantic_record['target_id'] = inventory.target.target_id
        semantic_record['target_kind'] = inventory.target.kind
        source_path = root / semantic_source
        try:
            source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
        except OSError as error:
            raise GenericAnalysisError(
                f'语义 AST 的 source 无法读取：{source_path}'
            ) from error
        declared_source_sha256 = semantic_record.get('source_sha256')
        if (
            declared_source_sha256 is not None
            and declared_source_sha256 != source_sha256
        ):
            raise GenericAnalysisError(
                '语义 AST 的 source_sha256 与当前源文件不一致'
            )
        semantic_record['source_sha256'] = source_sha256
        semantic_sha256 = hashlib.sha256(
            _canonical_json(semantic_record)
        ).hexdigest()
        semantic_gaps = semantic_record.get('gaps')
        if isinstance(semantic_gaps, list):
            for item in semantic_gaps:
                if not isinstance(item, dict):
                    continue
                identity = {'path': semantic_source, **item}
                gaps.append(
                    {
                        'gap_id': _stable_id('gap-', identity),
                        **identity,
                    }
                )
    proof = assess_generic_static_proof(
        target=inventory.target.to_dict(root),
        files=files,
        semantic=semantic_record,
        inventory_truncated=inventory.truncated,
        existing_gaps=gaps,
    )
    rule_gap = {
        'code': 'generic-rule-does-not-prove-safety',
        'message': (
            '通用规则只在 generic-static-proof-v1 证明门通过时给出有限范围结论；'
            '其他情况保留为 unknown。'
        ),
    }
    if not proof['eligible']:
        gaps.append(
            {
                'gap_id': _stable_id('gap-', rule_gap),
                'path': None,
                **rule_gap,
            }
        )
    return {
        'schema_version': GENERIC_ANALYSIS_SCHEMA_VERSION,
        'analysis_format': 'generic-analysis-v1',
        'target': inventory.target.to_dict(root),
        'inventory_sha256': inventory_sha256,
        'rule_set': rule_pack.rule_set,
        'classification_rule_set': rule_pack.classification_rule_set,
        'result': 'supported_static' if proof['eligible'] else 'unknown',
        'result_text': (
            '通用静态证明门通过：入口范围内没有未建模边界操作'
            if proof['eligible']
            else '已完成通用静态检查，但通用证明义务未闭合'
        ),
        'files': files,
        'summary': {
            'file_count': len(files),
            'language_counts': dict(sorted(languages.items())),
            'parse_status_counts': dict(sorted(statuses.items())),
            'diagnostic_count': len(diagnostics),
            'gap_count': len(gaps),
            'inventory_truncated': inventory.truncated,
        },
        'coverage': {
            'frontends': list(frontend_metadata()),
            'rule_pack': rule_pack.metadata(),
            'covered_file_count': sum(
                count
                for status, count in statuses.items()
                if status in {'parsed', 'lexical', 'text'}
            ),
            'unsupported_file_count': statuses['unsupported'],
            'error_file_count': statuses['error'],
        },
        'diagnostics': diagnostics,
        'gaps': gaps,
        'supported_static_gate': {
            'eligible': proof['eligible'],
            'reason': proof['reason'],
        },
        'generic_proof': proof,
        'semantic': semantic_record,
        'semantic_sha256': semantic_sha256,
    }
