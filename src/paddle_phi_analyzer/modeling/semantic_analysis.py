"""Semantic AST analysis composed with the existing IR lowering."""

from __future__ import annotations

from pathlib import Path

from ..frontend.clang_ast import AstUnit, FunctionResolutionError
from ..frontend.semantic_analysis import analyze_ast_unit
from .contracts import ContractIndex
from .kernel_semantics import build_kernel_semantic_model
from .lowering import lower_ast_function


def _relative_source(
    source: object, *, project_root: Path
) -> dict[str, object] | None:
    file_value = getattr(source, 'file', None)
    line = getattr(source, 'line', None)
    column = getattr(source, 'column', None)
    if not isinstance(file_value, str) or not isinstance(line, int):
        return None
    if not isinstance(column, int):
        return None
    try:
        path = Path(file_value).resolve().relative_to(project_root.resolve())
    except ValueError:
        return None
    return {'path': path.as_posix(), 'line': line, 'column': column}


def _lowering_facts(
    unit: AstUnit,
    entry: str,
    project_root: Path,
    *,
    expected_type: str | None = None,
    target_dtype: str | None = None,
    contracts: ContractIndex | None = None,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    gaps: list[dict[str, object]] = []
    matches = unit.find_functions(entry)
    definitions = tuple(
        node
        for node in matches
        if any(child.kind == 'CompoundStmt' for child in node.children)
    )
    try:
        selected = unit.resolve_function(entry, expected_type=expected_type)
        lowering = lower_ast_function(unit, selected)
    except FunctionResolutionError as error:
        candidate_types = sorted(
            {node.type_name or '<unknown type>' for node in error.candidates}
        )
        gaps.append(
            {
                'code': (
                    'semantic-entry-ambiguous'
                    if matches
                    else 'semantic-entry-not-found'
                ),
                'message': str(error),
                'entry': entry,
                'expected_type': expected_type,
                'definition_count': len(definitions),
                'candidate_count': len(matches),
                'candidate_types': candidate_types,
            }
        )
        return (
            {
                'entry': entry,
                'entry_resolution': {
                    'status': 'ambiguous' if matches else 'not_found',
                    'expected_type': expected_type,
                    'candidate_types': candidate_types,
                },
                'status': 'error',
                'ast_kind_counts': {},
                'lowered_ast_kind_counts': {},
                'opaque_ast_kind_counts': {},
                'unaccounted_ast_kind_counts': {},
            },
            gaps,
        )
    except (KeyError, ValueError, TypeError) as error:
        return (
            {
                'entry': entry,
                'entry_resolution': {
                    'status': 'unresolved',
                    'expected_type': expected_type,
                },
                'status': 'error',
                'ast_kind_counts': {},
                'lowered_ast_kind_counts': {},
                'opaque_ast_kind_counts': {},
                'unaccounted_ast_kind_counts': {},
            },
            [
                {
                    'code': 'semantic-lowering-failed',
                    'message': str(error),
                    'entry': entry,
                }
            ],
        )
    if lowering.opaque_ast_kind_counts:
        gaps.append(
            {
                'code': 'semantic-lowering-opaque',
                'message': '部分 AST 节点只能保留为 Opaque，未进入结构化 IR。',
                'entry': entry,
                'kinds': sorted(lowering.opaque_ast_kind_counts),
            }
        )
    if lowering.unaccounted_ast_kind_counts:
        gaps.append(
            {
                'code': 'semantic-lowering-unaccounted',
                'message': '部分 AST 节点没有 lowering 归属。',
                'entry': entry,
                'kinds': sorted(lowering.unaccounted_ast_kind_counts),
            }
        )
    kernel_model, model_gaps = build_kernel_semantic_model(
        lowering,
        source=unit.source,
        project_root=project_root,
        target_dtype=target_dtype,
        contracts=contracts,
    )
    existing_gap_codes = {
        str(item.get('code'))
        for item in gaps
        if isinstance(item, dict) and item.get('code') is not None
    }
    gaps.extend(
        item
        for item in model_gaps
        if item.get('code') not in existing_gap_codes
        and item.get('code')
        not in {
            'kernel-model-opaque-expression',
            'kernel-model-unaccounted-node',
        }
    )
    kernel_model['function_candidates'] = [
        {
            'name': node.name,
            'kind': node.kind,
            'type': node.type_name,
            'has_body': any(
                child.kind == 'CompoundStmt' for child in node.children
            ),
        }
        for node in matches
    ]
    kernel_model['summary']['function_candidate_count'] = len(matches)
    return (
        {
            'entry': entry,
            'entry_resolution': {
                'status': 'selected',
                'expected_type': expected_type,
                'selected_type': selected.type_name,
            },
            'status': 'partial' if gaps else 'complete',
            'function_location': _relative_source(
                lowering.function.meta.source, project_root=project_root
            ),
            'ast_kind_counts': lowering.ast_kind_counts,
            'lowered_ast_kind_counts': lowering.lowered_ast_kind_counts,
            'opaque_ast_kind_counts': lowering.opaque_ast_kind_counts,
            'unaccounted_ast_kind_counts': lowering.unaccounted_ast_kind_counts,
            'opaque_reasons': list(lowering.opaque_reasons),
            'skipped_reasons': list(lowering.skipped_reasons),
            'kernel_model': kernel_model,
        },
        gaps,
    )


def analyze_semantic_ast(
    unit: AstUnit,
    *,
    project_root: Path,
    entry: str | None = None,
    entry_type: str | None = None,
    target_dtype: str | None = None,
    contracts: ContractIndex | None = None,
) -> dict[str, object]:
    lowering_facts = None
    if entry is not None:

        def lowering_facts(current, name, root):
            return _lowering_facts(
                current,
                name,
                root,
                expected_type=entry_type,
                target_dtype=target_dtype,
                contracts=contracts,
            )

    result = analyze_ast_unit(
        unit,
        project_root=project_root,
        entry=entry,
        lowering_facts=lowering_facts,
    )
    lowering = result.get('lowering')
    if isinstance(lowering, dict):
        kernel_model = lowering.get('kernel_model')
        if isinstance(kernel_model, dict):
            result['kernel_model'] = kernel_model
    return result
