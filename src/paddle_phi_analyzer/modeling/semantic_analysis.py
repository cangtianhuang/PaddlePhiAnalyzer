"""Semantic AST analysis composed with the existing IR lowering."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..frontend.clang_ast import AstNode, AstUnit, FunctionResolutionError
from ..frontend.entry_ast import called_target
from .contracts import ContractIndex
from .kernel_semantics import build_kernel_semantic_model
from .lowering import lower_ast_function

SEMANTIC_ANALYSIS_SCHEMA_VERSION = 1

_FUNCTION_KINDS = {
    'FunctionDecl',
    'CXXMethodDecl',
    'CXXConstructorDecl',
    'CXXConversionDecl',
}
_CALL_KINDS = {
    'CallExpr',
    'CXXMemberCallExpr',
    'CXXConstructExpr',
    'CXXOperatorCallExpr',
}
_BRANCH_KINDS = {
    'IfStmt',
    'SwitchStmt',
    'WhileStmt',
    'DoStmt',
    'ForStmt',
    'CXXForRangeStmt',
}
_CAST_KINDS = {
    'CStyleCastExpr',
    'CXXFunctionalCastExpr',
    'CXXReinterpretCastExpr',
    'CXXStaticCastExpr',
    'ImplicitCastExpr',
}
_MEMORY_NAMES = {
    'malloc',
    'calloc',
    'realloc',
    'memcpy',
    'memmove',
    'cudaMemcpy',
    'cudaMemcpyAsync',
    'cudaMalloc',
    'cudaMallocAsync',
    'Alloc',
    'Allocate',
}
_TENSOR_NAMES = {'numel', 'dims', 'dim', 'shape', 'size'}


class SemanticAnalysisError(ValueError):
    pass


def _relative_location(
    location: object, *, project_root: Path
) -> dict[str, object] | None:
    if location is None:
        return None
    file_value = getattr(location, 'file', None)
    line = getattr(location, 'line', None)
    column = getattr(location, 'column', None)
    if not isinstance(file_value, str) or not file_value:
        return None
    if not isinstance(line, int) or (
        column is not None and not isinstance(column, int)
    ):
        return None
    try:
        path = Path(file_value).resolve().relative_to(project_root.resolve())
    except ValueError:
        return None
    return {'path': path.as_posix(), 'line': line, 'column': column}


def _short_name(node: AstNode) -> str | None:
    value = (
        node.canonical_type_name or node.type_name
        if node.kind
        in {
            'CXXConstructExpr',
            'CXXTemporaryObjectExpr',
            'CXXUnresolvedConstructExpr',
        }
        else (node.referenced_name or node.name)
    )
    return value if isinstance(value, str) and value else None


def _call_fact(node: AstNode, *, project_root: Path) -> dict[str, object]:
    target: str | None = None
    resolved = False
    if node.kind not in {
        'CXXConstructExpr',
        'CXXTemporaryObjectExpr',
        'CXXUnresolvedConstructExpr',
    }:
        try:
            target, resolved = called_target(node.to_dict())
        except (TypeError, ValueError):
            target = _short_name(node)
    else:
        target = node.canonical_type_name or node.type_name
        if target is not None:
            target = f'construct:{target}'
        resolved = target is not None
    return {
        'kind': node.kind,
        'target': target,
        'resolved': resolved,
        'result_type': node.type_name,
        'location': _relative_location(
            node.location, project_root=project_root
        ),
        'argument_count': max(len(node.children) - 1, 0),
    }


def _function_fact(node: AstNode, *, project_root: Path) -> dict[str, object]:
    parameters = [
        child.type_name
        for child in node.children
        if child.kind == 'ParmVarDecl'
    ]
    return {
        'kind': node.kind,
        'name': node.name,
        'type': node.type_name,
        'parameter_types': parameters,
        'has_body': any(
            child.kind == 'CompoundStmt' for child in node.children
        ),
        'location': _relative_location(
            node.location, project_root=project_root
        ),
    }


def _cast_fact(node: AstNode, *, project_root: Path) -> dict[str, object]:
    return {
        'kind': node.kind,
        'cast_kind': node.cast_kind,
        'explicit': node.kind != 'ImplicitCastExpr',
        'source_type': node.children[0].type_name if node.children else None,
        'target_type': node.type_name,
        'location': _relative_location(
            node.location, project_root=project_root
        ),
    }


def analyze_ast_unit(
    unit: AstUnit,
    *,
    project_root: Path,
    entry: str | None = None,
    lowering_facts: Callable[
        [AstUnit, str, Path], tuple[dict[str, object], list[dict[str, object]]]
    ]
    | None = None,
) -> dict[str, object]:
    """Extract stable semantic facts and optional kernel lowering facts."""
    root = project_root.resolve()
    nodes = unit.root.walk()
    kinds = Counter(node.kind for node in nodes)
    function_declarations = [
        _function_fact(node, project_root=root)
        for node in nodes
        if node.kind in _FUNCTION_KINDS
    ]
    function_definitions = [
        item for item in function_declarations if item['has_body'] is True
    ]
    calls = [
        _call_fact(node, project_root=root)
        for node in nodes
        if node.kind in _CALL_KINDS
    ]
    tensor_calls = [
        item
        for item in calls
        if isinstance(item.get('target'), str)
        and item['target'].rsplit('::', 1)[-1] in _TENSOR_NAMES
    ]
    memory_calls = [
        item
        for item in calls
        if isinstance(item.get('target'), str)
        and item['target'].rsplit('::', 1)[-1] in _MEMORY_NAMES
    ]
    casts = [
        _cast_fact(node, project_root=root)
        for node in nodes
        if node.kind in _CAST_KINDS
    ]
    diagnostics = (
        [{'code': 'clang-diagnostics', 'message': unit.diagnostics.strip()}]
        if unit.diagnostics.strip()
        else []
    )
    gaps: list[dict[str, object]] = []
    lowering: dict[str, object] | None = None
    if entry and lowering_facts is not None:
        lowering, lowering_gaps = lowering_facts(unit, entry, root)
        gaps.extend(lowering_gaps)
    elif entry:
        gaps.append(
            {
                'code': 'semantic-lowering-not-enabled',
                'message': '当前调用只启用 AST 事实，未启用 IR lowering。',
                'entry': entry,
            }
        )
    if not function_definitions:
        gaps.append(
            {
                'code': 'semantic-no-function',
                'message': 'AST 中没有可建模的函数定义。',
            }
        )
    return {
        'schema_version': SEMANTIC_ANALYSIS_SCHEMA_VERSION,
        'analysis_format': 'clang-semantic-facts-v1',
        'source': unit.source.resolve().relative_to(root).as_posix(),
        'command': list(unit.command),
        'entry': entry,
        'facts': {
            'ast_node_count': len(nodes),
            'ast_kind_counts': dict(sorted(kinds.items())),
            'function_count': len(function_definitions),
            'function_declaration_count': len(function_declarations),
            'function_definitions': function_definitions,
            'function_declarations': function_declarations,
            'call_count': len(calls),
            'calls': calls,
            'branch_count': sum(kinds[kind] for kind in _BRANCH_KINDS),
            'cast_count': sum(kinds[kind] for kind in _CAST_KINDS),
            'casts': casts,
            'cuda_launch_count': kinds['CUDAKernelCallExpr'],
            'tensor_query_count': len(tensor_calls),
            'tensor_queries': tensor_calls,
            'memory_operation_count': len(memory_calls),
            'memory_operations': memory_calls,
        },
        'lowering': lowering,
        'diagnostics': diagnostics,
        'gaps': gaps,
        'coverage': {
            'semantic_frontend': 'clang-semantic-v1',
            'has_entry_model': lowering is not None,
            'complete': not gaps,
        },
    }


def load_ast_artifact(path: Path) -> AstUnit:
    try:
        import json

        payload: Any = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeError, ValueError) as error:
        raise SemanticAnalysisError(f'无法读取 AST artifact：{path}') from error
    if not isinstance(payload, dict):
        raise SemanticAnalysisError('AST artifact 根节点必须是对象')
    try:
        return AstUnit.from_dict(payload)
    except ValueError as error:
        raise SemanticAnalysisError(str(error)) from error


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
        selected = unit.resolve_function(
            entry,
            expected_type=expected_type,
            expected_template_type=target_dtype,
        )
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
                'target_dtype': target_dtype,
                'definition_count': len(definitions),
                'candidate_count': len(matches),
                'candidate_types': candidate_types,
                'candidate_template_types': [
                    [
                        child.type_name
                        for child in node.children
                        if child.kind == 'TemplateArgument'
                        and child.type_name is not None
                    ]
                    for node in error.candidates
                ],
            }
        )
        return (
            {
                'entry': entry,
                'entry_resolution': {
                    'status': 'ambiguous' if matches else 'not_found',
                    'expected_type': expected_type,
                    'target_dtype': target_dtype,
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
                    'target_dtype': target_dtype,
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
                'target_dtype': target_dtype,
                'selected_type': selected.type_name,
                'selected_template_types': [
                    child.type_name
                    for child in selected.children
                    if child.kind == 'TemplateArgument'
                    and child.type_name is not None
                ],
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
