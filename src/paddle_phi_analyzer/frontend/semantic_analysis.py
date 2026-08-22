"""Semantic facts extracted from a normalized Clang AST artifact."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .clang_ast import AstNode, AstUnit
from .entry_ast import called_target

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
    if node.kind == 'CXXConstructExpr':
        value = node.type_name
    else:
        value = node.referenced_name or node.name
    if not isinstance(value, str) or not value:
        return None
    return value


def _call_fact(node: AstNode, *, project_root: Path) -> dict[str, object]:
    target: str | None = None
    resolved = False
    if node.kind != 'CXXConstructExpr':
        try:
            payload = node.to_dict()
            target, resolved = called_target(payload)
        except (TypeError, ValueError):
            target = _short_name(node)
    else:
        target = node.type_name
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
    source_type = node.children[0].type_name if node.children else None
    return {
        'kind': node.kind,
        'cast_kind': node.cast_kind,
        'explicit': node.kind != 'ImplicitCastExpr',
        'source_type': source_type,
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
    """Extract stable semantic facts without changing classification."""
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
    diagnostics: list[dict[str, object]] = []
    if unit.diagnostics.strip():
        diagnostics.append(
            {
                'code': 'clang-diagnostics',
                'message': unit.diagnostics.strip(),
            }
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
