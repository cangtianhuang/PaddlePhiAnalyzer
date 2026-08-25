"""Deterministic facts extracted from a source AST for external contracts."""

from __future__ import annotations

from pathlib import Path

from ..frontend.clang_ast import AstNode, AstUnit, FunctionResolutionError


def _location(node: AstNode, *, project_root: Path) -> dict[str, object] | None:
    value = node.location
    if value is None or not isinstance(value.file, str):
        return None
    path = Path(value.file)
    try:
        path_value = (
            path.resolve().relative_to(project_root.resolve()).as_posix()
        )
    except ValueError:
        path_value = path.as_posix()
    return {'path': path_value, 'line': value.line, 'column': value.column}


def _call_target(node: AstNode) -> str | None:
    for child in node.walk():
        if child.kind in {
            'DeclRefExpr',
            'UnresolvedLookupExpr',
            'MemberExpr',
            'CXXDependentScopeMemberExpr',
        }:
            value = child.referenced_name or child.name
            if isinstance(value, str) and value:
                return value
    if node.kind in {
        'CXXConstructExpr',
        'CXXTemporaryObjectExpr',
        'CXXUnresolvedConstructExpr',
    }:
        return f'construct:{node.canonical_type_name or node.type_name or "<unknown>"}'
    return node.name if isinstance(node.name, str) and node.name else None


def extract_source_contract(
    unit: AstUnit,
    *,
    subject: str,
    project_root: Path,
) -> tuple[
    dict[str, object], dict[str, object], list[str], list[dict[str, object]]
]:
    """Extract only facts structurally present in a normalized AST."""
    try:
        function = unit.resolve_function(subject)
    except FunctionResolutionError as error:
        return (
            {},
            {},
            ['source-function-resolution'],
            [
                {
                    'code': 'external-contract-source-unresolved',
                    'message': str(error),
                    'subject': subject,
                }
            ],
        )
    signature = function.type_name or '<unknown>'
    parameters = [
        {
            'name': node.name or '<unnamed>',
            'type': node.type_name,
            'location': _location(node, project_root=project_root),
        }
        for node in function.children
        if node.kind == 'ParmVarDecl'
    ]
    call_kinds = {
        'CallExpr',
        'CXXMemberCallExpr',
        'CXXOperatorCallExpr',
        'CXXConstructExpr',
        'CXXTemporaryObjectExpr',
        'CXXUnresolvedConstructExpr',
    }
    direct_calls = [
        {
            'target': target,
            'resolved': node.kind != 'CXXUnresolvedConstructExpr',
            'kind': node.kind,
            'location': _location(node, project_root=project_root),
        }
        for node in function.walk()
        if node.kind in call_kinds
        for target in (_call_target(node),)
        if target is not None
    ]
    has_body = any(child.kind == 'CompoundStmt' for child in function.children)
    facts = {
        'signature': signature,
        'return_type': signature.partition(' (')[0].strip() or '<unknown>',
        'parameters': parameters,
        'source_location': _location(function, project_root=project_root),
    }
    effects = {
        'body_present': has_body,
        'direct_calls': direct_calls,
    }
    missing_effects = [
        'memory-effects',
        'synchronization-effects',
        'exception-effects',
    ]
    return facts, effects, missing_effects, []
