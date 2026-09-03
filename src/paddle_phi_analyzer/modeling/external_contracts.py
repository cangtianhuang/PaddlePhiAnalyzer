"""Deterministic facts extracted from a source AST for external contracts."""

from __future__ import annotations

from pathlib import Path

from ..frontend.clang_ast import AstUnit, FunctionResolutionError

_CALL_KINDS = {
    'CallExpr',
    'CXXMemberCallExpr',
    'CXXOperatorCallExpr',
    'CXXConstructExpr',
    'CXXTemporaryObjectExpr',
    'CXXUnresolvedConstructExpr',
}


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
            'location': unit.source_location(node, project_root=project_root),
        }
        for node in function.children
        if node.kind == 'ParmVarDecl'
    ]
    direct_calls = []
    for node in function.walk():
        if node.kind not in _CALL_KINDS:
            continue
        target, resolved, _signature = unit.call_target(node)
        if target in {None, '<unknown>', '<unknown-constructor>'}:
            continue
        direct_calls.append(
            {
                'target': target,
                'resolved': resolved
                and node.kind != 'CXXUnresolvedConstructExpr',
                'kind': node.kind,
                'location': unit.source_location(
                    node, project_root=project_root
                ),
            }
        )
    has_body = any(child.kind == 'CompoundStmt' for child in function.children)
    facts = {
        'signature': signature,
        'return_type': signature.partition(' (')[0].strip() or '<unknown>',
        'parameters': parameters,
        'source_location': unit.source_location(
            function, project_root=project_root
        ),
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
