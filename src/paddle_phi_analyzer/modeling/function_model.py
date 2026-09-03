"""Generic, conservative facts for one precise function instance."""

from __future__ import annotations

from pathlib import Path

from ..canonical_io import canonical_json, sha256_bytes
from ..frontend.clang_ast import AstNode, AstUnit, FunctionResolutionError

_CALL_KINDS = frozenset(
    {
        'CallExpr',
        'CXXMemberCallExpr',
        'CXXOperatorCallExpr',
        'CXXConstructExpr',
        'CXXTemporaryObjectExpr',
        'CXXUnresolvedConstructExpr',
        'CXXNewExpr',
    }
)


def _return_type(type_name: str | None) -> str:
    if not type_name:
        return '<unknown>'
    return type_name.partition(' (')[0].strip() or '<unknown>'


def _parameters(
    unit: AstUnit, function: AstNode, *, project_root: Path
) -> list[dict[str, object]]:
    return [
        {
            'name': node.name or '<unnamed>',
            'type': node.type_name,
            'location': unit.source_location(node, project_root=project_root),
        }
        for node in function.children
        if node.kind == 'ParmVarDecl'
    ]


def _template_args(
    unit: AstUnit, function: AstNode, *, project_root: Path
) -> list[dict[str, object]]:
    return [
        {
            'type': node.type_name,
            'value': node.value,
            'location': unit.source_location(node, project_root=project_root),
        }
        for node in function.children
        if node.kind == 'TemplateArgument'
    ]


def _call_records(
    unit: AstUnit, function: AstNode, *, project_root: Path
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for node in function.walk():
        if node.kind not in _CALL_KINDS:
            continue
        target, resolved, signature = unit.call_target(node)
        records.append(
            {
                'target': target,
                'resolved': resolved and target != '<unknown>',
                'signature': signature,
                'kind': node.kind,
                'location': unit.source_location(
                    node, project_root=project_root
                ),
            }
        )
    return records


def _source_refs(
    unit: AstUnit, function: AstNode, *, project_root: Path
) -> list[dict[str, object]]:
    refs: dict[tuple[object, ...], dict[str, object]] = {}
    for node in function.walk():
        location = unit.source_location(node, project_root=project_root)
        if location is None:
            continue
        key = (location['path'], location['line'], location['column'])
        refs[key] = location
    return [refs[key] for key in sorted(refs, key=str)]


def _gap(
    code: str,
    message: str,
    *,
    target: str,
    location: object = None,
) -> dict[str, object]:
    result: dict[str, object] = {
        'code': code,
        'message': message,
        'target': target,
    }
    if location is not None:
        result['location'] = location
    return result


def _function_identity(function: AstNode, target: str) -> str:
    """Keep an explicitly qualified target when filtered AST loses its owner."""
    if '::' in target:
        return target
    if function.owner_name and function.name:
        return f'{function.owner_name}::{function.name}'
    return function.name or target


def build_function_model(
    unit: AstUnit,
    *,
    target: str,
    project_root: Path,
    expected_type: str | None = None,
    target_dtype: str | None = None,
    backend: str | None = None,
    ast_artifact_id: str | None = None,
    ast_artifact_sha256: str | None = None,
) -> dict[str, object]:
    """Build generic function facts without invoking Clang or kernel rules."""
    try:
        function = unit.resolve_function(
            target,
            expected_type=expected_type,
            expected_template_type=target_dtype,
        )
    except FunctionResolutionError as error:
        candidates = [
            {
                'signature': (
                    f'{item.owner_name}::{item.name}: '
                    f'{item.type_name or "<unknown>"}'
                    if item.owner_name and item.name
                    else item.type_name or '<unknown>'
                ),
                'location': unit.source_location(
                    item, project_root=project_root
                ),
            }
            for item in error.candidates
        ]
        gap_code = (
            'function-target-ambiguous'
            if error.candidates
            else 'function-target-missing'
        )
        return _error_model(
            unit,
            target=target,
            project_root=project_root,
            expected_type=expected_type,
            target_dtype=target_dtype,
            backend=backend,
            ast_artifact_id=ast_artifact_id,
            ast_artifact_sha256=ast_artifact_sha256,
            gaps=[_gap(gap_code, str(error), target=target)],
            candidates=candidates,
        )

    calls = _call_records(unit, function, project_root=project_root)
    body = any(child.kind == 'CompoundStmt' for child in function.children)
    trivial_defaulted_constructor = unit.is_trivial_defaulted_constructor(
        function
    )
    gaps: list[dict[str, object]] = []
    if not body and not trivial_defaulted_constructor:
        gaps.append(
            _gap(
                'function-body-missing',
                '函数定义没有可分析的函数体。',
                target=target,
                location=unit.source_location(
                    function, project_root=project_root
                ),
            )
        )
    gaps.extend(
        _gap(
            'function-call-unresolved',
            '直接调用目标无法由 AST 唯一确定。',
            target=str(call['target']),
            location=call['location'],
        )
        for call in calls
        if call['resolved'] is not True
    )
    status = 'observed' if not gaps else 'incomplete'
    parameters = _parameters(unit, function, project_root=project_root)
    signature_type = function.type_name or '<unknown>'
    source = unit.source.resolve()
    try:
        source_value = source.relative_to(project_root.resolve()).as_posix()
    except ValueError:
        source_value = source.as_posix()
    command = list(unit.command)
    function_identity = _function_identity(function, target)
    target_record = {
        'qualified_name': function_identity,
        'signature': signature_type,
        'dtype': target_dtype,
        'backend': backend,
        'source_location': unit.source_location(
            function, project_root=project_root
        ),
    }
    return {
        'schema_version': 1,
        'kind': 'function-model',
        'target': target_record,
        'signature': {
            'name': function_identity,
            'type': signature_type,
            'return_type': _return_type(signature_type),
            'parameters': parameters,
        },
        'template_args': _template_args(
            unit, function, project_root=project_root
        ),
        'source_refs': _source_refs(unit, function, project_root=project_root),
        'ast_refs': {
            'artifact_id': ast_artifact_id,
            'sha256': ast_artifact_sha256,
        },
        'parameters': parameters,
        'direct_calls': calls,
        'effects': {
            'direct_call_count': len(calls),
            'resolved_call_count': sum(1 for item in calls if item['resolved']),
            'unresolved_call_count': sum(
                1 for item in calls if not item['resolved']
            ),
            'call_targets': sorted({str(item['target']) for item in calls}),
            'has_body': body or trivial_defaulted_constructor,
        },
        'gaps': gaps,
        'status': status,
        'completeness': {
            'complete': not gaps,
            'status': 'complete' if not gaps else 'incomplete',
            'node_count': len(function.walk()),
            'source_refs_complete': bool(
                unit.source_location(function, project_root=project_root)
            ),
        },
        'provenance': {
            'source': source_value,
            'source_sha256': unit.source_sha256,
            'command': command,
            'command_sha256': sha256_bytes(canonical_json(command)),
        },
    }


def _error_model(
    unit: AstUnit,
    *,
    target: str,
    project_root: Path,
    expected_type: str | None,
    target_dtype: str | None,
    backend: str | None,
    ast_artifact_id: str | None,
    ast_artifact_sha256: str | None,
    gaps: list[dict[str, object]],
    candidates: list[dict[str, object]],
) -> dict[str, object]:
    signature = expected_type or '<unresolved>'
    source = unit.source.resolve()
    try:
        source_value = source.relative_to(project_root.resolve()).as_posix()
    except ValueError:
        source_value = source.as_posix()
    command = list(unit.command)
    gaps = [*gaps, {'code': 'function-candidates', 'candidates': candidates}]
    return {
        'schema_version': 1,
        'kind': 'function-model',
        'target': {
            'qualified_name': target,
            'signature': signature,
            'dtype': target_dtype,
            'backend': backend,
            'source_location': None,
        },
        'signature': {
            'name': target,
            'type': signature,
            'return_type': _return_type(signature),
            'parameters': [],
        },
        'template_args': [],
        'source_refs': [],
        'ast_refs': {
            'artifact_id': ast_artifact_id,
            'sha256': ast_artifact_sha256,
        },
        'parameters': [],
        'direct_calls': [],
        'effects': {
            'direct_call_count': 0,
            'resolved_call_count': 0,
            'unresolved_call_count': 0,
            'call_targets': [],
            'has_body': False,
        },
        'gaps': gaps,
        'status': 'incomplete',
        'completeness': {
            'complete': False,
            'status': 'incomplete',
            'node_count': 0,
            'source_refs_complete': False,
        },
        'provenance': {
            'source': source_value,
            'source_sha256': unit.source_sha256,
            'command': command,
            'command_sha256': sha256_bytes(canonical_json(command)),
        },
    }
