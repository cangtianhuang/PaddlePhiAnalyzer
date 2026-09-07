from pathlib import Path

from paddle_phi_analyzer.frontend.clang_ast import AstUnit
from paddle_phi_analyzer.modeling.external_contracts import (
    extract_source_contract,
)


def _unit(tmp_path: Path, *, with_body: bool) -> AstUnit:
    children: list[dict[str, object]] = [
        {'kind': 'ParmVarDecl', 'name': 'value', 'type_name': 'int'},
    ]
    if with_body:
        children.append({'kind': 'CompoundStmt', 'children': []})
    return AstUnit.from_dict(
        {
            'source': str(tmp_path / 'api.h'),
            'command': ['clang++'],
            'root': {
                'kind': 'TranslationUnitDecl',
                'children': [
                    {
                        'kind': 'FunctionDecl',
                        'name': 'lookup',
                        'type_name': 'void (int)',
                        'children': children,
                    }
                ],
            },
        },
        project_root=tmp_path,
    )


def test_extract_source_contract_keeps_memory_sync_exception_effects_missing(
    tmp_path,
):
    facts, effects, missing_effects, gaps = extract_source_contract(
        _unit(tmp_path, with_body=True),
        subject='lookup',
        project_root=tmp_path,
    )

    assert facts['signature'] == 'void (int)'
    assert effects['body_present'] is True
    assert missing_effects == [
        'memory-effects',
        'synchronization-effects',
        'exception-effects',
    ]
    assert gaps == []
