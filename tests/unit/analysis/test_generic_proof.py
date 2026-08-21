import json
from pathlib import Path

from jsonschema import Draft202012Validator

from paddle_phi_analyzer.analysis.generic_proof import (
    assess_generic_static_proof,
)

PROJECT_ROOT = Path(__file__).parents[3]


def _semantic(*, complete=True):
    return {
        'source_sha256': 'a' * 64,
        'ast_sha256': 'b' * 64,
        'command_sha256': 'c' * 64,
        'coverage': {'complete': complete},
        'facts': {'cast_count': 0},
        'kernel_model': {
            'coverage': {'complete': complete},
            'dependencies': [],
            'conditions': [],
            'memory_operations': [],
            'launches': [],
        },
    }


def test_generic_proof_supports_complete_boundary_free_entry():
    result = assess_generic_static_proof(
        target={'kind': 'kernel'},
        files=[{'parse_status': 'parsed'}],
        semantic=_semantic(),
        inventory_truncated=False,
        existing_gaps=[],
    )

    assert result['eligible'] is True
    assert result['blockers'] == []
    schema = json.loads(
        (
            PROJECT_ROOT
            / 'schemas/phi-boundary/analysis/generic-static-proof-v1.schema.json'
        ).read_text(encoding='utf-8')
    )
    Draft202012Validator(schema).validate(result)


def test_generic_proof_keeps_unmodeled_operations_unknown():
    semantic = _semantic()
    semantic['kernel_model']['memory_operations'] = [{'target': 'memcpy'}]
    result = assess_generic_static_proof(
        target={'kind': 'kernel'},
        files=[{'parse_status': 'parsed'}],
        semantic=semantic,
        inventory_truncated=False,
        existing_gaps=[],
    )

    assert result['eligible'] is False
    assert result['blockers'][0]['code'] == 'proof-memory-boundary-unproven'
