# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from paddle_phi_analyzer.analysis.boundary_contracts import extract_contracts
from paddle_phi_analyzer.analysis.proof import build_proof_record
from paddle_phi_analyzer.analysis.symbolic_paths import (
    build_symbolic_path_records,
)
from paddle_phi_analyzer.reporting.analysis_report import (
    build_report_record,
    render_markdown,
)


def _semantic():
    return {
        'schema_version': 1,
        'analysis_format': 'clang-semantic-facts-v1',
        'coverage': {'complete': True},
        'gaps': [],
        'kernel_model': {
            'coverage': {'complete': True},
            'gaps': [],
            'inputs': [],
            'observations': {
                'shape_queries': [],
                'byte_offset_calls': [],
                'dtype': {'status': 'observed', 'value': 'float'},
            },
            'dependencies': [],
            'conditions': [],
            'memory_operations': [],
            'launches': [],
        },
    }


def _prepare():
    semantic = _semantic()
    semantic_ref = {
        'kind': 'artifact',
        'artifact_id': 'artifact-semantic',
        'sha256': 'a' * 64,
    }
    contracts, contract_gaps = extract_contracts(semantic)
    paths, path_gaps, branches, explored = build_symbolic_path_records(
        model=semantic['kernel_model'],
        contracts=contracts,
        upstream_gaps=contract_gaps,
    )
    contract_reference = {
        'kind': 'artifact',
        'artifact_id': 'artifact-contracts',
        'sha256': 'b' * 64,
    }
    path_reference = {
        'kind': 'artifact',
        'artifact_id': 'artifact-paths',
        'sha256': 'c' * 64,
    }
    contract_record = {
        'contracts': contracts,
        'gaps': contract_gaps,
        'readiness': 'complete' if not contract_gaps else 'with_gaps',
    }
    path_record = {
        'paths': paths,
        'gaps': path_gaps,
        'coverage': {
            'branch_count': branches,
            'explored_branch_count': explored,
            'path_count': len(paths),
            'complete': explored == branches and not path_gaps,
        },
        'readiness': 'complete' if not path_gaps else 'with_gaps',
    }
    proof = build_proof_record(
        semantic=semantic,
        semantic_ref=semantic_ref,
        contract_record=contract_record,
        contract_reference={'contract_id': contract_reference['artifact_id']},
        path_record=path_record,
        path_reference={'path_id': path_reference['artifact_id']},
    )
    return (
        contract_record,
        path_record,
        proof,
        contract_reference,
        path_reference,
    )


def test_analysis_report_is_deterministic_and_schema_valid():
    contracts, paths, proof, contract_ref, path_ref = _prepare()
    proof_ref = {
        'kind': 'artifact',
        'artifact_id': 'artifact-proof',
        'sha256': 'd' * 64,
        'proof_id': 'artifact-proof',
    }

    first = build_report_record(
        contract_record=contracts,
        path_record=paths,
        proof_record=proof,
        contract_reference=contract_ref,
        path_reference=path_ref,
        proof_reference=proof_ref,
    )
    second = build_report_record(
        contract_record=contracts,
        path_record=paths,
        proof_record=proof,
        contract_reference=contract_ref,
        path_reference=path_ref,
        proof_reference=proof_ref,
    )

    assert first == second
    assert first['result'] == 'supported_static'
    assert first['paths'][0]['safety'] == 'unknown'
    assert 'supported_static' in render_markdown(first)
    schema = json.loads(
        (
            Path(__file__).parents[3]
            / 'schemas/phi-boundary/reporting/analysis-report-v1.schema.json'
        ).read_text(encoding='utf-8')
    )
    Draft202012Validator(schema).validate(first)
