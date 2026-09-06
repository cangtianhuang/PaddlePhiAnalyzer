# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from paddle_phi_analyzer.analysis.boundary_contracts import extract_contracts
from paddle_phi_analyzer.analysis.symbolic_paths import (
    build_symbolic_path_records,
)
from paddle_phi_analyzer.reporting.analysis_report import (
    build_report_record,
    render_markdown,
)
from paddle_phi_analyzer.runtime.objective_evaluator import (
    ObjectiveEvaluationContext,
    evaluate_objectives,
)
from paddle_phi_analyzer.runtime.objectives import (
    ObjectiveBinding,
    ObjectiveContract,
    ObjectiveObligation,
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
    proof = evaluate_objectives(
        (
            (
                ObjectiveContract(
                    objective_id='boundary-safety-v1',
                    version='1',
                    description='fixture',
                    applicability={},
                    obligations=(
                        ObjectiveObligation(
                            'semantic-complete',
                            'semantic complete',
                            'semantic-complete',
                            (
                                (
                                    'semantic-model',
                                    'generic-kernel-semantic-model-v1',
                                ),
                            ),
                        ),
                        ObjectiveObligation(
                            'boundary-contracts-observed',
                            'contracts observed',
                            'boundary-contracts-observed',
                            (
                                (
                                    'boundary-contracts',
                                    'boundary-contracts-v1',
                                ),
                            ),
                        ),
                        ObjectiveObligation(
                            'symbolic-paths-covered',
                            'paths covered',
                            'symbolic-paths-covered',
                            (('symbolic-paths', 'symbolic-paths-v1'),),
                        ),
                    ),
                    allowed_results=('SUPPORTED_STATIC', 'UNKNOWN'),
                ),
                ObjectiveBinding(
                    objective_id='boundary-safety-v1',
                    version='1',
                    path='examples/objectives/boundary-safety-v1.json',
                    sha256='a' * 64,
                    artifact_id='artifact-objective',
                    artifact_sha256='b' * 64,
                ),
            ),
        ),
        ObjectiveEvaluationContext(
            semantic=semantic,
            contracts=contract_record,
            paths=path_record,
            semantic_ref=semantic_ref,
            contracts_ref=contract_reference,
            paths_ref=path_reference,
        ),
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
    }
    function_model = {
        'target': {'qualified_name': 'fixture::entry'},
        'status': 'observed',
        'gaps': [],
    }
    dependency_closure = {
        'root_target': 'fixture::entry',
        'status': 'observed',
        'completeness': {'node_count': 1, 'edge_count': 0},
        'gaps': [],
    }
    contract_evidence = {
        'kind': 'external-contract-review',
        'subject': 'fixture::dependency',
        'status': 'derived',
        'source': {'type': 'review'},
        'missing_effects': [],
    }
    function_model_ref = {
        'artifact_id': 'artifact-function-model',
        'sha256': 'e' * 64,
    }
    dependency_closure_ref = {
        'artifact_id': 'artifact-dependency-closure',
        'sha256': 'f' * 64,
    }
    contract_evidence_ref = {
        'artifact_id': 'artifact-contract-evidence',
        'sha256': '1' * 64,
    }

    first = build_report_record(
        contract_record=contracts,
        path_record=paths,
        proof_record=proof,
        contract_reference=contract_ref,
        path_reference=path_ref,
        proof_reference=proof_ref,
        function_models=(function_model,),
        dependency_closures=(dependency_closure,),
        contract_evidence=(contract_evidence,),
        function_model_references=(function_model_ref,),
        dependency_closure_references=(dependency_closure_ref,),
        contract_evidence_references=(contract_evidence_ref,),
    )
    second = build_report_record(
        contract_record=contracts,
        path_record=paths,
        proof_record=proof,
        contract_reference=contract_ref,
        path_reference=path_ref,
        proof_reference=proof_ref,
        function_models=(function_model,),
        dependency_closures=(dependency_closure,),
        contract_evidence=(contract_evidence,),
        function_model_references=(function_model_ref,),
        dependency_closure_references=(dependency_closure_ref,),
        contract_evidence_references=(contract_evidence_ref,),
    )

    assert first == second
    assert first['result'] == 'supported_static'
    assert first['paths'][0]['safety'] == 'unknown'
    assert first['summary']['function_model_count'] == 1
    assert first['summary']['dependency_closure_count'] == 1
    assert first['summary']['contract_evidence_count'] == 1
    assert {item['role'] for item in first['evidence_provenance']} >= {
        'function-model',
        'dependency-closure',
        'contract-evidence',
    }
    markdown = render_markdown(first)
    assert 'supported_static' in markdown
    assert 'fixture::dependency' in markdown
    assert 'Function model `fixture::entry`' in markdown
    assert 'Contract evidence: 1' in markdown
    schema = json.loads(
        (
            Path(__file__).parents[3]
            / 'schemas/phi-boundary/reporting/analysis-report-v1.schema.json'
        ).read_text(encoding='utf-8')
    )
    Draft202012Validator(schema).validate(first)
