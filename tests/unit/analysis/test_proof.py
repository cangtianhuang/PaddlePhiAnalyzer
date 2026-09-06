# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from paddle_phi_analyzer.analysis.boundary_contracts import extract_contracts
from paddle_phi_analyzer.analysis.symbolic_paths import (
    build_symbolic_path_records,
)
from paddle_phi_analyzer.reporting.analysis_report import build_report_record
from paddle_phi_analyzer.runtime.objective_evaluator import (
    ObjectiveEvaluationContext,
    evaluate_objectives,
)
from paddle_phi_analyzer.runtime.objectives import (
    ObjectiveBinding,
    ObjectiveContract,
    ObjectiveObligation,
)

SEMANTIC_REF = {
    'kind': 'artifact',
    'artifact_id': 'artifact-semantic',
    'sha256': 'a' * 64,
}
CONTRACT_REF = {
    'kind': 'artifact',
    'artifact_id': 'artifact-contracts',
    'sha256': 'b' * 64,
}
PATH_REF = {
    'kind': 'artifact',
    'artifact_id': 'artifact-paths',
    'sha256': 'c' * 64,
}


def _semantic(*, complete=True):
    model = {
        'coverage': {'complete': complete},
        'gaps': [] if complete else [{'code': 'missing'}],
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
    }
    return {
        'schema_version': 1,
        'analysis_format': 'clang-semantic-facts-v1',
        'coverage': {'complete': complete},
        'gaps': [] if complete else [{'code': 'missing'}],
        'kernel_model': model,
    }


def _records(semantic):
    contracts, contract_gaps = extract_contracts(semantic)
    model = semantic['kernel_model']
    paths, path_gaps, branch_count, explored_branch_count = (
        build_symbolic_path_records(
            model=model,
            contracts=contracts,
            upstream_gaps=contract_gaps,
        )
    )
    contract_record = {
        'schema_version': 1,
        'semantic': SEMANTIC_REF,
        'contracts': contracts,
        'gaps': contract_gaps,
        'readiness': 'complete' if not contract_gaps else 'with_gaps',
    }
    path_record = {
        'schema_version': 1,
        'semantic': SEMANTIC_REF,
        'contracts': CONTRACT_REF,
        'solver': {'engine': 'z3', 'sat_means': 'path constraints only'},
        'paths': paths,
        'gaps': path_gaps,
        'coverage': {
            'branch_count': branch_count,
            'explored_branch_count': explored_branch_count,
            'path_count': len(paths),
            'complete': explored_branch_count == branch_count and not path_gaps,
        },
        'readiness': 'complete' if not path_gaps else 'with_gaps',
    }
    return contract_record, path_record


def _binding() -> ObjectiveBinding:
    return ObjectiveBinding(
        objective_id='boundary-safety-v1',
        version='1',
        path='examples/objectives/boundary-safety-v1.json',
        sha256='a' * 64,
        artifact_id='artifact-objective',
        artifact_sha256='b' * 64,
    )


def _objective() -> ObjectiveContract:
    return ObjectiveContract(
        objective_id='boundary-safety-v1',
        version='1',
        description='fixture',
        applicability={},
        obligations=(
            ObjectiveObligation(
                'semantic-complete',
                'semantic complete',
                'semantic-complete',
                (('semantic-model', 'generic-kernel-semantic-model-v1'),),
            ),
            ObjectiveObligation(
                'boundary-contracts-observed',
                'contracts observed',
                'boundary-contracts-observed',
                (('boundary-contracts', 'boundary-contracts-v1'),),
            ),
            ObjectiveObligation(
                'symbolic-paths-covered',
                'paths covered',
                'symbolic-paths-covered',
                (('symbolic-paths', 'symbolic-paths-v1'),),
            ),
        ),
        allowed_results=('SUPPORTED_STATIC', 'UNKNOWN'),
    )


def _proof(semantic):
    contract_record, path_record = _records(semantic)
    proof = evaluate_objectives(
        ((_objective(), _binding()),),
        ObjectiveEvaluationContext(
            semantic=semantic,
            contracts=contract_record,
            paths=path_record,
            semantic_ref=SEMANTIC_REF,
            contracts_ref=CONTRACT_REF,
            paths_ref=PATH_REF,
        ),
    )
    return contract_record, path_record, proof


def test_proof_allows_only_complete_artifact_chain():
    _, _, proof = _proof(_semantic())

    assert proof['eligible'] is True
    assert proof['result'] == 'supported_static'
    assert all(
        obligation['status'] == 'satisfied'
        for obligation in proof['obligations']
    )
    assert proof['blockers'] == []


def test_proof_keeps_unknown_when_semantic_is_incomplete():
    _, _, proof = _proof(_semantic(complete=False))

    assert proof['eligible'] is False
    assert proof['result'] == 'unknown'
    assert any(
        blocker['code'] == 'objective-obligation-blocked'
        for blocker in proof['blockers']
    )


def test_gap_identity_is_preserved_through_proof_and_report():
    semantic = _semantic()
    root_gap = {
        'gap_id': 'gap-semantic-root',
        'code': 'missing-fact',
        'message': 'source fact is missing',
    }
    semantic['gaps'] = [root_gap]
    semantic['kernel_model']['gaps'] = [root_gap]
    contracts, paths, proof = _proof(semantic)
    report = build_report_record(
        contract_record=contracts,
        path_record=paths,
        proof_record=proof,
        contract_reference=CONTRACT_REF,
        path_reference=PATH_REF,
        proof_reference={
            'kind': 'artifact',
            'artifact_id': 'artifact-proof',
            'sha256': 'd' * 64,
        },
    )

    assert 'gap-semantic-root' in {item['gap_id'] for item in contracts['gaps']}
    assert 'gap-semantic-root' in {item['gap_id'] for item in paths['gaps']}
    assert 'gap-semantic-root' in proof['gap_ids']
    assert 'gap-semantic-root' in report['gap_ids']
