# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json

from paddle_phi_analyzer.analysis.boundary_contracts import (
    prepare_boundary_contracts,
)
from paddle_phi_analyzer.analysis.proof_bundle import prepare_generic_proof
from paddle_phi_analyzer.analysis.symbolic_paths import prepare_symbolic_paths
from paddle_phi_analyzer.reporting.generic_artifact_report import (
    prepare_generic_artifact_report,
)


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


def _prepare(tmp_path, *, complete=True):
    semantic = tmp_path / 'semantic.json'
    semantic.write_text(
        json.dumps(_semantic(complete=complete)), encoding='utf-8'
    )
    contracts = prepare_boundary_contracts(
        project_root=tmp_path, semantic=semantic
    )
    paths = prepare_symbolic_paths(
        project_root=tmp_path,
        semantic=semantic,
        contracts=contracts.directory,
    )
    proof = prepare_generic_proof(
        project_root=tmp_path,
        semantic=semantic,
        contracts=contracts.directory,
        paths=paths.directory,
    )
    record = json.loads((proof.directory / 'generic-proof.json').read_text())
    return proof, record


def test_generic_proof_allows_only_complete_artifact_chain(tmp_path):
    bundle, record = _prepare(tmp_path)

    assert bundle.eligible is True
    assert bundle.result == 'supported_static'
    assert record['format'] == 'generic-static-proof-v1'
    assert all(
        obligation['status'] == 'satisfied'
        for obligation in record['obligations']
    )
    assert record['blockers'] == []


def test_generic_proof_keeps_unknown_when_semantic_is_incomplete(tmp_path):
    bundle, record = _prepare(tmp_path, complete=False)

    assert bundle.eligible is False
    assert bundle.result == 'unknown'
    assert any(
        blocker['code'] == 'proof-semantic-incomplete'
        for blocker in record['blockers']
    )


def test_gap_identity_is_preserved_through_proof_and_report(tmp_path):
    semantic_value = _semantic()
    root_gap = {
        'gap_id': 'gap-semantic-root',
        'code': 'missing-fact',
        'message': 'source fact is missing',
    }
    semantic_value['gaps'] = [root_gap]
    semantic_value['kernel_model']['gaps'] = [root_gap]
    semantic = tmp_path / 'semantic.json'
    semantic.write_text(json.dumps(semantic_value), encoding='utf-8')
    contracts = prepare_boundary_contracts(
        project_root=tmp_path, semantic=semantic
    )
    paths = prepare_symbolic_paths(
        project_root=tmp_path,
        semantic=semantic,
        contracts=contracts.directory,
    )
    proof = prepare_generic_proof(
        project_root=tmp_path,
        semantic=semantic,
        contracts=contracts.directory,
        paths=paths.directory,
    )
    report = prepare_generic_artifact_report(
        project_root=tmp_path,
        contracts=contracts.directory,
        paths=paths.directory,
        proof=proof.directory,
    )
    contract_record = json.loads(
        (contracts.directory / 'boundary-contracts.json').read_text()
    )
    path_record = json.loads(
        (paths.directory / 'symbolic-paths.json').read_text()
    )
    proof_record = json.loads(
        (proof.directory / 'generic-proof.json').read_text()
    )
    report_record = json.loads(report.report_json.read_text())
    assert 'gap-semantic-root' in {
        item['gap_id'] for item in contract_record['gaps']
    }
    assert 'gap-semantic-root' in {
        item['gap_id'] for item in path_record['gaps']
    }
    assert 'gap-semantic-root' in proof_record['gap_ids']
    assert 'gap-semantic-root' in report_record['gap_ids']
