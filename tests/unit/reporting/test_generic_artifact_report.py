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
from pathlib import Path

from jsonschema import Draft202012Validator

from paddle_phi_analyzer.analysis.boundary_contracts import (
    prepare_boundary_contracts,
)
from paddle_phi_analyzer.analysis.proof_bundle import prepare_generic_proof
from paddle_phi_analyzer.analysis.symbolic_paths import prepare_symbolic_paths
from paddle_phi_analyzer.reporting.generic_artifact_report import (
    prepare_generic_artifact_report,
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


def _prepare(tmp_path):
    semantic = tmp_path / 'semantic.json'
    semantic.write_text(json.dumps(_semantic()), encoding='utf-8')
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
    return contracts, paths, proof


def test_generic_report_is_deterministic_and_cached(tmp_path):
    contracts, paths, proof = _prepare(tmp_path)
    first = prepare_generic_artifact_report(
        project_root=tmp_path,
        contracts=contracts.directory,
        paths=paths.directory,
        proof=proof.directory,
    )
    second = prepare_generic_artifact_report(
        project_root=tmp_path,
        contracts=contracts.directory,
        paths=paths.directory,
        proof=proof.directory,
    )

    assert first.report_id == second.report_id
    assert first.result == 'supported_static'
    assert first.cached is False
    assert second.cached is True
    assert first.to_dict(tmp_path) == second.to_dict(tmp_path)
    assert 'supported_static' in first.report_markdown.read_text()
    report = json.loads(first.report_json.read_text())
    assert report['format'] == 'generic-kernel-analysis-report-v1'
    assert report['paths'][0]['safety'] == 'unknown'
    schema = json.loads(
        (
            Path(__file__).parents[3] / 'schemas/phi-boundary/reporting/'
            'generic-kernel-analysis-report-v1.schema.json'
        ).read_text(encoding='utf-8')
    )
    Draft202012Validator(schema).validate(report)
    manifest_schema = json.loads(
        (
            Path(__file__).parents[3] / 'schemas/phi-boundary/reporting/'
            'generic-report-manifest-v1.schema.json'
        ).read_text(encoding='utf-8')
    )
    manifest = json.loads(first.manifest.read_text(encoding='utf-8'))
    Draft202012Validator(manifest_schema).validate(manifest)
