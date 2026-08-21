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

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from paddle_phi_analyzer.analysis.boundary_bundle import BoundaryModelInput
from paddle_phi_analyzer.analysis.boundary_condition_bundle import (
    _MANIFEST_FIELDS,
    BoundaryConditionBundleError,
    load_boundary_condition_bundle,
    prepare_boundary_condition_bundle,
)
from paddle_phi_analyzer.frontend.workspace import AnalysisTarget

COMMIT = '1' * 40
EVIDENCE = '2' * 64


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _node(
    kind,
    *,
    children=(),
    name=None,
    referenced_name=None,
    type_name=None,
    location=None,
):
    return {
        'kind': kind,
        'name': name,
        'referenced_name': referenced_name,
        'type_name': type_name,
        'location': location,
        'children': list(children),
    }


def _context(tmp_path: Path):
    run = tmp_path / '.workspace/runs/test-run'
    paddle = tmp_path / '.workspace/paddle'
    location = {
        'file': str(paddle / 'paddle/entry.cc'),
        'line': 10,
        'column': 3,
    }
    call = _node(
        'CallExpr',
        children=(
            _node('DeclRefExpr', referenced_name='Read'),
            _node('DeclRefExpr', referenced_name='value', type_name='int'),
        ),
        type_name='void',
        location=location,
    )
    source_directory = run / 'source'
    _write_json(
        source_directory / 'ast.json',
        {
            'source': str(paddle / 'paddle/entry.cc'),
            'command': [],
            'root': _node('FunctionDecl', children=(call,)),
        },
    )
    _write_json(source_directory / 'source-manifest.json', {'version': 1})
    source = SimpleNamespace(
        directory=source_directory,
        manifest_sha256=_sha256(source_directory / 'source-manifest.json'),
        ast_sha256=_sha256(source_directory / 'ast.json'),
    )

    model_directory = run / 'dependency-models/dep-1111111111111111'
    _write_json(
        model_directory / 'dependency-model.json',
        {
            'functions': [
                {
                    'model_id': 'model-1111111111111111',
                    'signature': 'void (int)',
                    'parameters': [{'name': 'input', 'type': 'int'}],
                }
            ]
        },
    )
    _write_json(
        model_directory / 'dependency-model-manifest.json', {'version': 1}
    )
    model = BoundaryModelInput(
        candidate_id='dep-1111111111111111',
        evidence_id='3' * 64,
        directory=model_directory,
        manifest_sha256=_sha256(
            model_directory / 'dependency-model-manifest.json'
        ),
        record_sha256=_sha256(model_directory / 'dependency-model.json'),
    )

    boundary_directory = run / 'boundary-model'
    gap = {
        'gap_id': 'gap-1111111111111111',
        'scope_id': 'dep-1111111111111111',
        'code': 'call-argument-binding-incomplete',
        'message': '参数未对应。',
        'evidence_id': '3' * 64,
    }
    _write_json(
        boundary_directory / 'boundary-model.json',
        {
            'edges': [
                {
                    'edge_id': 'edge-1111111111111111',
                    'caller_scope_id': 'entry',
                    'callee_scope_id': 'dep-1111111111111111',
                    'function': 'Read',
                    'locations': [
                        {'path': 'paddle/entry.cc', 'line': 10, 'column': 3}
                    ],
                }
            ],
            'gaps': [gap],
        },
    )
    _write_json(boundary_directory / 'boundary-manifest.json', {'version': 1})
    boundary = SimpleNamespace(
        directory=boundary_directory,
        manifest_sha256=_sha256(boundary_directory / 'boundary-manifest.json'),
        record_sha256=_sha256(boundary_directory / 'boundary-model.json'),
    )
    target = AnalysisTarget(
        target_id='load-gpu-float',
        paddle_commit=COMMIT,
        kernel_name='load',
        backend='GPU',
        layout='ALL_LAYOUT',
        dtype='float',
        source=Path('paddle/entry.cc'),
        entry='phi::LoadKernel',
    )
    return {
        'project_root': tmp_path,
        'run_directory': run,
        'paddle_root': paddle,
        'target': target,
        'paddle_commit': COMMIT,
        'boundary_bundle': boundary,
        'boundary_evidence_id': EVIDENCE,
        'source_bundle': source,
        'dependency_models': (model,),
        'model_call_models': (),
    }


def test_boundary_conditions_bind_calls_and_keep_contract_blocker(tmp_path):
    arguments = _context(tmp_path)

    first = prepare_boundary_condition_bundle(**arguments)
    second = prepare_boundary_condition_bundle(**arguments)
    record = json.loads(
        (first.directory / 'boundary-conditions.json').read_text()
    )

    assert first == second
    assert first.edge_count == 1
    assert first.bound_edge_count == 1
    assert first.resolved_upstream_gap_count == 1
    assert (
        record['bindings'][0]['calls'][0]['arguments'][0]['parameter_name']
        == 'input'
    )
    assert record['upstream_gaps'][0]['gap_id'] == 'gap-1111111111111111'
    assert record['resolved_upstream_gaps'][0]['gap_id'] == (
        'gap-1111111111111111'
    )
    assert record['classification'] is None
    assert {item['subject'] for item in record['conditions']} == {
        'call_binding',
        'contract_coverage',
    }
    assert any(item['status'] == 'confirmed' for item in record['conditions'])
    assert any(item['status'] == 'unresolved' for item in record['conditions'])
    assert {item['code'] for item in record['gaps']} == {
        'boundary-condition-unresolved'
    }
    schema = json.loads(
        Path(
            'schemas/phi-boundary/analysis/boundary-conditions-manifest-v1.schema.json'
        ).read_text()
    )
    assert set(schema['required']) == _MANIFEST_FIELDS


def test_boundary_conditions_reject_modified_record(tmp_path):
    arguments = _context(tmp_path)
    bundle = prepare_boundary_condition_bundle(**arguments)
    (bundle.directory / 'boundary-conditions.json').write_text('{}\n')

    with pytest.raises(BoundaryConditionBundleError, match='不一致'):
        load_boundary_condition_bundle(directory=bundle.directory, **arguments)
