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

from tools.phi_boundary_analyzer.boundary_bundle import (
    _MANIFEST_FIELDS,
    BoundaryBundleError,
    BoundaryModelInput,
    load_boundary_bundle,
    prepare_boundary_bundle,
)
from tools.phi_boundary_analyzer.workspace import AnalysisTarget

COMMIT = '1' * 40
EVIDENCE = '2' * 64


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding='utf-8')


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model_input(
    run: Path,
    *,
    candidate_id: str,
    category: str,
    functions: list[dict[str, object]],
    gaps: list[dict[str, str]],
    new_calls: list[dict[str, object]],
) -> BoundaryModelInput:
    directory_name = (
        'dependency-models' if category == 'dependency' else 'model-call-models'
    )
    record_name = (
        'dependency-model.json'
        if category == 'dependency'
        else 'model-call-model.json'
    )
    manifest_name = (
        'dependency-model-manifest.json'
        if category == 'dependency'
        else 'model-call-model-manifest.json'
    )
    directory = run / directory_name / candidate_id
    _write_json(
        directory / record_name,
        {
            'candidate': {
                'candidate_id': candidate_id,
                'function': 'First' if category == 'dependency' else 'Second',
            },
            'resolution': 'modeled_with_gaps' if gaps else 'modeled',
            'functions': functions,
            'new_dependency_candidates': new_calls,
            'gaps': gaps,
        },
    )
    _write_json(directory / manifest_name, {'schema_version': 1})
    return BoundaryModelInput(
        candidate_id=candidate_id,
        evidence_id=('3' * 64 if category == 'dependency' else '4' * 64),
        directory=directory,
        manifest_sha256=_sha256(directory / manifest_name),
        record_sha256=_sha256(directory / record_name),
    )


def _context(tmp_path: Path):
    run = tmp_path / '.workspace/runs/test-run'
    input_directory = run / 'input-model'
    _write_json(
        input_directory / 'input-model.json',
        {
            'parameters': [
                {
                    'parameter_id': 'param-shape',
                    'name': 'shape',
                    'conditions': [
                        {
                            'condition_id': 'cond-1',
                            'kind': 'type',
                            'expression': 'vector<int64_t>',
                        }
                    ],
                }
            ],
            'unresolved_conditions': [
                {'parameter_id': 'param-shape', 'reason': '尚无大小限制。'}
            ],
        },
    )
    dependencies = run / 'dependencies'
    _write_json(
        dependencies / 'dependency-candidates.json',
        {
            'candidates': [
                {
                    'candidate_id': 'dep-1111111111111111',
                    'function': 'First',
                    'sites': [{'path': 'entry.h', 'line': 10, 'column': 3}],
                    'parameter_names': ['shape'],
                }
            ]
        },
    )
    dependency_selection = run / 'dependency-selection'
    _write_json(
        dependency_selection / 'dependency-selection.json',
        {
            'decisions': [
                {
                    'candidate_id': 'dep-1111111111111111',
                    'decision': 'follow',
                    'reason': '读取 shape。',
                }
            ]
        },
    )
    model_calls = run / 'model-calls'
    _write_json(
        model_calls / 'model-call-candidates.json',
        {
            'candidates': [
                {
                    'candidate_id': 'mcall-2222222222222222',
                    'function': 'Second',
                    'parent_candidate_id': 'dep-1111111111111111',
                    'locations': [
                        {'path': 'first.cc', 'line': 20, 'column': 5}
                    ],
                }
            ]
        },
    )
    model_call_selection = run / 'model-call-selection'
    _write_json(
        model_call_selection / 'model-call-selection.json',
        {
            'decisions': [
                {
                    'candidate_id': 'mcall-2222222222222222',
                    'decision': 'follow',
                    'reason': '继续处理 shape。',
                }
            ]
        },
    )
    dependency_model = _model_input(
        run,
        candidate_id='dep-1111111111111111',
        category='dependency',
        functions=[
            {
                'model_id': 'model-1111111111111111',
                'function': 'First',
                'signature': 'void (Shape)',
                'location': {'path': 'first.cc', 'line': 1, 'column': 1},
                'parameters': [{'name': 'shape'}],
                'parameter_access': [
                    {'name': 'shape', 'access': 'read', 'write_basis': []}
                ],
                'branches': [
                    {
                        'kind': 'IfStmt',
                        'condition': 'shape.empty()',
                        'location': {
                            'path': 'first.cc',
                            'line': 2,
                            'column': 3,
                        },
                    }
                ],
                'returns': [],
                'direct_calls': [],
            }
        ],
        gaps=[],
        new_calls=[],
    )
    model_call_model = _model_input(
        run,
        candidate_id='mcall-2222222222222222',
        category='model_call',
        functions=[
            {
                'model_id': 'model-2222222222222222',
                'function': 'Second',
                'signature': 'void (Shape)',
                'location': {'path': 'second.cc', 'line': 1, 'column': 1},
                'parameters': [{'name': 'shape'}],
                'parameter_access': [],
                'branches': [],
                'returns': [
                    {
                        'has_value': False,
                        'location': {
                            'path': 'second.cc',
                            'line': 4,
                            'column': 3,
                        },
                    }
                ],
                'direct_calls': [{'function': 'Third'}],
            }
        ],
        gaps=[],
        new_calls=[{'function': 'Third'}],
    )
    target = AnalysisTarget(
        target_id='load-gpu-float',
        paddle_commit=COMMIT,
        kernel_name='load',
        backend='GPU',
        layout='ALL_LAYOUT',
        dtype='float',
        source=Path('load_kernel.cu'),
        entry='phi::LoadKernel',
    )
    bundles = {
        'input_bundle': SimpleNamespace(
            directory=input_directory,
            manifest_sha256='5' * 64,
        ),
        'dependency_bundle': SimpleNamespace(
            directory=dependencies,
            manifest_sha256='6' * 64,
        ),
        'dependency_selection': SimpleNamespace(
            directory=dependency_selection,
            manifest_sha256='7' * 64,
        ),
        'dependency_models': (dependency_model,),
        'model_call_bundle': SimpleNamespace(
            directory=model_calls,
            manifest_sha256='8' * 64,
        ),
        'model_call_selection': SimpleNamespace(
            directory=model_call_selection,
            manifest_sha256='9' * 64,
        ),
        'model_call_models': (model_call_model,),
    }
    return run, target, bundles


def test_boundary_bundle_connects_scopes_and_keeps_gaps(tmp_path):
    run, target, bundles = _context(tmp_path)

    first = prepare_boundary_bundle(
        project_root=tmp_path,
        run_directory=run,
        target=target,
        paddle_commit=COMMIT,
        input_evidence_id=EVIDENCE,
        **bundles,
    )
    second = prepare_boundary_bundle(
        project_root=tmp_path,
        run_directory=run,
        target=target,
        paddle_commit=COMMIT,
        input_evidence_id=EVIDENCE,
        **bundles,
    )
    record = json.loads(
        (first.directory / 'boundary-model.json').read_text(encoding='utf-8')
    )

    assert first == second
    assert first.readiness == 'with_gaps'
    assert first.scope_count == 3
    assert first.edge_count == 2
    assert first.step_count == 4
    assert first.gap_count == 4
    assert record['classification'] is None
    assert {item['code'] for item in record['gaps']} == {
        'call-argument-binding-incomplete',
        'input-condition-unresolved',
        'model-call-nested-calls-not-reviewed',
    }
    schema = json.loads(
        Path('schemas/phi-boundary/boundary-manifest-v1.schema.json').read_text(
            encoding='utf-8'
        )
    )
    assert set(schema['required']) == _MANIFEST_FIELDS


def test_boundary_bundle_rejects_modified_record(tmp_path):
    run, target, bundles = _context(tmp_path)
    bundle = prepare_boundary_bundle(
        project_root=tmp_path,
        run_directory=run,
        target=target,
        paddle_commit=COMMIT,
        input_evidence_id=EVIDENCE,
        **bundles,
    )
    (bundle.directory / 'boundary-model.json').write_text(
        '{}\n', encoding='utf-8'
    )

    with pytest.raises(BoundaryBundleError, match='发生变化'):
        load_boundary_bundle(
            project_root=tmp_path,
            directory=bundle.directory,
            run_directory=run,
            target=target,
            paddle_commit=COMMIT,
            input_evidence_id=EVIDENCE,
            **bundles,
        )
