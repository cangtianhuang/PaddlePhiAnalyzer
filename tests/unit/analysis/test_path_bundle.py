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

from paddle_phi_analyzer.analysis.path_bundle import (
    _MANIFEST_FIELDS,
    PathBundleError,
    load_path_bundle,
    prepare_path_bundle,
)
from paddle_phi_analyzer.frontend.workspace import AnalysisTarget

COMMIT = '1' * 40
EVIDENCE = '2' * 64


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _context(tmp_path: Path, *, omit_expression: str | None = None):
    run = tmp_path / '.workspace/runs/test-run'
    directory = run / 'boundary-conditions'
    confirmed = [
        'std::ifstream(file_path, std::ios::binary)',
        'file_open == false => reject before output access',
        'out != null',
        'seek == -1 or seek >= 0',
        'seek != -1 => DeserializeFromStream(..., seek, shape)',
        'out_dtype = load_as_fp16 ? FLOAT16 : in_dtype',
        'in_dtype != out_dtype => CastKernel(dev_ctx, *out, out_dtype, out)',
        'byte_offset = seek * SizeOfType(data_type())',
        'tensor.Resize(make_ddim(shape))',
        'byte_count = numel() * SizeOfType(data_type())',
    ]
    unresolved = [
        'required_file_bytes <= available_file_bytes',
        'numel * element_size fits size_t',
        'all output allocation and copy sizes are valid',
        'seek * element_size fits size_t and stream offset',
        'all shape dimensions and numel are valid',
        'CastCUDAKernel completes for the selected dtype and size',
    ]
    conditions = []
    gaps = []
    for index, expression in enumerate([*confirmed, *unresolved]):
        if expression == omit_expression:
            continue
        condition_id = f'bcond-{index:016x}'
        status = 'confirmed' if expression in confirmed else 'unresolved'
        conditions.append(
            {
                'condition_id': condition_id,
                'status': status,
                'expression': expression,
            }
        )
        if status == 'unresolved':
            gaps.append(
                {
                    'gap_id': f'gap-{index:016x}',
                    'scope_id': 'entry',
                    'code': 'boundary-condition-unresolved',
                    'message': expression,
                    'condition_id': condition_id,
                }
            )
    functions = [
        'std::ifstream::<constructor>',
        'DeserializeFromStream',
        'TensorFromStream',
        'read',
        'resize',
        'dtype',
        'CastKernel',
        'CastCUDAKernel',
    ]
    bindings = [
        {
            'binding_id': f'binding-{index:016x}',
            'function': function,
            'callee_scope_id': f'scope-{index}',
        }
        for index, function in enumerate(functions)
    ]
    boundary_record = directory / 'boundary-conditions.json'
    _write_json(
        boundary_record,
        {
            'conditions': conditions,
            'bindings': bindings,
            'gaps': gaps,
        },
    )
    boundary_manifest = directory / 'boundary-conditions-manifest.json'
    _write_json(boundary_manifest, {'schema_version': 1})
    boundary = SimpleNamespace(
        directory=directory,
        manifest_sha256=_sha256(boundary_manifest),
        record_sha256=_sha256(boundary_record),
    )
    target = AnalysisTarget(
        target_id='load-gpu-float',
        paddle_commit=COMMIT,
        kernel_name='load',
        backend='GPU',
        layout='ALL_LAYOUT',
        dtype='float',
        source=Path('paddle/phi/kernels/gpu/load_kernel.cu'),
        entry='phi::LoadKernel',
    )
    return {
        'project_root': tmp_path,
        'run_directory': run,
        'target': target,
        'paddle_commit': COMMIT,
        'boundary_condition_bundle': boundary,
        'boundary_condition_evidence_id': EVIDENCE,
    }


def test_path_bundle_builds_satisfiable_load_paths(tmp_path):
    arguments = _context(tmp_path)

    first = prepare_path_bundle(**arguments)
    second = prepare_path_bundle(**arguments)
    record = json.loads((first.directory / 'paths.json').read_text())
    by_name = {item['name']: item for item in record['paths']}

    assert first == second
    assert first.path_count == 7
    assert first.rejected_path_count == 3
    assert first.unknown_path_count == 4
    assert first.new_gap_count == 0
    assert {item['solver_result'] for item in record['paths']} == {'sat'}
    assert by_name['null-output']['outcome'] == 'rejected'
    assert by_name['null-output']['classification'] is None
    assert by_name['invalid-seek']['outcome'] == 'rejected'
    assert by_name['file-open-failure']['outcome'] == 'rejected'
    assert by_name['full-record-no-conversion']['blocking_gap_ids']
    assert by_name['full-record-conversion']['blocking_gap_ids']
    assert by_name['shaped-no-conversion']['blocking_gap_ids']
    assert by_name['shaped-conversion']['blocking_gap_ids']
    gap_ids = {item['gap_id'] for item in record['gaps']}
    assert all(
        path['blocking_gap_ids']
        and set(path['blocking_gap_ids']).issubset(gap_ids)
        for path in record['paths']
        if path['outcome'] == 'unknown'
    )
    assert (
        record['upstream_gaps']
        == json.loads(
            (
                arguments['boundary_condition_bundle'].directory
                / 'boundary-conditions.json'
            ).read_text()
        )['gaps']
    )
    assert record['classification'] is None
    schema = json.loads(
        Path(
            'schemas/phi-boundary/analysis/path-manifest-v1.schema.json'
        ).read_text()
    )
    assert set(schema['required']) == _MANIFEST_FIELDS


def test_path_bundle_marks_missing_rule_input(tmp_path):
    arguments = _context(tmp_path, omit_expression='out != null')

    bundle = prepare_path_bundle(**arguments)
    record = json.loads((bundle.directory / 'paths.json').read_text())

    assert any(
        item['code'] == 'path-rule-input-missing'
        and item['required_value'] == 'out != null'
        for item in record['new_gaps']
    )
    null_path = next(
        item for item in record['paths'] if item['name'] == 'null-output'
    )
    assert null_path['outcome'] == 'unknown'
    assert null_path['blocking_gap_ids']
    assert record['classification'] is None


def test_path_bundle_rejects_modified_record(tmp_path):
    arguments = _context(tmp_path)
    bundle = prepare_path_bundle(**arguments)
    (bundle.directory / 'paths.json').write_text('{}\n')

    with pytest.raises(PathBundleError, match='不一致'):
        load_path_bundle(directory=bundle.directory, **arguments)
