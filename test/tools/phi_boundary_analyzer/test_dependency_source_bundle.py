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

from tools.phi_boundary_analyzer.dependency_source_bundle import (
    _MANIFEST_FIELDS,
    _RECORD_SUMMARY_FIELDS,
    _extract_symbols,
    _record_payload,
)
from tools.phi_boundary_analyzer.input_bundle import InputBundle
from tools.phi_boundary_analyzer.workspace import AnalysisTarget

COMMIT = '1' * 40


def test_extract_symbols_finds_out_of_class_member_definition():
    source = (
        'class DenseTensor { bool IsSharedWith(const DenseTensor&) const; };\n'
        'bool DenseTensor::IsSharedWith(const DenseTensor& other) const {\n'
        '  return this == &other;\n'
        '}\n'
    )

    matches = _extract_symbols(source, 'IsSharedWith')

    assert (2, 4, 'definition') in matches


def test_dependency_source_schema_matches_manifest_fields():
    schema = json.loads(
        Path(
            'schemas/phi-boundary/dependency-source-manifest-v1.schema.json'
        ).read_text(encoding='utf-8')
    )

    assert set(schema['required']) == _MANIFEST_FIELDS
    assert set(schema['properties']['record']['required']) == (
        _RECORD_SUMMARY_FIELDS
    )


def _target(source: Path) -> AnalysisTarget:
    return AnalysisTarget(
        target_id='load-gpu-float',
        paddle_commit=COMMIT,
        kernel_name='load',
        backend='GPU',
        layout='ALL_LAYOUT',
        dtype='float',
        source=source,
        entry='phi::LoadKernel',
    )


def _input_bundle(tmp_path: Path) -> InputBundle:
    directory = tmp_path / 'input-model'
    directory.mkdir()
    (directory / 'input-model.json').write_text(
        json.dumps(
            {
                'parameters': [
                    {'name': 'out', 'type': 'phi::DenseTensor *'},
                ]
            }
        ),
        encoding='utf-8',
    )
    return InputBundle(
        directory=directory,
        manifest=directory / 'input-manifest.json',
        manifest_sha256='2' * 64,
        model_sha256='3' * 64,
        source_manifest_sha256='4' * 64,
        parameter_count=1,
        boundary_parameter_count=1,
        condition_count=0,
        unresolved_parameter_count=1,
    )


def _write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')


def test_member_lookup_stays_with_receiver_type(tmp_path):
    paddle = tmp_path / 'paddle'
    source = Path('paddle/phi/kernels/impl/load.h')
    _write(
        paddle,
        source.as_posix(),
        '#include "paddle/phi/core/scalar.h"\n'
        '#include "paddle/phi/core/dense_tensor.h"\n'
        'void load(phi::DenseTensor* out) { out->dtype(); }\n',
    )
    _write(
        paddle,
        'paddle/phi/core/scalar.h',
        'class Scalar { public: int dtype() const { return 1; } };\n',
    )
    _write(
        paddle,
        'paddle/phi/core/dense_tensor.h',
        'class PADDLE_API DenseTensor {\n'
        ' public:\n'
        '  int dtype() const { return meta_; }\n'
        '  int meta_;\n'
        '};\n',
    )
    output = tmp_path / 'runs/run/dependency-sources/dep-1'
    output.mkdir(parents=True)

    payload = _record_payload(
        paddle_root=paddle,
        target=_target(source),
        candidate={
            'candidate_id': 'dep-1111111111111111',
            'function': 'dtype',
            'kind': 'member_call',
            'sites': [{'path': source.as_posix(), 'line': 3, 'column': 40}],
            'parameter_names': ['out'],
        },
        reason='输出类型决定是否转换。',
        input_bundle=_input_bundle(tmp_path),
        output_directory=output,
    )

    assert payload['resolution'] == 'source_captured'
    assert payload['lookup']['searched_paths'] == [
        'paddle/phi/core/dense_tensor.h'
    ]
    assert [item['path'] for item in payload['sources']] == [
        'paddle/phi/core/dense_tensor.h'
    ]
    assert payload['expansion']['mode'] == 'inline_allowed'


def test_call_lookup_uses_backend_companion_and_marks_complex_source(tmp_path):
    paddle = tmp_path / 'paddle'
    source = Path('paddle/phi/kernels/impl/load.h')
    _write(
        paddle,
        source.as_posix(),
        '#include "paddle/phi/kernels/cast_kernel.h"\n'
        'void load() { CastKernel(); }\n',
    )
    _write(
        paddle,
        'paddle/phi/kernels/cast_kernel.h',
        'template <typename T>\nvoid CastKernel(int value);\n',
    )
    _write(
        paddle,
        'paddle/phi/kernels/gpu/cast_kernel.cu',
        'template <typename T>\n'
        'void CastKernel(int value) {\n'
        '  value += 1;\n'
        '  value += 2;\n'
        '  value += 3;\n'
        '  value += 4;\n'
        '  value += 5;\n'
        '  value += 6;\n'
        '  value += 7;\n'
        '  value += 8;\n'
        '  value += 9;\n'
        '  value += 10;\n'
        '  value += 11;\n'
        '}\n',
    )
    output = tmp_path / 'runs/run/dependency-sources/dep-2'
    output.mkdir(parents=True)

    payload = _record_payload(
        paddle_root=paddle,
        target=_target(source),
        candidate={
            'candidate_id': 'dep-2222222222222222',
            'function': 'CastKernel',
            'kind': 'call',
            'sites': [{'path': source.as_posix(), 'line': 2, 'column': 15}],
            'parameter_names': [],
        },
        reason='转换会写入输出。',
        input_bundle=_input_bundle(tmp_path),
        output_directory=output,
    )

    assert payload['resolution'] == 'source_captured'
    assert (
        'paddle/phi/kernels/gpu/cast_kernel.cu'
        in payload['lookup']['searched_paths']
    )
    assert any(item['role'] == 'definition' for item in payload['sources'])
    assert payload['expansion']['mode'] == 'separate_analysis_required'
    assert payload['gaps'][0]['code'] == 'separate-analysis-required'


def test_standard_library_constructor_uses_public_contract(tmp_path):
    output = tmp_path / 'runs/run/dependency-sources/dep-3'
    output.mkdir(parents=True)

    payload = _record_payload(
        paddle_root=tmp_path / 'paddle',
        target=_target(Path('paddle/phi/kernels/impl/load.h')),
        candidate={
            'candidate_id': 'dep-3333333333333333',
            'function': 'std::ifstream::<constructor>',
            'kind': 'constructor',
        },
        reason='文件能否打开决定后续是否执行。',
        input_bundle=_input_bundle(tmp_path),
        output_directory=output,
    )

    assert payload['resolution'] == 'external_contract'
    assert payload['sources'] == []
    assert payload['expansion']['mode'] == 'public_contract'
    assert payload['gaps'] == []
