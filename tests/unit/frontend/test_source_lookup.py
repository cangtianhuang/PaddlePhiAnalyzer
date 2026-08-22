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

from pathlib import Path

from paddle_phi_analyzer.frontend import source_lookup
from paddle_phi_analyzer.modeling import (
    dependency_source_bundle,
    model_call_source_bundle,
)


def _write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')


def test_extract_symbols_preserves_member_definition_span():
    source = (
        'class DenseTensor { bool IsSharedWith(const DenseTensor&) const; };\n'
        'bool DenseTensor::IsSharedWith(const DenseTensor& other) const {\n'
        '  return this == &other;\n'
        '}\n'
    )

    assert (2, 4, 'definition') in source_lookup.extract_symbols(
        source, 'IsSharedWith'
    )


def test_relevant_include_paths_stops_at_matching_include(tmp_path):
    paddle = tmp_path / 'paddle'
    seed = Path('paddle/phi/kernels/load.cc')
    _write(
        paddle,
        seed.as_posix(),
        '#include "paddle/phi/core/dense_tensor.h"\n'
        'void load() { out->dtype(); }\n',
    )
    header = Path('paddle/phi/core/dense_tensor.h')
    _write(
        paddle,
        header.as_posix(),
        'class DenseTensor { public: int dtype() const { return 1; } };\n',
    )

    assert source_lookup.relevant_include_paths(
        paddle,
        {seed},
        function='dtype',
        type_name='DenseTensor',
    ) == (header,)


def test_companion_paths_adds_backend_kernel_source(tmp_path):
    paddle = tmp_path / 'paddle'
    header = Path('paddle/phi/kernels/cast_kernel.h')
    backend = Path('paddle/phi/kernels/gpu/cast_kernel.cu')
    _write(paddle, header.as_posix(), 'void CastKernel();\n')
    _write(paddle, backend.as_posix(), 'void CastKernel() {}\n')

    assert source_lookup.companion_paths(paddle, (header,), 'GPU') == (
        header,
        backend,
    )


def test_companion_paths_adds_impl_source(tmp_path):
    paddle = tmp_path / 'paddle'
    header = Path('paddle/phi/core/dense_tensor.h')
    implementation = Path('paddle/phi/core/dense_tensor_impl.cc')
    _write(paddle, header.as_posix(), 'class DenseTensor {};\n')
    _write(paddle, implementation.as_posix(), 'void DenseTensor::run() {}\n')

    paths = source_lookup.companion_paths(paddle, (header,), 'GPU')

    assert implementation in paths


def test_both_source_bundles_bind_shared_lookup_interfaces():
    assert (
        dependency_source_bundle.relevant_include_paths
        is source_lookup.relevant_include_paths
    )
    assert (
        dependency_source_bundle.companion_paths
        is source_lookup.companion_paths
    )
    assert (
        dependency_source_bundle.extract_symbols
        is source_lookup.extract_symbols
    )
    assert (
        model_call_source_bundle.relevant_include_paths
        is source_lookup.relevant_include_paths
    )
    assert (
        model_call_source_bundle.companion_paths
        is source_lookup.companion_paths
    )
    assert (
        model_call_source_bundle.extract_symbols
        is source_lookup.extract_symbols
    )
