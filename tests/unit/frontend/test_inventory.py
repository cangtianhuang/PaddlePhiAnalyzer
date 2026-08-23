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

from paddle_phi_analyzer.frontend.inventory import scan_registration_file

FIXTURE = Path('tests/fixtures/registrations.cu')


def source_line(text: str) -> int:
    return next(
        line_number
        for line_number, line in enumerate(
            FIXTURE.read_text(encoding='utf-8').splitlines(),
            start=1,
        )
        if text in line
    )


def test_scan_registration_file_expands_direct_dtype_variants():
    variants, diagnostics = scan_registration_file(FIXTURE)

    identities = {
        (
            item.kernel_name,
            item.backend,
            item.layout,
            item.implementation,
            item.dtype,
        )
        for item in variants
    }
    assert identities == {
        ('relu', 'GPU', 'ALL_LAYOUT', 'phi::ReluKernel', 'float'),
        ('relu', 'GPU', 'ALL_LAYOUT', 'phi::ReluKernel', 'double'),
        ('pool2d', 'GPUDNN', 'ALL_LAYOUT', 'phi::Pool2dKernel', 'float'),
        (
            'nested',
            'GPU',
            'ALL_LAYOUT',
            'phi::NestedKernel<std::pair<int, float>>',
            'phi::float16',
        ),
    }
    assert len(diagnostics) == 1
    assert diagnostics[0].line == source_line('PD_REGISTER_KERNEL(name, GPU')
    assert '宏定义' in diagnostics[0].reason


def test_comments_and_strings_do_not_create_variants():
    variants, _ = scan_registration_file(FIXTURE)

    assert all(not item.kernel_name.startswith('fake_') for item in variants)


def test_inventory_output_is_sorted_by_stable_id():
    variants, _ = scan_registration_file(FIXTURE)

    assert variants == sorted(variants, key=lambda item: item.inventory_id)


def test_unexpanded_registration_macros_remain_explicit_diagnostics(tmp_path):
    source = tmp_path / 'macro_registration.cc'
    source.write_text(
        'PD_REGISTER_KERNEL_FOR_ALL_BACKEND_DTYPE(view_shape, '
        'phi::ViewShapeKernel);\n'
        'PD_REGISTER_KERNEL_FOR_ALL_DTYPE(shadow_feed, '
        'phi::ShadowFeedKernel);\n',
        encoding='utf-8',
    )

    variants, diagnostics = scan_registration_file(source)

    assert variants == []
    assert len(diagnostics) == 2
    assert all('未展开' in item.reason for item in diagnostics)
    assert [item.line for item in diagnostics] == [1, 2]
