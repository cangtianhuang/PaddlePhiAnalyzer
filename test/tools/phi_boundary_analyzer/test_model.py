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

from tools.phi_boundary_analyzer.model import (
    AnalysisResult,
    Confidence,
    InventoryId,
    KernelVariant,
)


def test_kernel_variant_has_stable_inventory_id():
    variant = KernelVariant(
        kernel_name='pool2d',
        backend='GPUDNN',
        layout='ALL_LAYOUT',
        dtype='FLOAT32',
        source=Path('paddle/phi/kernels/gpudnn/pool_kernel.cu'),
        line=337,
        implementation='phi::Pool2dGPUDNNKernel',
    )

    assert variant.inventory_id == InventoryId(
        'pool2d/GPUDNN/ALL_LAYOUT/FLOAT32/'
        'paddle/phi/kernels/gpudnn/pool_kernel.cu:337'
    )


def test_analysis_results_are_distinct_and_complete():
    assert {result.value for result in AnalysisResult} == {
        'supported_static',
        'clean_reject',
        'bug',
        'unknown',
    }
    assert AnalysisResult.UNKNOWN != AnalysisResult.SUPPORTED_STATIC


def test_confidence_levels_are_distinct_and_complete():
    assert {confidence.value for confidence in Confidence} == {
        'high',
        'medium',
        'low',
    }


def test_kernel_variant_serialization_is_deterministic():
    variant = KernelVariant(
        kernel_name='relu',
        backend='GPU',
        layout='ALL_LAYOUT',
        dtype='float',
        source=Path('paddle/phi/kernels/gpu/activation_kernel.cu'),
        line=318,
        implementation='phi::ReluKernel',
    )

    assert variant.to_dict() == {
        'inventory_id': (
            'relu/GPU/ALL_LAYOUT/float/'
            'paddle/phi/kernels/gpu/activation_kernel.cu:318'
        ),
        'kernel_name': 'relu',
        'backend': 'GPU',
        'layout': 'ALL_LAYOUT',
        'dtype': 'float',
        'implementation': 'phi::ReluKernel',
        'source': 'paddle/phi/kernels/gpu/activation_kernel.cu',
        'line': 318,
    }
