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

from dataclasses import FrozenInstanceError

import pytest

from paddle_phi_analyzer.modeling.ir import (
    Binary,
    BooleanType,
    Cast,
    IntegerLiteral,
    Launch,
    MachineIntegerType,
    MathIntegerType,
    NodeMeta,
    NullPointerLiteral,
    Opaque,
    SourceRef,
    TensorQuery,
    TensorQueryKind,
    TensorType,
    UnknownType,
    Variable,
)


def meta(clang_type: str = 'int') -> NodeMeta:
    return NodeMeta(
        source=SourceRef('kernel.cu', 14, 16),
        clang_type=clang_type,
    )


def test_ir_distinguishes_integer_boolean_tensor_and_unknown_types():
    int32 = MachineIntegerType(bits=32, signed=True)
    int64 = MachineIntegerType(bits=64, signed=True)

    assert int32 != int64
    assert MathIntegerType() != int64
    assert BooleanType() != int32
    assert TensorType() != UnknownType('dim3')


def test_ir_preserves_cast_width_source_and_clang_type():
    count = Variable(
        name='count',
        value_type=MachineIntegerType(bits=64, signed=True),
        meta=meta('long long'),
    )

    narrowed = Cast(
        value=count,
        target_type=MachineIntegerType(bits=32, signed=True),
        explicit=True,
        cast_kind='IntegralCast',
        meta=meta('int'),
    )

    assert narrowed.value.value_type.bits == 64
    assert narrowed.target_type.bits == 32
    assert narrowed.meta.source == SourceRef('kernel.cu', 14, 16)
    assert narrowed.meta.clang_type == 'int'
    with pytest.raises(FrozenInstanceError):
        narrowed.explicit = False


def test_ir_represents_tensor_query_binary_launch_and_opaque_nodes():
    tensor = Variable('input', TensorType(), meta('const TensorMeta &'))
    count = TensorQuery(
        query=TensorQueryKind.NUMEL,
        tensor=tensor,
        index=None,
        value_type=MachineIntegerType(bits=64, signed=True),
        meta=meta('long long'),
    )
    blocks = Variable(
        'blocks',
        MachineIntegerType(bits=32, signed=True),
        meta(),
    )
    condition = Binary(
        operator='>',
        left=blocks,
        right=IntegerLiteral(
            0,
            MachineIntegerType(bits=32, signed=True),
            meta(),
        ),
        value_type=BooleanType(),
        meta=meta('bool'),
    )
    launch = Launch(
        kernel='DeviceKernel',
        grid=(blocks,),
        block=(
            IntegerLiteral(
                256,
                MachineIntegerType(bits=32, signed=True),
                meta(),
            ),
        ),
        shared_memory=IntegerLiteral(
            0,
            MachineIntegerType(bits=64, signed=False),
            meta('size_t'),
        ),
        stream=NullPointerLiteral(UnknownType('void *'), meta('void *')),
        arguments=(count,),
        meta=meta('void'),
    )
    opaque = Opaque(
        ast_kind='WhileStmt',
        reason='暂不支持循环',
        children=(condition,),
        meta=meta(None),
    )

    assert launch.kernel == 'DeviceKernel'
    assert launch.grid == (blocks,)
    assert launch.arguments == (count,)
    assert launch.shared_memory.value == 0
    assert isinstance(launch.stream, NullPointerLiteral)
    assert opaque.ast_kind == 'WhileStmt'
    assert opaque.children == (condition,)
