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

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from typing import TYPE_CHECKING

from z3 import ArithRef, BoolRef, ExprRef, Int

if TYPE_CHECKING:
    from .ir import MachineIntegerType

INT32_MAX = (1 << 31) - 1
UINT32_MAX = (1 << 32) - 1


def wrap_machine_integer(
    value: int,
    value_type: MachineIntegerType,
) -> int:
    modulus = 1 << value_type.bits
    wrapped = value % modulus
    if value_type.signed and wrapped >= 1 << (value_type.bits - 1):
        return wrapped - modulus
    return wrapped


@dataclass(frozen=True)
class TensorState:
    parameter: str
    numel: ArithRef
    dimensions: tuple[ArithRef, ...]


@dataclass(frozen=True)
class BoundarySeed:
    name: str
    tensors: tuple[TensorState, ...]
    assumptions: tuple[BoolRef, ...]

    def require_tensor(self, parameter: str) -> TensorState:
        for tensor in self.tensors:
            if tensor.parameter == parameter:
                return tensor
        raise KeyError(f'边界种子中不存在 Tensor 参数：{parameter}')


@dataclass(frozen=True)
class LaunchState:
    kernel: str
    grid: tuple[ExprRef, ...]
    block: tuple[ExprRef, ...]
    shared_memory: ExprRef
    stream: ExprRef
    arguments: tuple[ExprRef, ...]


@dataclass(frozen=True)
class ConversionState:
    source: ExprRef
    result: ExprRef
    source_bits: int
    source_signed: bool
    target_bits: int
    target_signed: bool
    explicit: bool
    source_file: str
    source_line: int | None
    source_column: int | None


@dataclass(frozen=True)
class PathState:
    seed_name: str
    tensors: tuple[TensorState, ...]
    constraints: tuple[BoolRef, ...]
    variables: tuple[tuple[str, ExprRef | TensorState], ...] = ()
    launches: tuple[LaunchState, ...] = ()
    conversions: tuple[ConversionState, ...] = ()
    returned: bool = False
    unknown_reasons: tuple[str, ...] = ()

    @classmethod
    def from_seed(cls, seed: BoundarySeed) -> PathState:
        return cls(
            seed_name=seed.name,
            tensors=seed.tensors,
            constraints=seed.assumptions,
            variables=tuple(
                (tensor.parameter, tensor) for tensor in seed.tensors
            ),
        )

    def require_tensor(self, parameter: str) -> TensorState:
        for tensor in self.tensors:
            if tensor.parameter == parameter:
                return tensor
        raise KeyError(f'路径状态中不存在 Tensor 参数：{parameter}')

    def require_value(self, name: str) -> ExprRef | TensorState:
        for variable_name, value in reversed(self.variables):
            if variable_name == name:
                return value
        raise KeyError(f'路径状态中不存在变量：{name}')

    def with_value(
        self,
        name: str,
        value: ExprRef | TensorState,
    ) -> PathState:
        variables = tuple(
            (variable_name, variable_value)
            for variable_name, variable_value in self.variables
            if variable_name != name
        )
        return dataclass_replace(self, variables=(*variables, (name, value)))

    def with_constraint(self, constraint: BoolRef) -> PathState:
        return dataclass_replace(
            self,
            constraints=(*self.constraints, constraint),
        )

    def with_launch(self, launch: LaunchState) -> PathState:
        return dataclass_replace(self, launches=(*self.launches, launch))

    def with_conversions(
        self,
        conversions: tuple[ConversionState, ...],
    ) -> PathState:
        return dataclass_replace(
            self,
            conversions=(*self.conversions, *conversions),
        )

    def with_return(self) -> PathState:
        return dataclass_replace(self, returned=True)

    def with_unknown(self, reason: str) -> PathState:
        return dataclass_replace(
            self,
            unknown_reasons=(*self.unknown_reasons, reason),
        )

    @property
    def halted(self) -> bool:
        return self.returned or bool(self.unknown_reasons)


def _tensor_state(seed_name: str, parameter: str, rank: int) -> TensorState:
    prefix = f'{seed_name}.{parameter}'
    return TensorState(
        parameter=parameter,
        numel=Int(f'{prefix}.numel'),
        dimensions=tuple(Int(f'{prefix}.dim{index}') for index in range(rank)),
    )


def make_boundary_seeds(
    tensor_parameters: tuple[str, ...],
    *,
    rank: int,
) -> tuple[BoundarySeed, BoundarySeed]:
    if rank < 1:
        raise ValueError('边界种子的 Tensor rank 必须至少为 1')

    zero_tensors = tuple(
        _tensor_state('zero-size', parameter, rank)
        for parameter in tensor_parameters
    )
    zero_assumptions = tuple(
        assumption
        for tensor in zero_tensors
        for assumption in (
            tensor.numel == 0,
            tensor.dimensions[0] == 0,
            *(dimension >= 0 for dimension in tensor.dimensions[1:]),
        )
    )

    large_tensors = tuple(
        _tensor_state('int32-overflow', parameter, rank)
        for parameter in tensor_parameters
    )
    large_assumptions = tuple(
        assumption
        for tensor in large_tensors
        for assumption in (
            tensor.numel == INT32_MAX + 1,
            tensor.dimensions[0] == INT32_MAX + 1,
            *(dimension == 1 for dimension in tensor.dimensions[1:]),
        )
    )

    return (
        BoundarySeed('zero-size', zero_tensors, zero_assumptions),
        BoundarySeed('int32-overflow', large_tensors, large_assumptions),
    )
