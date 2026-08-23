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
from enum import Enum
from typing import TypeAlias


@dataclass(frozen=True)
class SourceRef:
    file: str
    line: int | None
    column: int | None


@dataclass(frozen=True)
class NodeMeta:
    source: SourceRef
    clang_type: str | None


@dataclass(frozen=True)
class MathIntegerType:
    pass


@dataclass(frozen=True)
class MachineIntegerType:
    bits: int
    signed: bool


@dataclass(frozen=True)
class BooleanType:
    pass


@dataclass(frozen=True)
class TensorType:
    pass


@dataclass(frozen=True)
class UnknownType:
    spelling: str


@dataclass(frozen=True)
class VoidType:
    pass


IRType: TypeAlias = (
    MathIntegerType
    | MachineIntegerType
    | BooleanType
    | TensorType
    | UnknownType
    | VoidType
)


@dataclass(frozen=True)
class Variable:
    name: str
    value_type: IRType
    meta: NodeMeta


@dataclass(frozen=True)
class IntegerLiteral:
    value: int
    value_type: IRType
    meta: NodeMeta


@dataclass(frozen=True)
class StringLiteral:
    value: str
    value_type: IRType
    meta: NodeMeta


@dataclass(frozen=True)
class NullPointerLiteral:
    value_type: IRType
    meta: NodeMeta


class TensorQueryKind(str, Enum):
    NUMEL = 'numel'
    DIM = 'dim'


@dataclass(frozen=True)
class TensorQuery:
    query: TensorQueryKind
    tensor: IRExpression
    index: IRExpression | None
    value_type: IRType
    meta: NodeMeta


@dataclass(frozen=True)
class Binary:
    operator: str
    left: IRExpression
    right: IRExpression
    value_type: IRType
    meta: NodeMeta


@dataclass(frozen=True)
class Unary:
    operator: str
    value: IRExpression
    value_type: IRType
    meta: NodeMeta


@dataclass(frozen=True)
class Cast:
    value: IRExpression
    target_type: IRType
    explicit: bool
    cast_kind: str
    meta: NodeMeta

    @property
    def value_type(self) -> IRType:
        return self.target_type


@dataclass(frozen=True)
class Call:
    function: str
    arguments: tuple[IRExpression | Opaque, ...]
    value_type: IRType
    meta: NodeMeta
    resolved: bool = True


IRExpression: TypeAlias = (
    Variable
    | IntegerLiteral
    | StringLiteral
    | NullPointerLiteral
    | TensorQuery
    | Binary
    | Unary
    | Cast
    | Call
)


@dataclass(frozen=True)
class Assign:
    target: Variable
    value: IRExpression | Opaque
    meta: NodeMeta


@dataclass(frozen=True)
class ExpressionStatement:
    value: IRExpression | Opaque
    meta: NodeMeta


@dataclass(frozen=True)
class Return:
    value: IRExpression | Opaque | None
    meta: NodeMeta


@dataclass(frozen=True)
class If:
    condition: IRExpression | Opaque
    then_body: tuple[IRStatement, ...]
    else_body: tuple[IRStatement, ...]
    meta: NodeMeta


@dataclass(frozen=True)
class Loop:
    kind: str
    condition: IRExpression | Opaque | None
    body: tuple[IRStatement, ...]
    meta: NodeMeta
    initialization: tuple[IRStatement, ...] = ()
    updates: tuple[IRExpression | Opaque, ...] = ()


@dataclass(frozen=True)
class Launch:
    kernel: str
    grid: tuple[IRExpression | Opaque, ...]
    block: tuple[IRExpression | Opaque, ...]
    shared_memory: IRExpression | Opaque
    stream: IRExpression | Opaque
    arguments: tuple[IRExpression | Opaque, ...]
    meta: NodeMeta


@dataclass(frozen=True)
class Opaque:
    ast_kind: str
    reason: str
    children: tuple[IRExpression | Opaque, ...]
    meta: NodeMeta


IRStatement: TypeAlias = (
    Assign | ExpressionStatement | Return | If | Loop | Launch | Opaque
)


@dataclass(frozen=True)
class Function:
    name: str
    parameters: tuple[Variable, ...]
    body: tuple[IRStatement, ...]
    return_type: IRType
    meta: NodeMeta
