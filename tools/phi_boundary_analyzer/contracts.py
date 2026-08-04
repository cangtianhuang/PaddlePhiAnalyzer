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
from typing import TYPE_CHECKING

from z3 import (
    BoolRef,
    BV2Int,
    ExprRef,
    Or,
    Solver,
    is_bv_value,
    sat,
    unknown,
)

if TYPE_CHECKING:
    from .domains import ConversionState, PathState
    from .executor import ExecutionResult


@dataclass(frozen=True)
class ContractFinding:
    contract_id: str
    seed_name: str
    message: str
    source_file: str | None
    source_line: int | None
    witness: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class ContractEvaluation:
    findings: tuple[ContractFinding, ...]
    unknown_reasons: tuple[str, ...]
    checked_points: int


def _check_predicate(
    path: PathState,
    predicate: BoolRef,
) -> tuple[bool | None, Solver]:
    solver = Solver()
    solver.add(*path.constraints, predicate)
    result = solver.check()
    if result == sat:
        return True, solver
    if result == unknown:
        return None, solver
    return False, solver


def _zero_component_finding(
    path: PathState,
    *,
    contract_id: str,
    role: str,
    index: int,
    value: ExprRef,
) -> ContractFinding | str | None:
    violated, solver = _check_predicate(path, value == 0)
    if violated is None:
        return f'{contract_id}: 求解器无法判断'
    if not violated:
        return None
    concrete = solver.model().eval(value, model_completion=True)
    return ContractFinding(
        contract_id=contract_id,
        seed_name=path.seed_name,
        message=f'CUDA launch 的 {role}[{index}] 可以为 0',
        source_file=None,
        source_line=None,
        witness=((f'{role}[{index}]', str(concrete)),),
    )


def _narrowing_predicate(conversion: ConversionState) -> BoolRef:
    source_value = BV2Int(
        conversion.source,
        is_signed=conversion.source_signed,
    )
    if conversion.target_signed:
        minimum = -(1 << (conversion.target_bits - 1))
        maximum = (1 << (conversion.target_bits - 1)) - 1
    else:
        minimum = 0
        maximum = (1 << conversion.target_bits) - 1
    return Or(source_value < minimum, source_value > maximum)


def _machine_value_text(value: ExprRef, *, bits: int, signed: bool) -> str:
    if not is_bv_value(value):
        return str(value)
    integer = value.as_long()
    if signed and integer >= 1 << (bits - 1):
        integer -= 1 << bits
    return str(integer)


def _narrowing_finding(
    path: PathState,
    conversion: ConversionState,
) -> ContractFinding | str | None:
    contract_id = 'machine-int.narrowing-preserves-value'
    violated, solver = _check_predicate(
        path,
        _narrowing_predicate(conversion),
    )
    if violated is None:
        return f'{contract_id}: 求解器无法判断'
    if not violated:
        return None
    source = solver.model().eval(conversion.source, model_completion=True)
    result = solver.model().eval(conversion.result, model_completion=True)
    return ContractFinding(
        contract_id=contract_id,
        seed_name=path.seed_name,
        message=(
            f'{conversion.source_bits} 位整数转 {conversion.target_bits} 位整数'
            '时可以丢失原值'
        ),
        source_file=conversion.source_file,
        source_line=conversion.source_line,
        witness=(
            (
                'source',
                _machine_value_text(
                    source,
                    bits=conversion.source_bits,
                    signed=conversion.source_signed,
                ),
            ),
            (
                'result',
                _machine_value_text(
                    result,
                    bits=conversion.target_bits,
                    signed=conversion.target_signed,
                ),
            ),
        ),
    )


def _contains_expression(root: ExprRef, target: ExprRef) -> bool:
    if root.eq(target):
        return True
    return any(_contains_expression(child, target) for child in root.children())


def _conversion_is_relevant(
    path: PathState,
    conversion: ConversionState,
) -> bool:
    roots = [*path.constraints]
    for launch in path.launches:
        roots.extend(
            (
                *launch.grid,
                *launch.block,
                launch.shared_memory,
                launch.stream,
                *launch.arguments,
            )
        )
    return any(_contains_expression(root, conversion.result) for root in roots)


def evaluate_contracts(execution: ExecutionResult) -> ContractEvaluation:
    findings = []
    unknown_reasons = []
    checked_points = 0
    for path in execution.paths:
        for launch in path.launches:
            for role, values, contract_id in (
                ('grid', launch.grid, 'cuda-launch.grid-positive'),
                ('block', launch.block, 'cuda-launch.block-positive'),
            ):
                for index, value in enumerate(values):
                    checked_points += 1
                    result = _zero_component_finding(
                        path,
                        contract_id=contract_id,
                        role=role,
                        index=index,
                        value=value,
                    )
                    if isinstance(result, ContractFinding):
                        findings.append(result)
                    elif result is not None:
                        unknown_reasons.append(result)
        for conversion in path.conversions:
            if not _conversion_is_relevant(path, conversion):
                continue
            checked_points += 1
            result = _narrowing_finding(path, conversion)
            if isinstance(result, ContractFinding):
                findings.append(result)
            elif result is not None:
                unknown_reasons.append(result)
    return ContractEvaluation(
        findings=tuple(findings),
        unknown_reasons=tuple(dict.fromkeys(unknown_reasons)),
        checked_points=checked_points,
    )
