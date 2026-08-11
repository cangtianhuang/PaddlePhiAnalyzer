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

from z3 import (
    UGE,
    UGT,
    ULE,
    ULT,
    ArithRef,
    BitVecRef,
    BitVecVal,
    BoolRef,
    BoolVal,
    ExprRef,
    Extract,
    Int2BV,
    IntVal,
    LShR,
    Not,
    SignExt,
    Solver,
    UDiv,
    URem,
    ZeroExt,
    is_bv_value,
    sat,
    simplify,
    unknown,
)

from .domains import (
    BoundarySeed,
    ConversionState,
    LaunchState,
    PathState,
    TensorState,
)
from .ir import (
    Assign,
    Binary,
    BooleanType,
    Call,
    Cast,
    ExpressionStatement,
    Function,
    If,
    IntegerLiteral,
    IRExpression,
    IRStatement,
    Launch,
    Loop,
    MachineIntegerType,
    NullPointerLiteral,
    Opaque,
    Return,
    StringLiteral,
    TensorQuery,
    TensorQueryKind,
    TensorType,
    Unary,
    Variable,
)


@dataclass(frozen=True)
class ExecutionBudget:
    max_paths: int = 32
    max_solver_checks: int = 128
    max_solver_milliseconds: int = 1000
    max_steps: int = 1000
    max_inline_depth: int = 0


@dataclass(frozen=True)
class ExecutionResult:
    paths: tuple[PathState, ...]
    explored_branches: int
    pruned_branches: int
    solver_checks: int
    incomplete_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            'schema_version': 1,
            'summary': {
                'paths': len(self.paths),
                'explored_branches': self.explored_branches,
                'pruned_branches': self.pruned_branches,
                'solver_checks': self.solver_checks,
                'incomplete_reasons': list(self.incomplete_reasons),
            },
            'paths': [_path_to_dict(path) for path in self.paths],
        }


class _EvaluationUnknown(RuntimeError):
    pass


class _BudgetExhausted(RuntimeError):
    pass


def _expression_text(expression: ExprRef) -> str:
    return expression.sexpr()


def _path_to_dict(path: PathState) -> dict[str, object]:
    return {
        'seed': path.seed_name,
        'constraints': [
            _expression_text(constraint) for constraint in path.constraints
        ],
        'returned': path.returned,
        'unknown_reasons': list(path.unknown_reasons),
        'launches': [
            {
                'kernel': launch.kernel,
                'grid': [_expression_text(value) for value in launch.grid],
                'block': [_expression_text(value) for value in launch.block],
                'shared_memory': _expression_text(launch.shared_memory),
                'stream': _expression_text(launch.stream),
                'arguments': [
                    _expression_text(value) for value in launch.arguments
                ],
            }
            for launch in path.launches
        ],
    }


@dataclass
class _Context:
    budget: ExecutionBudget
    solver_checks: int = 0
    steps: int = 0
    explored_branches: int = 0
    pruned_branches: int = 0
    incomplete_reasons: tuple[str, ...] = ()

    def consume_step(self) -> None:
        if self.steps >= self.budget.max_steps:
            raise _BudgetExhausted('执行步数预算耗尽')
        self.steps += 1

    def add_incomplete_reason(self, reason: str) -> None:
        if reason not in self.incomplete_reasons:
            self.incomplete_reasons = (*self.incomplete_reasons, reason)

    def satisfiable(self, constraints: tuple[BoolRef, ...]) -> bool | None:
        if self.solver_checks >= self.budget.max_solver_checks:
            raise _BudgetExhausted('求解器检查预算耗尽')
        self.solver_checks += 1
        solver = Solver()
        solver.set(timeout=self.budget.max_solver_milliseconds)
        solver.add(*constraints)
        result = solver.check()
        if result == sat:
            return True
        if result == unknown:
            return None
        return False


def _machine_literal(value: int, value_type: MachineIntegerType) -> BitVecRef:
    return BitVecVal(value % (1 << value_type.bits), value_type.bits)


def _cast_machine(
    value: ExprRef,
    source_type: object,
    target_type: MachineIntegerType,
) -> BitVecRef:
    if isinstance(value, ArithRef) and not isinstance(value, BitVecRef):
        return Int2BV(value, target_type.bits)
    if not isinstance(value, BitVecRef):
        raise _EvaluationUnknown('机器整数转换的源值不是整数')
    source_bits = value.size()
    if source_bits == target_type.bits:
        return value
    if source_bits > target_type.bits:
        return Extract(target_type.bits - 1, 0, value)
    extension = target_type.bits - source_bits
    if isinstance(source_type, MachineIntegerType) and source_type.signed:
        return SignExt(extension, value)
    return ZeroExt(extension, value)


def _integer_index(value: ExprRef) -> int:
    simplified = simplify(value)
    if not is_bv_value(simplified):
        raise _EvaluationUnknown('Tensor 维度下标不是可确定的整数')
    return simplified.as_long()


def _compare(
    operator: str,
    left: ExprRef,
    right: ExprRef,
    operand_type: object,
) -> BoolRef:
    if operator == '==':
        return left == right
    if operator == '!=':
        return left != right
    unsigned = (
        isinstance(operand_type, MachineIntegerType) and not operand_type.signed
    )
    if operator == '>':
        return UGT(left, right) if unsigned else left > right
    if operator == '>=':
        return UGE(left, right) if unsigned else left >= right
    if operator == '<':
        return ULT(left, right) if unsigned else left < right
    if operator == '<=':
        return ULE(left, right) if unsigned else left <= right
    raise _EvaluationUnknown(f'暂不支持比较运算：{operator}')


def _arithmetic(
    expression: Binary,
    left: ExprRef,
    right: ExprRef,
) -> ExprRef:
    operator = expression.operator
    if operator == '+':
        return left + right
    if operator == '-':
        return left - right
    if operator == '*':
        return left * right
    if operator == '/':
        if (
            isinstance(expression.value_type, MachineIntegerType)
            and not expression.value_type.signed
        ):
            return UDiv(left, right)
        return left / right
    if operator == '%':
        if (
            isinstance(expression.value_type, MachineIntegerType)
            and not expression.value_type.signed
        ):
            return URem(left, right)
        return left % right
    if operator == '>>':
        if (
            isinstance(expression.value_type, MachineIntegerType)
            and not expression.value_type.signed
        ):
            return LShR(left, right)
        return left >> right
    if operator == '<<':
        return left << right
    raise _EvaluationUnknown(f'暂不支持整数运算：{operator}')


def _evaluate(expression: IRExpression | Opaque, state: PathState):
    if isinstance(expression, Opaque):
        raise _EvaluationUnknown(f'{expression.ast_kind}: {expression.reason}')
    if isinstance(expression, Variable):
        try:
            return state.require_value(expression.name)
        except KeyError as error:
            raise _EvaluationUnknown(str(error)) from error
    if isinstance(expression, IntegerLiteral):
        if isinstance(expression.value_type, MachineIntegerType):
            return _machine_literal(expression.value, expression.value_type)
        if isinstance(expression.value_type, BooleanType):
            return BoolVal(bool(expression.value))
        return IntVal(expression.value)
    if isinstance(expression, NullPointerLiteral):
        return IntVal(0)
    if isinstance(expression, StringLiteral):
        raise _EvaluationUnknown('暂不对字符串值求解')
    if isinstance(expression, TensorQuery):
        tensor = _evaluate(expression.tensor, state)
        if not isinstance(tensor, TensorState):
            raise _EvaluationUnknown('Tensor 元数据查询的目标不是 Tensor')
        if expression.query == TensorQueryKind.NUMEL:
            value = tensor.numel
        else:
            if expression.index is None:
                raise _EvaluationUnknown('Tensor 维度查询缺少下标')
            index = _integer_index(_evaluate(expression.index, state))
            if index >= len(tensor.dimensions):
                raise _EvaluationUnknown(
                    f'Tensor 维度下标超出 seed 范围：{index}'
                )
            value = tensor.dimensions[index]
        if isinstance(expression.value_type, MachineIntegerType):
            return _cast_machine(value, None, expression.value_type)
        return value
    if isinstance(expression, Cast):
        value = _evaluate(expression.value, state)
        if not isinstance(value, ExprRef):
            raise _EvaluationUnknown('暂不支持对 Tensor 做整数转换')
        if isinstance(expression.target_type, MachineIntegerType):
            return _cast_machine(
                value,
                expression.value.value_type,
                expression.target_type,
            )
        return value
    if isinstance(expression, Binary):
        left = _evaluate(expression.left, state)
        right = _evaluate(expression.right, state)
        if not isinstance(left, ExprRef) or not isinstance(right, ExprRef):
            raise _EvaluationUnknown('二元运算的操作数不是标量')
        if isinstance(expression.value_type, BooleanType):
            return _compare(
                expression.operator,
                left,
                right,
                expression.left.value_type,
            )
        return _arithmetic(expression, left, right)
    if isinstance(expression, Unary):
        value = _evaluate(expression.value, state)
        if expression.operator == '!' and isinstance(value, BoolRef):
            return Not(value)
        if expression.operator == '+' and isinstance(value, ExprRef):
            return value
        if expression.operator == '-' and isinstance(value, ExprRef):
            return -value
        raise _EvaluationUnknown(f'暂不支持单目运算：{expression.operator}')
    if isinstance(expression, Call):
        if not expression.resolved:
            raise _EvaluationUnknown(
                f'调用 {expression.function} 在模板阶段尚未解析'
            )
        raise _EvaluationUnknown(f'需要内联普通调用：{expression.function}')
    raise _EvaluationUnknown(f'暂不支持表达式：{type(expression).__name__}')


def _collect_conversions(
    expression: IRExpression | Opaque,
    state: PathState,
) -> tuple[ConversionState, ...]:
    if isinstance(expression, Opaque):
        return ()
    conversions = []
    if (
        isinstance(expression, Cast)
        and isinstance(expression.value.value_type, MachineIntegerType)
        and isinstance(expression.target_type, MachineIntegerType)
        and expression.value.value_type.bits > expression.target_type.bits
    ):
        source = _evaluate(expression.value, state)
        result = _evaluate(expression, state)
        if isinstance(source, ExprRef) and isinstance(result, ExprRef):
            conversions.append(
                ConversionState(
                    source=source,
                    result=result,
                    source_bits=expression.value.value_type.bits,
                    source_signed=expression.value.value_type.signed,
                    target_bits=expression.target_type.bits,
                    target_signed=expression.target_type.signed,
                    explicit=expression.explicit,
                    source_file=expression.meta.source.file,
                    source_line=expression.meta.source.line,
                    source_column=expression.meta.source.column,
                )
            )
    children: tuple[IRExpression | Opaque, ...] = ()
    if isinstance(expression, Binary):
        children = (expression.left, expression.right)
    elif isinstance(expression, Cast):
        children = (expression.value,)
    elif isinstance(expression, TensorQuery):
        children = (
            (expression.tensor,)
            if expression.index is None
            else (expression.tensor, expression.index)
        )
    elif isinstance(expression, Call):
        children = expression.arguments
    elif isinstance(expression, Unary):
        children = (expression.value,)
    for child in children:
        conversions.extend(_collect_conversions(child, state))
    return tuple(conversions)


def _launch_expressions(launch: Launch) -> tuple[IRExpression | Opaque, ...]:
    return (
        *launch.grid,
        *launch.block,
        launch.shared_memory,
        launch.stream,
        *launch.arguments,
    )


def _launch_state(launch: Launch, state: PathState) -> LaunchState:
    grid = tuple(_evaluate(value, state) for value in launch.grid)
    block = tuple(_evaluate(value, state) for value in launch.block)
    shared_memory = _evaluate(launch.shared_memory, state)
    stream = _evaluate(launch.stream, state)
    arguments = tuple(_evaluate(value, state) for value in launch.arguments)
    values = (*grid, *block, shared_memory, stream, *arguments)
    if not all(isinstance(value, ExprRef) for value in values):
        raise _EvaluationUnknown('CUDA launch 参数中包含非标量值')
    return LaunchState(
        kernel=launch.kernel,
        grid=grid,
        block=block,
        shared_memory=shared_memory,
        stream=stream,
        arguments=arguments,
    )


def _execute_statements(
    statements: tuple[IRStatement, ...],
    states: tuple[PathState, ...],
    context: _Context,
) -> tuple[PathState, ...]:
    current = states
    for statement in statements:
        next_states = []
        for state in current:
            if state.halted:
                next_states.append(state)
                continue
            try:
                context.consume_step()
                next_states.extend(
                    _execute_statement(statement, state, context)
                )
            except _BudgetExhausted as error:
                next_states.append(state.with_unknown(str(error)))
        if len(next_states) > context.budget.max_paths:
            context.add_incomplete_reason('路径数量预算耗尽')
            next_states = next_states[: context.budget.max_paths]
        current = tuple(next_states)
    return current


def _execute_statement(
    statement: IRStatement,
    state: PathState,
    context: _Context,
) -> tuple[PathState, ...]:
    try:
        if isinstance(statement, Assign):
            state = state.with_conversions(
                _collect_conversions(statement.value, state)
            )
            value = _evaluate(statement.value, state)
            return (state.with_value(statement.target.name, value),)
        if isinstance(statement, Return):
            if statement.value is not None:
                state = state.with_conversions(
                    _collect_conversions(statement.value, state)
                )
                _evaluate(statement.value, state)
            return (state.with_return(),)
        if isinstance(statement, Launch):
            for expression in _launch_expressions(statement):
                state = state.with_conversions(
                    _collect_conversions(expression, state)
                )
            return (state.with_launch(_launch_state(statement, state)),)
        if isinstance(statement, Opaque):
            return (
                state.with_unknown(f'{statement.ast_kind}: {statement.reason}'),
            )
        if isinstance(statement, ExpressionStatement):
            if (
                isinstance(statement.value, Call)
                and statement.value.resolved
                and context.budget.max_inline_depth <= 0
            ):
                return (
                    state.with_unknown(
                        f'函数内联预算耗尽：{statement.value.function}'
                    ),
                )
            state = state.with_conversions(
                _collect_conversions(statement.value, state)
            )
            _evaluate(statement.value, state)
            return (state,)
        if isinstance(statement, If):
            state = state.with_conversions(
                _collect_conversions(statement.condition, state)
            )
            condition = _evaluate(statement.condition, state)
            if not isinstance(condition, BoolRef):
                raise _EvaluationUnknown('if 条件不是布尔表达式')
            branches = []
            for branch_condition, body in (
                (condition, statement.then_body),
                (Not(condition), statement.else_body),
            ):
                context.explored_branches += 1
                candidate = state.with_constraint(branch_condition)
                satisfiable = context.satisfiable(candidate.constraints)
                if satisfiable is False:
                    context.pruned_branches += 1
                    continue
                if satisfiable is None:
                    branches.append(
                        candidate.with_unknown('求解器无法判断分支是否可满足')
                    )
                    continue
                branches.extend(
                    _execute_statements(body, (candidate,), context)
                )
            return tuple(branches)
        if isinstance(statement, Loop):
            return (state.with_unknown(f'{statement.kind} 循环尚未展开执行'),)
    except _EvaluationUnknown as error:
        return (state.with_unknown(str(error)),)
    raise _EvaluationUnknown(f'暂不支持语句：{type(statement).__name__}')


def execute_function(
    function: Function,
    seeds: tuple[BoundarySeed, ...],
    *,
    budget: ExecutionBudget | None = None,
) -> ExecutionResult:
    context = _Context(budget or ExecutionBudget())
    paths = []
    tensor_parameters = tuple(
        parameter.name
        for parameter in function.parameters
        if isinstance(parameter.value_type, TensorType)
    )
    for seed in seeds:
        state = PathState.from_seed(seed)
        missing = tuple(
            parameter
            for parameter in tensor_parameters
            if all(tensor.parameter != parameter for tensor in state.tensors)
        )
        if missing:
            paths.append(
                state.with_unknown(
                    f'边界 seed 缺少 Tensor 参数：{", ".join(missing)}'
                )
            )
            continue
        paths.extend(_execute_statements(function.body, (state,), context))
    if len(paths) > context.budget.max_paths:
        context.add_incomplete_reason('路径数量预算耗尽')
        paths = paths[: context.budget.max_paths]
    return ExecutionResult(
        paths=tuple(paths),
        explored_branches=context.explored_branches,
        pruned_branches=context.pruned_branches,
        solver_checks=context.solver_checks,
        incomplete_reasons=context.incomplete_reasons,
    )
