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
import os
import shutil
from pathlib import Path

from z3 import Int, Solver, sat, unsat

from tools.phi_boundary_analyzer.clang_ast import ClangAstFrontend
from tools.phi_boundary_analyzer.compile_db import NormalizedCommand
from tools.phi_boundary_analyzer.domains import (
    INT32_MAX,
    UINT32_MAX,
    BoundarySeed,
    PathState,
    TensorState,
    make_boundary_seeds,
    wrap_machine_integer,
)
from tools.phi_boundary_analyzer.executor import (
    ExecutionBudget,
    execute_function,
)
from tools.phi_boundary_analyzer.ir import (
    Call,
    ExpressionStatement,
    Function,
    MachineIntegerType,
    NodeMeta,
    SourceRef,
    TensorType,
    Variable,
    VoidType,
)
from tools.phi_boundary_analyzer.lowering import lower_function

CLANG = Path(
    os.environ.get('PADDLE_PHI_CLANG') or shutil.which('clang++') or 'clang++'
)
FIXTURE = Path(
    'test/tools/phi_boundary_analyzer/fixtures/boundary_lowering.cu'
).resolve()


def syntax_command() -> NormalizedCommand:
    return NormalizedCommand(
        directory=FIXTURE.parent,
        source=FIXTURE,
        arguments=(
            str(CLANG),
            '-x',
            'cuda',
            '--cuda-host-only',
            '-nocudainc',
            '-nocudalib',
            '-DPHI_BOUNDARY_STANDALONE_CUDA',
            '-std=c++17',
            '-fsyntax-only',
            '-Xclang',
            '-ast-dump=json',
            str(FIXTURE),
        ),
        diagnostics=(),
        profile_id='standalone-cuda-fixture',
        profile_fingerprint='standalone-cuda-fixture-v1',
    )


def lower_fixture(tmp_path) -> Function:
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    unit = frontend.parse(syntax_command(), filter_name='BoundaryKernel')
    return lower_function(unit, 'BoundaryKernel').function


def meta(clang_type: str = 'void') -> NodeMeta:
    return NodeMeta(SourceRef('fixture.cu', 1, 1), clang_type)


def call_function(*, resolved: bool) -> Function:
    parameter = Variable('input', TensorType(), meta('const TensorMeta &'))
    call = Call(
        function='helper',
        arguments=(parameter,),
        value_type=VoidType(),
        meta=meta(),
        resolved=resolved,
    )
    return Function(
        name='CallFixture',
        parameters=(parameter,),
        body=(ExpressionStatement(call, meta()),),
        return_type=VoidType(),
        meta=meta('void (const TensorMeta &)'),
    )


def test_machine_integer_cast_wraps_at_signed_and_unsigned_int32_bounds():
    int32 = MachineIntegerType(bits=32, signed=True)
    uint32 = MachineIntegerType(bits=32, signed=False)

    assert wrap_machine_integer(INT32_MAX + 1, int32) == -(1 << 31)
    assert wrap_machine_integer(-1, uint32) == UINT32_MAX


def test_boundary_seeds_pin_zero_size_and_first_large_tensor_value():
    zero_size, large_tensor = make_boundary_seeds(('input',), rank=1)
    zero_tensor = zero_size.require_tensor('input')
    large_tensor_state = large_tensor.require_tensor('input')

    assert zero_size.name == 'zero-size'
    assert large_tensor.name == 'int32-overflow'

    zero_solver = Solver()
    zero_solver.add(*zero_size.assumptions, zero_tensor.numel != 0)
    assert zero_solver.check() == unsat

    large_solver = Solver()
    large_solver.add(
        *large_tensor.assumptions,
        large_tensor_state.numel != INT32_MAX + 1,
    )
    assert large_solver.check() == unsat


def test_path_state_starts_with_seed_tensors_and_assumptions():
    zero_size, _ = make_boundary_seeds(('input',), rank=2)

    state = PathState.from_seed(zero_size)

    assert state.seed_name == 'zero-size'
    assert state.require_tensor('input').dimensions == (
        zero_size.require_tensor('input').dimensions
    )
    assert state.constraints == zero_size.assumptions
    assert state.unknown_reasons == ()


def test_executor_zero_size_path_returns_before_launch(tmp_path):
    function = lower_fixture(tmp_path)
    zero_size, _ = make_boundary_seeds(('input',), rank=1)

    result = execute_function(function, (zero_size,))

    assert len(result.paths) == 1
    path = result.paths[0]
    assert path.returned is True
    assert path.launches == ()
    assert path.unknown_reasons == ()
    assert result.pruned_branches == 1


def test_executor_large_tensor_reaches_launch_then_records_opaque(tmp_path):
    function = lower_fixture(tmp_path)
    _, large_tensor = make_boundary_seeds(('input',), rank=1)

    result = execute_function(function, (large_tensor,))

    assert len(result.paths) == 1
    path = result.paths[0]
    assert len(path.launches) == 1
    assert path.launches[0].kernel == 'DeviceKernel'
    assert path.unknown_reasons == ('while 循环尚未展开执行',)
    assert result.pruned_branches == 2

    solver = Solver()
    solver.add(*path.constraints)
    assert solver.check() == sat
    grid = solver.model().eval(path.launches[0].grid[0], model_completion=True)
    assert grid.as_long() == 8_388_608


def test_execution_result_has_deterministic_json_data(tmp_path):
    function = lower_fixture(tmp_path)
    zero_size, large_tensor = make_boundary_seeds(('input',), rank=1)

    result = execute_function(function, (zero_size, large_tensor))
    payload = result.to_dict()

    assert payload['schema_version'] == 1
    assert payload['summary']['paths'] == 2
    assert payload['paths'][0]['seed'] == 'zero-size'
    assert payload['paths'][1]['launches'][0]['kernel'] == 'DeviceKernel'
    assert payload['paths'][1]['unknown_reasons'] == ['while 循环尚未展开执行']
    assert json.loads(json.dumps(payload, ensure_ascii=False)) == payload


def test_executor_marks_unresolved_call_unknown():
    zero_size, _ = make_boundary_seeds(('input',), rank=1)

    result = execute_function(call_function(resolved=False), (zero_size,))

    assert result.paths[0].unknown_reasons == (
        '调用 helper 在模板阶段尚未解析',
    )


def test_executor_records_solver_budget_exhaustion(tmp_path):
    function = lower_fixture(tmp_path)
    zero_size, _ = make_boundary_seeds(('input',), rank=1)

    result = execute_function(
        function,
        (zero_size,),
        budget=ExecutionBudget(max_solver_checks=0),
    )

    assert result.paths[0].unknown_reasons == ('求解器检查预算耗尽',)


def test_executor_records_path_budget_exhaustion(tmp_path):
    function = lower_fixture(tmp_path)
    numel = Int('symbolic.input.numel')
    dimension = Int('symbolic.input.dim0')
    symbolic = BoundarySeed(
        name='symbolic',
        tensors=(TensorState('input', numel, (dimension,)),),
        assumptions=(numel >= 0, dimension >= 0),
    )

    result = execute_function(
        function,
        (symbolic,),
        budget=ExecutionBudget(max_paths=1),
    )

    assert result.incomplete_reasons == ('路径数量预算耗尽',)
    assert len(result.paths) == 1


def test_executor_records_inline_budget_exhaustion():
    zero_size, _ = make_boundary_seeds(('input',), rank=1)

    result = execute_function(
        call_function(resolved=True),
        (zero_size,),
        budget=ExecutionBudget(max_inline_depth=0),
    )

    assert result.paths[0].unknown_reasons == ('函数内联预算耗尽：helper',)
