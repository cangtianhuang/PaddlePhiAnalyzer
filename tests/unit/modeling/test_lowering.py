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

import os
import shutil
from pathlib import Path

from paddle_phi_analyzer.frontend.clang_ast import AstUnit, ClangAstFrontend
from paddle_phi_analyzer.frontend.compile_db import NormalizedCommand
from paddle_phi_analyzer.modeling.ir import (
    Assign,
    Binary,
    BooleanType,
    Call,
    Cast,
    ExpressionStatement,
    If,
    IntegerLiteral,
    Launch,
    Loop,
    MachineIntegerType,
    NullPointerLiteral,
    Opaque,
    Return,
    TensorQuery,
    TensorQueryKind,
    TensorType,
    Unary,
    Variable,
)
from paddle_phi_analyzer.modeling.lowering import (
    lower_ast_function,
    lower_function,
)

CLANG = Path(
    os.environ.get('PADDLE_PHI_CLANG') or shutil.which('clang++') or 'clang++'
)
FIXTURE = Path('tests/fixtures/boundary_lowering.cu').resolve()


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


def lower_fixture(tmp_path):
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    unit = frontend.parse(syntax_command(), filter_name='BoundaryKernel')
    return lower_function(unit, 'BoundaryKernel')


def lower_template_fixture(tmp_path):
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    unit = frontend.parse(
        syntax_command(),
        filter_name='DependentCallFixture',
    )
    return lower_function(unit, 'DependentCallFixture')


def test_lowering_preserves_tensor_queries_integer_widths_and_casts(tmp_path):
    result = lower_fixture(tmp_path)
    function = result.function

    assert function.name == 'BoundaryKernel'
    assert len(function.parameters) == 1
    assert function.parameters[0].name == 'input'
    assert function.parameters[0].value_type == TensorType()

    count_assignment = function.body[0]
    assert isinstance(count_assignment, Assign)
    assert count_assignment.target == Variable(
        'count',
        MachineIntegerType(bits=64, signed=True),
        count_assignment.target.meta,
    )
    assert isinstance(count_assignment.value, TensorQuery)
    assert count_assignment.value.query == TensorQueryKind.NUMEL

    blocks_assignment = function.body[2]
    assert isinstance(blocks_assignment, Assign)
    assert blocks_assignment.target.value_type == MachineIntegerType(
        bits=32,
        signed=True,
    )
    assert isinstance(blocks_assignment.value, Cast)
    assert blocks_assignment.value.explicit is True
    assert blocks_assignment.value.target_type == MachineIntegerType(32, True)
    implicit_narrowing = blocks_assignment.value.value
    assert isinstance(implicit_narrowing, Cast)
    assert implicit_narrowing.explicit is False
    assert implicit_narrowing.cast_kind == 'IntegralCast'
    assert implicit_narrowing.target_type == MachineIntegerType(32, True)
    assert isinstance(implicit_narrowing.value, Binary)
    assert implicit_narrowing.value.operator == '/'
    assert implicit_narrowing.value.value_type == MachineIntegerType(64, True)


def test_lowering_preserves_zero_guard_launch_and_source_locations(tmp_path):
    result = lower_fixture(tmp_path)
    function = result.function

    zero_guard = function.body[1]
    assert isinstance(zero_guard, If)
    assert isinstance(zero_guard.condition, Binary)
    assert zero_guard.condition.operator == '=='
    assert any(
        isinstance(statement, Return) for statement in zero_guard.then_body
    )

    launch_guard = function.body[3]
    assert isinstance(launch_guard, If)
    dim_query = launch_guard.condition.left
    assert isinstance(dim_query, TensorQuery)
    assert dim_query.query == TensorQueryKind.DIM
    assert len(launch_guard.then_body) == 1
    launch = launch_guard.then_body[0]
    assert isinstance(launch, Launch)
    assert launch.kernel == 'DeviceKernel'
    assert isinstance(launch.grid[0], Cast)
    assert launch.grid[0].target_type == MachineIntegerType(32, False)
    grid_value = launch.grid[0].value
    while isinstance(grid_value, Cast):
        grid_value = grid_value.value
    assert isinstance(grid_value, Variable)
    assert grid_value.name == 'blocks'
    assert launch.arguments
    assert isinstance(launch.shared_memory, Cast)
    assert launch.shared_memory.target_type == MachineIntegerType(64, False)
    assert isinstance(launch.stream, Cast)
    assert isinstance(launch.stream.value, NullPointerLiteral)

    for node in (
        function,
        zero_guard,
        zero_guard.condition,
        launch_guard,
        launch,
    ):
        assert node.meta.source.file.endswith('boundary_lowering.cu')
        assert node.meta.source.line is not None
        assert node.meta.source.column is not None


def test_lowering_preserves_loop_and_accounts_for_its_body(tmp_path):
    result = lower_fixture(tmp_path)

    loop = result.function.body[4]
    assert isinstance(loop, Loop)
    assert loop.kind == 'while'
    assert isinstance(loop.condition, Binary)
    assert len(loop.body) == 1
    assert isinstance(loop.body[0], Opaque)
    assert loop.body[0].ast_kind == 'BreakStmt'
    assert result.opaque_reasons == ('BreakStmt: 暂不支持该语句',)
    assert result.opaque_ast_kinds == ('BreakStmt',)
    assert result.skipped_ast_kinds == ()
    assert result.unaccounted_ast_kinds == ()
    assert sum(result.ast_kind_counts.values()) == (
        sum(result.lowered_ast_kind_counts.values())
        + sum(result.opaque_ast_kind_counts.values())
        + sum(result.skipped_ast_kind_counts.values())
    )
    assert result.ast_kind_counts['WhileStmt'] == 1
    assert 'CUDAKernelCallExpr' in result.lowered_ast_kinds


def test_lowering_preserves_for_initialization_and_updates(tmp_path):
    result = lower_fixture(tmp_path)

    loop = result.function.body[7]
    assert isinstance(loop, Loop)
    assert loop.kind == 'for'
    assert len(loop.initialization) == 1
    assert isinstance(loop.initialization[0], Assign)
    assert loop.initialization[0].target.name == 'index'
    assert len(loop.updates) == 1
    assert isinstance(loop.updates[0], Unary)
    assert loop.updates[0].operator == '++'


def test_lowering_accepts_boolean_ast_values(tmp_path):
    result = lower_fixture(tmp_path)

    assignment = result.function.body[5]
    assert isinstance(assignment, Assign)
    assert isinstance(assignment.value, IntegerLiteral)
    assert assignment.value.value == 1
    assert assignment.value.value_type == BooleanType()


def test_lowering_accounts_for_statement_expressions(tmp_path):
    result = lower_fixture(tmp_path)

    assignment = result.function.body[6]
    assert isinstance(assignment, Assign)
    value = assignment.value
    while isinstance(value, Cast):
        value = value.value
    assert isinstance(value, Variable)
    assert value.name == 'local'
    assert 'StmtExpr' in result.lowered_ast_kinds
    assert result.unaccounted_ast_kinds == ()


def test_lowering_preserves_named_but_unresolved_template_call(tmp_path):
    result = lower_template_fixture(tmp_path)

    statement = result.function.body[0]
    assert isinstance(statement.value, Call)
    assert statement.value.function == 'DependentBoundaryCall'
    assert statement.value.resolved is False
    assert 'UnresolvedLookupExpr' in result.lowered_ast_kinds
    assert result.opaque_ast_kinds == ()


def test_lowering_keeps_qualified_names_for_resolved_namespace_calls(tmp_path):
    source = tmp_path / 'qualified_call.cc'
    unit = AstUnit.from_dict(
        {
            'source': str(source),
            'command': ['clang++', 'qualified_call.cc'],
            'root': {
                'kind': 'TranslationUnitDecl',
                'inner': [
                    {
                        'kind': 'NamespaceDecl',
                        'name': 'library',
                        'inner': [
                            {
                                'kind': 'CXXRecordDecl',
                                'name': 'Owner',
                                'inner': [
                                    {
                                        'kind': 'CXXMethodDecl',
                                        'name': 'resize',
                                        'id': 'resize',
                                        'type': {'qualType': 'void ()'},
                                    }
                                ],
                            }
                        ],
                    },
                    {
                        'kind': 'FunctionDecl',
                        'name': 'Kernel',
                        'inner': [
                            {
                                'kind': 'CompoundStmt',
                                'inner': [
                                    {
                                        'kind': 'CXXMemberCallExpr',
                                        'inner': [
                                            {
                                                'kind': 'MemberExpr',
                                                'name': 'resize',
                                                'referencedMemberDecl': 'resize',
                                                'inner': [
                                                    {
                                                        'kind': 'DeclRefExpr',
                                                        'type': {
                                                            'qualType': (
                                                                'library::Owner &'
                                                            )
                                                        },
                                                    }
                                                ],
                                            }
                                        ],
                                    }
                                ],
                            }
                        ],
                    },
                ],
            },
        },
        project_root=tmp_path,
    )
    function = unit.require_function('Kernel')
    result = lower_ast_function(unit, function)
    statement = result.function.body[0]
    assert isinstance(statement, ExpressionStatement)
    assert isinstance(statement.value, Call)
    assert statement.value.function == 'library::Owner::resize'
    assert statement.value.resolved is True


def test_lowering_records_plain_reason_for_intentional_type_skip(tmp_path):
    result = lower_template_fixture(tmp_path)

    assert result.skipped_ast_kinds == (
        'TemplateArgument',
        'TemplateTypeParmType',
    )
    assert result.skipped_reasons == (
        'TemplateArgument: 这是模板类型说明，不会在运行时执行，因此只记录、不生成 IR',
        'TemplateTypeParmType: 这是模板类型说明，不会在运行时执行，因此只记录、不生成 IR',
    )


def test_lowering_accounts_for_every_ast_node_exactly_once(tmp_path):
    result = lower_template_fixture(tmp_path)

    assert result.unaccounted_ast_kinds == ()
    assert sum(result.ast_kind_counts.values()) == (
        sum(result.lowered_ast_kind_counts.values())
        + sum(result.opaque_ast_kind_counts.values())
        + sum(result.skipped_ast_kind_counts.values())
    )
