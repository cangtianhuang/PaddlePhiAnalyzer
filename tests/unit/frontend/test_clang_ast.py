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
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from paddle_phi_analyzer.frontend.clang_ast import (
    AstParseError,
    AstUnit,
    ClangAstFrontend,
    FunctionResolutionError,
    clang_subprocess_environment,
)
from paddle_phi_analyzer.frontend.compile_db import NormalizedCommand
from paddle_phi_analyzer.frontend.recipe import (
    ParseRecipe,
    command_fingerprint,
)

CLANG = Path(
    os.environ.get('PADDLE_PHI_CLANG') or shutil.which('clang++') or 'clang++'
)
CUDA_PATH = Path('/usr/local/cuda')
FIXTURE = Path('tests/fixtures/safe_zero_size.cu').resolve()
CUDA_KERNEL_FIXTURE = Path('tests/fixtures/cuda_device_kernel.cu').resolve()


def source_line(path: Path, text: str) -> int:
    return next(
        line_number
        for line_number, line in enumerate(
            path.read_text(encoding='utf-8').splitlines(),
            start=1,
        )
        if text in line
    )


def cxx_syntax_command(source: Path) -> NormalizedCommand:
    return NormalizedCommand(
        directory=source.parent,
        source=source,
        arguments=(
            str(CLANG),
            '-x',
            'c++',
            '-std=c++17',
            '-fsyntax-only',
            '-Xclang',
            '-ast-dump=json',
            str(source),
        ),
        diagnostics=(),
        profile_id='profile-v1',
        profile_fingerprint='profile-sha256',
    )


def syntax_command(source: Path) -> NormalizedCommand:
    return NormalizedCommand(
        directory=source.parent,
        source=source,
        arguments=(
            str(CLANG),
            '-x',
            'cuda',
            '--cuda-host-only',
            '-nocudainc',
            '-nocudalib',
            f'-I{CUDA_PATH / "include"}',
            '-std=c++17',
            '-fsyntax-only',
            '-Xclang',
            '-ast-dump=json',
            str(source),
        ),
        diagnostics=(),
        profile_id='profile-v1',
        profile_fingerprint='profile-sha256',
    )


def parse_recipe(source: Path, entry: str) -> ParseRecipe:
    command = syntax_command(source)
    return ParseRecipe(
        source=source,
        source_sha256='source-sha256',
        entry=entry,
        original_source_root=source.parent,
        source_root=source.parent,
        source_commit='source-commit',
        build_dir=source.parent,
        build_commit=None,
        build_ninja_sha256='build-ninja-sha256',
        compdb_fingerprint='compdb-sha256',
        compdb_origin='compile_commands.json',
        raw_command_sha256='raw-command-sha256',
        normalized_command_sha256=command_fingerprint(command),
        profile_id='profile-v1',
        profile_manifest=source.parent / 'profile.json',
        profile_fingerprint='profile-sha256',
        clang_version='Ubuntu clang version 20.1.2',
        environment=tuple(
            sorted(
                clang_subprocess_environment(
                    include_runtime_library_path='.workspace/toolchain'
                    in str(CLANG)
                ).items()
            )
        ),
        provenance='unverified',
        provenance_issues=('build 元数据没有可验证的生成 commit',),
    )


def test_ast_frontend_finds_function_cast_and_call(tmp_path):
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')

    unit = frontend.parse(syntax_command(FIXTURE))

    function = unit.require_function('SafeKernel')
    assert function.kind == 'FunctionDecl'
    assert function.find_all('CXXStaticCastExpr')
    assert function.find_all('CallExpr')
    assert unit.from_cache is False


def test_ast_unit_roundtrip_preserves_reference_identity(tmp_path):
    unit = AstUnit.from_dict(
        {
            'source': 'kernel.cc',
            'command': ['clang++'],
            'root': {
                'kind': 'TranslationUnitDecl',
                'inner': [
                    {
                        'kind': 'CXXRecordDecl',
                        'name': 'Owner',
                        'inner': [
                            {
                                'kind': 'CXXMethodDecl',
                                'name': 'size',
                                'id': 'member',
                                'mangledName': '_ZNK5Owner4sizeEv',
                                'type': {'qualType': 'int () const'},
                            }
                        ],
                    },
                    {
                        'kind': 'FunctionDecl',
                        'name': 'target',
                        'inner': [
                            {
                                'kind': 'CXXMemberCallExpr',
                                'inner': [
                                    {
                                        'kind': 'MemberExpr',
                                        'name': 'size',
                                        'referencedMemberDecl': 'member',
                                        'inner': [
                                            {
                                                'kind': 'DeclRefExpr',
                                                'type': {'qualType': 'Owner'},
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

    restored = AstUnit.from_dict(unit.to_dict(), project_root=tmp_path)
    member = restored.root.find_all('MemberExpr')[0]
    assert member.referenced_member_decl_id == 'member'
    assert restored.qualified_member_name(member) == 'Owner::size'


def test_ast_unit_resolves_explicit_constructor_namespace_from_filtered_ast(
    tmp_path,
):
    source = tmp_path / 'fixture.cc'
    unit = AstUnit.from_dict(
        {
            'source': str(source),
            'command': ['clang++'],
            'root': {
                'kind': 'TranslationUnitDecl',
                'inner': [
                    {
                        'kind': 'CXXRecordDecl',
                        'name': 'Functor',
                        'inner': [
                            {
                                'kind': 'CXXRecordDecl',
                                'name': 'Functor',
                                'inner': [
                                    {
                                        'kind': 'CXXConstructorDecl',
                                        'name': 'Functor',
                                        'type': {
                                            'qualType': 'void () noexcept'
                                        },
                                        'isImplicit': True,
                                        'explicitlyDefaulted': 'default',
                                    }
                                ],
                            }
                        ],
                    }
                ],
            },
        },
        project_root=tmp_path,
    )
    constructor = unit.resolve_function(
        'sample::Functor', expected_type='void () noexcept'
    )
    assert constructor.kind == 'CXXConstructorDecl'


def test_ast_unit_resolves_call_targets_and_relative_locations(tmp_path):
    source = tmp_path / 'kernel.cu'
    unit = AstUnit.from_dict(
        {
            'source': 'kernel.cu',
            'command': ['clang++', 'kernel.cu'],
            'root': {
                'kind': 'TranslationUnitDecl',
                'inner': [
                    {
                        'kind': 'FunctionDecl',
                        'name': 'Kernel',
                        'loc': {
                            'file': str(source),
                            'line': 1,
                            'col': 1,
                        },
                        'inner': [
                            {
                                'kind': 'CompoundStmt',
                                'inner': [
                                    {
                                        'kind': 'CXXConstructExpr',
                                        'type': {'qualType': 'sample::Functor'},
                                        'loc': {
                                            'file': str(source),
                                            'line': 2,
                                            'col': 5,
                                        },
                                    },
                                    {
                                        'kind': 'CXXMemberCallExpr',
                                        'inner': [
                                            {
                                                'kind': 'MemberExpr',
                                                'name': 'size',
                                                'referencedMemberDecl': (
                                                    'member'
                                                ),
                                                'inner': [
                                                    {
                                                        'kind': 'DeclRefExpr',
                                                        'type': {
                                                            'qualType': (
                                                                'const Owner &'
                                                            )
                                                        },
                                                    }
                                                ],
                                            }
                                        ],
                                    },
                                    {
                                        'kind': 'CallExpr',
                                        'inner': [
                                            {
                                                'kind': 'UnresolvedLookupExpr',
                                                'name': 'missing',
                                            }
                                        ],
                                    },
                                ],
                            }
                        ],
                    }
                ],
            },
        },
        project_root=tmp_path,
    )
    construct, member_call, unresolved = (
        node
        for node in unit.root.walk()
        if node.kind
        in {
            'CXXConstructExpr',
            'CXXMemberCallExpr',
            'CallExpr',
        }
    )

    construct_target, construct_resolved, _ = unit.call_target(construct)
    member_target, member_resolved, _ = unit.call_target(member_call)
    unresolved_target, unresolved_resolved, _ = unit.call_target(unresolved)

    assert construct_target == 'construct:sample::Functor'
    assert construct_resolved is True
    assert member_target == 'Owner::size'
    assert member_resolved is True
    assert unresolved_target == 'missing'
    assert unresolved_resolved is False
    assert unit.source_location(construct, project_root=tmp_path) == {
        'path': 'kernel.cu',
        'line': 2,
        'column': 5,
    }


def test_ast_unit_qualifies_resolved_namespace_call_targets(tmp_path):
    source = tmp_path / 'kernel.cc'
    unit = AstUnit.from_dict(
        {
            'source': str(source),
            'command': ['clang++', 'kernel.cc'],
            'root': {
                'kind': 'TranslationUnitDecl',
                'inner': [
                    {
                        'kind': 'NamespaceDecl',
                        'name': 'library',
                        'inner': [
                            {
                                'kind': 'FunctionDecl',
                                'name': 'unique_helper',
                                'id': 'helper',
                                'type': {'qualType': 'void ()'},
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
                                        'kind': 'CallExpr',
                                        'inner': [
                                            {
                                                'kind': 'DeclRefExpr',
                                                'name': 'unique_helper',
                                                'referencedDecl': {
                                                    'kind': 'FunctionDecl',
                                                    'name': 'unique_helper',
                                                    'id': 'helper',
                                                },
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
    call = next(node for node in unit.root.walk() if node.kind == 'CallExpr')

    target, resolved, _signature = unit.call_target(call)

    assert target == 'library::unique_helper'
    assert resolved is True


def test_ast_unit_rebases_relative_source_locations(tmp_path):
    unit = AstUnit.from_dict(
        {
            'source': '.workspace/paddle/paddle/kernel.cu',
            'command': ['clang++', 'kernel.cu'],
            'root': {
                'kind': 'TranslationUnitDecl',
                'inner': [
                    {
                        'kind': 'FunctionDecl',
                        'name': 'Kernel',
                        'loc': {
                            'file': '.workspace/paddle/paddle/kernel.cu',
                            'line': 3,
                            'col': 1,
                        },
                        'inner': [],
                    }
                ],
            },
        },
        project_root=tmp_path,
    )

    assert (
        unit.source
        == (tmp_path / '.workspace/paddle/paddle/kernel.cu').resolve()
    )
    assert unit.root.children[0].location is not None
    assert unit.root.children[0].location.file == str(unit.source)


def test_ast_frontend_preserves_lowering_fields_and_range_location(tmp_path):
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')

    unit = frontend.parse(syntax_command(FIXTURE), filter_name='SafeKernel')
    function = unit.require_function('SafeKernel')
    equality = next(
        node
        for node in function.find_all('BinaryOperator')
        if node.opcode == '=='
    )
    literal = equality.find_all('IntegerLiteral')[0]
    cast = function.find_all('CXXStaticCastExpr')[0]
    grid_reference = next(
        node
        for node in function.find_all('DeclRefExpr')
        if node.referenced_name == 'grid'
    )

    assert equality.type_name == 'bool'
    assert equality.location is not None
    assert equality.location.line == source_line(FIXTURE, 'x.numel() == 0')
    assert literal.value == '0'
    assert cast.cast_kind == 'NoOp'
    assert grid_reference.referenced_kind == 'VarDecl'


def test_ast_frontend_uses_content_addressed_cache(tmp_path):
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    command = syntax_command(FIXTURE)

    first = frontend.parse(command)
    second = frontend.parse(command)

    assert first.from_cache is False
    assert second.from_cache is True
    assert len(list((tmp_path / 'cache').glob('*.json'))) == 1


def test_ast_cache_separates_header_profile_fingerprints(tmp_path):
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    first_profile = replace(
        syntax_command(FIXTURE),
        profile_id='profile-a',
        profile_fingerprint='sha256-a',
    )
    second_profile = replace(
        syntax_command(FIXTURE),
        profile_id='profile-b',
        profile_fingerprint='sha256-b',
    )

    frontend.parse(first_profile)
    frontend.parse(second_profile)

    assert len(list((tmp_path / 'cache').glob('*.json'))) == 2


def test_ast_cache_separates_parse_recipe_fingerprints(tmp_path):
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    command = syntax_command(FIXTURE)

    frontend.parse(
        command,
        recipe=parse_recipe(FIXTURE, 'SafeKernel'),
    )
    frontend.parse(
        command,
        recipe=parse_recipe(FIXTURE, 'OtherKernel'),
    )

    assert len(list((tmp_path / 'cache').glob('*.json'))) == 2


def test_ast_frontend_rejects_recipe_for_different_environment(tmp_path):
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    command = syntax_command(FIXTURE)
    recipe = replace(
        parse_recipe(FIXTURE, 'SafeKernel'),
        environment=(('LANG', 'different'),),
    )

    with pytest.raises(ValueError, match='子进程环境'):
        frontend.parse(command, recipe=recipe)


def test_ast_frontend_filters_dump_to_named_function(tmp_path):
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')

    unit = frontend.parse(syntax_command(FIXTURE), filter_name='SafeKernel')

    assert unit.require_function('SafeKernel').name == 'SafeKernel'
    assert len(unit.root.walk()) < 100


def test_ast_unit_accepts_qualified_entry_after_filtered_dump(tmp_path):
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')

    unit = frontend.parse(syntax_command(FIXTURE), filter_name='SafeKernel')

    assert unit.require_function('phi::SafeKernel').name == 'SafeKernel'


def test_ast_unit_resolves_record_owner_after_namespace_is_filtered(tmp_path):
    unit = AstUnit.from_dict(
        {
            'source': 'tensor.cc',
            'command': ['clang++'],
            'root': {
                'kind': 'TranslationUnitDecl',
                'inner': [
                    {
                        'kind': 'CXXMethodDecl',
                        'name': 'dims',
                        'owner_name': 'DenseTensor',
                        'type': {'qualType': 'const DDim &() const noexcept'},
                        'inner': [{'kind': 'CompoundStmt', 'inner': []}],
                    }
                ],
            },
        },
        project_root=tmp_path,
    )

    selected = unit.resolve_function(
        'phi::DenseTensor::dims',
        expected_type='const DDim& () const noexcept',
    )

    assert selected.name == 'dims'


def test_ast_frontend_keeps_multiple_filtered_overloads(tmp_path):
    source = tmp_path / 'overloads.cu'
    source.write_text(
        'void Overload(int) {}\nvoid Overload(float) {}\n',
        encoding='utf-8',
    )
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')

    unit = frontend.parse(
        syntax_command(source),
        filter_name='Overload',
    )

    assert len(unit.find_functions('Overload')) == 2
    assert unit.root.kind == 'TranslationUnitDecl'


def test_ast_frontend_requires_signature_to_resolve_overload(tmp_path):
    source = tmp_path / 'overloads.cu'
    source.write_text(
        'void Overload(int) {}\nvoid Overload(float) {}\n',
        encoding='utf-8',
    )
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    unit = frontend.parse(syntax_command(source), filter_name='Overload')

    with pytest.raises(FunctionResolutionError, match='无法唯一解析'):
        unit.resolve_function('Overload')

    selected = unit.resolve_function('Overload', expected_type='void (int)')
    assert selected.type_name == 'void (int)'


def test_ast_unit_resolve_collapses_semantic_duplicate_definitions(tmp_path):
    def function(line: int, body_name: str) -> dict[str, object]:
        return {
            'kind': 'FunctionDecl',
            'name': 'Kernel',
            'type': {'qualType': 'void (int)'},
            'loc': {'file': 'kernel.cu', 'line': line, 'col': 1},
            'inner': [
                {
                    'kind': 'CompoundStmt',
                    'loc': {'file': 'kernel.cu', 'line': line, 'col': 20},
                    'inner': [
                        {
                            'kind': 'DeclStmt',
                            'name': body_name,
                            'loc': {
                                'file': 'kernel.cu',
                                'line': line + 1,
                                'col': 3,
                            },
                            'inner': [],
                        }
                    ],
                }
            ],
        }

    unit = AstUnit.from_dict(
        {
            'source': 'kernel.cu',
            'command': ['clang++'],
            'root': {
                'kind': 'TranslationUnitDecl',
                'inner': [function(10, 'same'), function(30, 'same')],
            },
        },
        project_root=tmp_path,
    )

    selected = unit.resolve_function('Kernel', expected_type='void (int)')

    assert selected.location is not None
    assert selected.location.line == 10


def test_ast_unit_keeps_semantically_distinct_same_signature_definitions(
    tmp_path,
):
    def function(body_name: str) -> dict[str, object]:
        return {
            'kind': 'FunctionDecl',
            'name': 'Kernel',
            'type': {'qualType': 'void (int)'},
            'loc': {'file': 'kernel.cu', 'line': 1, 'col': 1},
            'inner': [
                {
                    'kind': 'CompoundStmt',
                    'inner': [
                        {
                            'kind': 'DeclStmt',
                            'name': body_name,
                            'inner': [],
                        }
                    ],
                }
            ],
        }

    unit = AstUnit.from_dict(
        {
            'source': 'kernel.cu',
            'command': ['clang++'],
            'root': {
                'kind': 'TranslationUnitDecl',
                'inner': [function('first'), function('second')],
            },
        },
        project_root=tmp_path,
    )

    with pytest.raises(FunctionResolutionError, match='无法唯一解析'):
        unit.resolve_function('Kernel', expected_type='void (int)')


def test_ast_unit_prefers_definition_over_same_signature_declaration(tmp_path):
    source = tmp_path / 'kernel.cc'

    unit = AstUnit.from_dict(
        {
            'source': str(source),
            'command': ['clang++'],
            'root': {
                'kind': 'TranslationUnitDecl',
                'inner': [
                    {
                        'kind': 'FunctionDecl',
                        'name': 'Kernel',
                        'type': {'qualType': 'void (int)'},
                        'inner': [],
                    },
                    {
                        'kind': 'FunctionDecl',
                        'name': 'Kernel',
                        'type': {'qualType': 'void (int)'},
                        'inner': [{'kind': 'CompoundStmt', 'inner': []}],
                    },
                ],
            },
        },
        project_root=tmp_path,
    )

    selected = unit.resolve_function('Kernel', expected_type='void (int)')
    assert any(child.kind == 'CompoundStmt' for child in selected.children)


def test_ast_unit_resolves_template_specialization_by_dtype(tmp_path):
    def specialization(dtype: str, line: int) -> dict[str, object]:
        return {
            'kind': 'FunctionDecl',
            'name': 'Kernel',
            'type': {'qualType': 'void (int)'},
            'loc': {'file': 'kernel.cu', 'line': line, 'col': 1},
            'inner': [
                {'kind': 'TemplateArgument', 'type': {'qualType': dtype}},
                {
                    'kind': 'CompoundStmt',
                    'inner': [
                        {'kind': 'ReturnStmt', 'inner': []},
                    ],
                },
            ],
        }

    unit = AstUnit.from_dict(
        {
            'source': 'kernel.cu',
            'command': ['clang++'],
            'root': {
                'kind': 'TranslationUnitDecl',
                'inner': [
                    specialization('float', 10),
                    specialization('double', 20),
                ],
            },
        },
        project_root=tmp_path,
    )

    selected = unit.resolve_function(
        'Kernel',
        expected_type='void (int)',
        expected_template_type='float',
    )
    assert selected.children[0].type_name == 'float'

    with pytest.raises(FunctionResolutionError, match='template type'):
        unit.resolve_function(
            'Kernel',
            expected_type='void (int)',
            expected_template_type='int8_t',
        )


def test_ast_unit_resolves_qualified_filtered_template_by_dtype(tmp_path):
    def specialization(dtype: str) -> dict[str, object]:
        return {
            'kind': 'FunctionDecl',
            'name': 'Kernel',
            'type': {'qualType': 'void (int)'},
            'inner': [
                {'kind': 'TemplateArgument', 'type': {'qualType': dtype}},
                {'kind': 'CompoundStmt', 'inner': []},
            ],
        }

    unit = AstUnit.from_dict(
        {
            'source': 'kernel.cu',
            'command': ['clang++'],
            'root': {
                'kind': 'TranslationUnitDecl',
                'inner': [specialization('float'), specialization('double')],
            },
        },
        project_root=tmp_path,
    )

    selected = unit.resolve_function(
        'phi::Kernel',
        expected_type='void (int)',
        expected_template_type='float',
    )

    assert selected.children[0].type_name == 'float'


def test_ast_unit_recognizes_trivial_defaulted_constructor(tmp_path):
    source = tmp_path / 'fixture.cc'
    source.write_text(
        'struct Empty { template <typename T> T operator()(T value) { return value; } };\n'
        'void use() { Empty value; }\n',
        encoding='utf-8',
    )
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    unit = frontend.parse(syntax_command(source), filter_name='Empty')
    constructor = unit.resolve_function(
        'Empty', expected_type='void () noexcept'
    )
    assert constructor.is_implicit is True
    assert constructor.is_explicitly_defaulted is True
    assert unit.is_trivial_defaulted_constructor(constructor) is True


def test_ast_unit_recognizes_trivial_defaulted_constructor_without_body(
    tmp_path,
):
    source = tmp_path / 'fixture.cc'
    unit = AstUnit.from_dict(
        {
            'source': str(source),
            'command': ['clang++'],
            'root': {
                'kind': 'TranslationUnitDecl',
                'inner': [
                    {
                        'kind': 'CXXRecordDecl',
                        'name': 'Empty',
                        'inner': [
                            {
                                'kind': 'CXXConstructorDecl',
                                'name': 'Empty',
                                'type': {'qualType': 'void () noexcept'},
                                'isImplicit': True,
                                'explicitlyDefaulted': 'default',
                            }
                        ],
                    }
                ],
            },
        },
        project_root=tmp_path,
    )

    constructor = unit.resolve_function(
        'Empty', expected_type='void () noexcept'
    )
    assert unit.is_trivial_defaulted_constructor(constructor) is True


def test_ast_unit_rejects_deleted_defaulted_constructor(tmp_path):
    source = tmp_path / 'fixture.cc'
    unit = AstUnit.from_dict(
        {
            'source': str(source),
            'command': ['clang++'],
            'root': {
                'kind': 'TranslationUnitDecl',
                'inner': [
                    {
                        'kind': 'CXXRecordDecl',
                        'name': 'Empty',
                        'inner': [
                            {
                                'kind': 'CXXConstructorDecl',
                                'name': 'Empty',
                                'type': {'qualType': 'void () noexcept'},
                                'isImplicit': True,
                                'explicitlyDefaulted': 'deleted',
                            }
                        ],
                    }
                ],
            },
        },
        project_root=tmp_path,
    )

    constructor = unit.resolve_function(
        'Empty', expected_type='void () noexcept'
    )
    assert constructor.is_explicitly_defaulted is False
    assert unit.is_trivial_defaulted_constructor(constructor) is False


def test_ast_frontend_extracts_cuda_kernel_body_from_host_only_command(
    tmp_path,
):
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')

    unit = frontend.parse(
        syntax_command(CUDA_KERNEL_FIXTURE),
        filter_name='DeviceKernel',
    )
    function = unit.require_function('DeviceKernel')

    assert any(child.kind == 'CompoundStmt' for child in function.children)
    assert function.find_all('IfStmt')


def test_ast_frontend_retries_device_dump_when_host_only_omits_body(
    tmp_path, monkeypatch
):
    source = tmp_path / 'kernel.cu'
    source.write_text(
        '__global__ void DeviceKernel(int count) { if (count > 0) {} }\n',
        encoding='utf-8',
    )
    host_payload = {
        'kind': 'TranslationUnitDecl',
        'inner': [
            {
                'kind': 'FunctionDecl',
                'name': 'DeviceKernel',
                'type': {'qualType': 'void (int)'},
                'inner': [{'kind': 'ParmVarDecl', 'name': 'count'}],
            }
        ],
    }
    device_payload = {
        'kind': 'TranslationUnitDecl',
        'inner': [
            {
                'kind': 'FunctionDecl',
                'name': 'DeviceKernel',
                'type': {'qualType': 'void (int)'},
                'inner': [
                    {'kind': 'ParmVarDecl', 'name': 'count'},
                    {
                        'kind': 'CompoundStmt',
                        'inner': [{'kind': 'IfStmt', 'inner': []}],
                    },
                ],
            }
        ],
    }
    calls = []

    def fake_run(arguments, **keywords):
        calls.append(list(arguments))
        if arguments[-1] == '--version':
            return subprocess.CompletedProcess(
                arguments,
                0,
                stdout='Ubuntu clang version 20.1.2\n',
                stderr='',
            )
        payload = (
            device_payload
            if '--cuda-device-only' in arguments
            else host_payload
        )
        return subprocess.CompletedProcess(
            arguments,
            0,
            stdout=json.dumps(payload),
            stderr='',
        )

    monkeypatch.setattr(
        'paddle_phi_analyzer.frontend.clang_ast.subprocess.run', fake_run
    )
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    unit = frontend.parse(syntax_command(source), filter_name='DeviceKernel')
    function = unit.require_function('DeviceKernel')

    assert any('--cuda-host-only' in call for call in calls)
    assert any('--cuda-device-only' in call for call in calls)
    assert any(child.kind == 'CompoundStmt' for child in function.children)
    assert function.find_all('IfStmt')
    assert '--cuda-device-only' in unit.command


def test_ast_frontend_keeps_parse_error_when_cuda_body_cannot_be_extracted(
    tmp_path,
):
    source = tmp_path / 'invalid.cu'
    source.write_text('__global__ void Broken( {', encoding='utf-8')
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')

    with pytest.raises(AstParseError) as error:
        frontend.parse(syntax_command(source), filter_name='Broken')

    assert error.value.command[-1] == str(source)
    assert 'error:' in error.value.stderr


def test_ast_parse_error_keeps_command_and_diagnostics(tmp_path):
    source = tmp_path / 'invalid.cu'
    source.write_text('void Broken( {', encoding='utf-8')
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')

    with pytest.raises(AstParseError) as error:
        frontend.parse(syntax_command(source))

    assert error.value.command[-1] == str(source)
    assert 'error:' in error.value.stderr


def test_ast_frontend_reports_unusable_clang_as_parse_error(tmp_path):
    clang = tmp_path / 'clang++'
    clang.write_text('', encoding='utf-8')

    with pytest.raises(AstParseError) as error:
        ClangAstFrontend(clang=clang, cache_dir=tmp_path / 'cache')

    assert error.value.command == (str(clang), '--version')
    assert error.value.returncode is None


def test_ast_parse_error_keeps_filter_in_executed_command(tmp_path):
    source = tmp_path / 'invalid.cu'
    source.write_text('void Broken( {', encoding='utf-8')
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')

    with pytest.raises(AstParseError) as error:
        frontend.parse(syntax_command(source), filter_name='Broken')

    assert '-ast-dump-filter' in error.value.command
    assert 'Broken' in error.value.command


def test_ast_frontend_can_keep_target_definition_with_diagnostics(
    tmp_path, monkeypatch
):
    source = tmp_path / 'diagnostic.cu'
    source.write_text('void Target() {}\n', encoding='utf-8')
    payload = {
        'kind': 'TranslationUnitDecl',
        'inner': [
            {
                'kind': 'FunctionDecl',
                'name': 'Target',
                'type': {'qualType': 'void ()'},
                'inner': [{'kind': 'CompoundStmt', 'inner': []}],
            }
        ],
    }
    calls = []

    def fake_run(arguments, **keywords):
        calls.append(arguments)
        if arguments[-1] == '--version':
            return subprocess.CompletedProcess(
                arguments,
                0,
                stdout='Ubuntu clang version 20.1.2\n',
                stderr='',
            )
        return subprocess.CompletedProcess(
            arguments,
            1,
            stdout=json.dumps(payload),
            stderr='error: missing Eigen include\n',
        )

    monkeypatch.setattr(
        'paddle_phi_analyzer.frontend.clang_ast.subprocess.run', fake_run
    )
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    command = cxx_syntax_command(source)

    with pytest.raises(AstParseError, match='missing Eigen'):
        frontend.parse(command, filter_name='Target')

    unit = frontend.parse(
        command,
        filter_name='Target',
        allow_diagnostics=True,
    )
    assert unit.returncode == 1
    assert unit.diagnostics == 'error: missing Eigen include\n'
    assert '-ferror-limit=0' in unit.command
    assert unit.require_function('Target').kind == 'FunctionDecl'
    assert len(calls) == 3

    cached = frontend.parse(
        command,
        filter_name='Target',
        allow_diagnostics=True,
    )
    assert cached.from_cache is True
    assert cached.returncode == 1
    assert cached.diagnostics == unit.diagnostics


def test_ast_frontend_rejects_diagnostic_ast_without_target_definition(
    tmp_path, monkeypatch
):
    source = tmp_path / 'diagnostic.cu'
    source.write_text('void Target();\n', encoding='utf-8')

    def fake_run(arguments, **keywords):
        if arguments[-1] == '--version':
            return subprocess.CompletedProcess(
                arguments,
                0,
                stdout='Ubuntu clang version 20.1.2\n',
                stderr='',
            )
        return subprocess.CompletedProcess(
            arguments,
            1,
            stdout=json.dumps(
                {
                    'kind': 'TranslationUnitDecl',
                    'inner': [
                        {
                            'kind': 'FunctionDecl',
                            'name': 'Other',
                            'inner': [],
                        }
                    ],
                }
            ),
            stderr='error: unrelated parse failure\n',
        )

    monkeypatch.setattr(
        'paddle_phi_analyzer.frontend.clang_ast.subprocess.run', fake_run
    )
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')

    with pytest.raises(AstParseError, match='不存在目标函数定义'):
        frontend.parse(
            cxx_syntax_command(source),
            filter_name='Target',
            allow_diagnostics=True,
        )


def test_ast_frontend_uses_small_environment_allowlist(tmp_path, monkeypatch):
    monkeypatch.setenv('LANG', 'C.UTF-8')
    injected = {
        'CUDA_HOME': '/usr/local/cuda',
        'CUDA_PATH': '/usr/local/cuda',
        'LD_LIBRARY_PATH': '/usr/local/cuda/lib64',
        'LIBRARY_PATH': '/injected/lib',
        'CPATH': '/injected/include',
        'C_INCLUDE_PATH': '/injected/c/include',
        'CPLUS_INCLUDE_PATH': '/injected/cxx/include',
        'NVCC_PREPEND_FLAGS': '-I/injected/prepend',
        'NVCC_APPEND_FLAGS': '-I/injected/append',
    }
    for name, value in injected.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv('HOME', '/root')
    monkeypatch.setenv('PATH', '/usr/local/cuda/bin:/usr/bin')
    calls = []

    def fake_run(arguments, **keywords):
        calls.append((arguments, keywords))
        if arguments[-1] == '--version':
            return subprocess.CompletedProcess(
                arguments,
                0,
                stdout='Ubuntu clang version 20.1.2\n',
                stderr='',
            )
        return subprocess.CompletedProcess(
            arguments,
            0,
            stdout=json.dumps({'kind': 'TranslationUnitDecl'}),
            stderr='',
        )

    monkeypatch.setattr(
        'paddle_phi_analyzer.frontend.clang_ast.subprocess.run',
        fake_run,
    )
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')

    frontend.parse(syntax_command(FIXTURE))

    assert frontend.environment['LANG'] == 'C.UTF-8'
    for _, keywords in calls:
        environment = keywords['env']
        assert environment['LANG'] == 'C.UTF-8'
        for name in injected:
            if name == 'LD_LIBRARY_PATH' and '.workspace/toolchain' in str(
                CLANG
            ):
                continue
            assert name not in environment
        assert 'HOME' not in environment
        assert 'PATH' not in environment
