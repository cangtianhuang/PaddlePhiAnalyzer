import json
import os
import shutil
from pathlib import Path

from jsonschema import Draft202012Validator

from paddle_phi_analyzer.frontend.clang_ast import AstUnit, ClangAstFrontend
from paddle_phi_analyzer.frontend.compile_db import NormalizedCommand
from paddle_phi_analyzer.modeling.function_model import build_function_model

PROJECT_ROOT = Path(__file__).parents[3]
CLANG = Path(
    os.environ.get('PADDLE_PHI_CLANG') or shutil.which('clang++') or 'clang++'
)


def _command(source: Path) -> NormalizedCommand:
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
            '-std=c++17',
            '-fsyntax-only',
            '-Xclang',
            '-ast-dump=json',
            str(source),
        ),
        diagnostics=(),
        profile_id='function-model-test',
        profile_fingerprint='function-model-test-v1',
    )


def test_function_model_is_generic_and_schema_valid(tmp_path):
    source = tmp_path / 'fixture.cu'
    source.write_text(
        'float helper(float value) { return value; }\n'
        'float target(float value) { return helper(value); }\n',
        encoding='utf-8',
    )
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    unit = frontend.parse(_command(source))

    model = build_function_model(
        unit,
        target='target',
        project_root=tmp_path,
        target_dtype='float',
        backend='gpu',
        ast_artifact_id='artifact-ast',
        ast_artifact_sha256='a' * 64,
    )

    assert model['kind'] == 'function-model'
    assert model['target']['dtype'] == 'float'
    assert model['target']['backend'] == 'gpu'
    assert model['signature']['name'] == 'target'
    assert model['direct_calls'][0]['target'] == 'helper'
    assert model['status'] == 'observed'
    schema = json.loads(
        (
            PROJECT_ROOT
            / 'schemas/phi-boundary/analysis/function-model-v1.schema.json'
        ).read_text(encoding='utf-8')
    )
    Draft202012Validator(schema).validate(model)


def test_function_model_preserves_unresolved_call_as_gap(tmp_path):
    source = tmp_path / 'fixture.cu'
    source.write_text(
        'template <typename T> T target(T value) { return missing(value); }\n',
        encoding='utf-8',
    )
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    unit = frontend.parse(_command(source))

    model = build_function_model(
        unit,
        target='target',
        project_root=tmp_path,
        target_dtype='float',
    )

    assert model['status'] == 'incomplete'
    assert any(
        item['code'] == 'function-call-unresolved' for item in model['gaps']
    )


def test_function_model_distinguishes_same_named_member_calls(tmp_path):
    source = tmp_path / 'fixture.cc'
    source.write_text(
        'struct First { int size() const { return 1; } };\n'
        'struct Second { int size() const { return 2; } };\n'
        'int target(First first, Second second) {\n'
        '  return first.size() + second.size();\n'
        '}\n',
        encoding='utf-8',
    )
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    unit = frontend.parse(_command(source))

    model = build_function_model(
        unit,
        target='target',
        project_root=tmp_path,
    )

    assert model['status'] == 'observed'
    assert {call['target'] for call in model['direct_calls']} == {
        'First::size',
        'Second::size',
    }


def test_function_model_qualifies_namespace_entry(tmp_path):
    source = tmp_path / 'fixture.cc'
    source.write_text(
        'namespace sample { int target() { return 1; } }\n',
        encoding='utf-8',
    )
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    unit = frontend.parse(_command(source))

    model = build_function_model(
        unit,
        target='target',
        project_root=tmp_path,
    )

    assert model['target']['qualified_name'] == 'sample::target'
    assert model['signature']['name'] == 'sample::target'


def test_function_model_preserves_explicit_qualified_target_when_owner_is_filtered(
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
    model = build_function_model(
        unit,
        target='sample::Functor',
        expected_type='void () noexcept',
        project_root=tmp_path,
    )
    assert model['target']['qualified_name'] == 'sample::Functor'


def test_ast_resolution_uses_exact_signature_before_body_preference(tmp_path):
    source = tmp_path / 'fixture.cc'
    source.write_text(
        'struct Functor { Functor() = default; Functor(const Functor&) = default; };\n'
        'void target() { Functor value; }\n',
        encoding='utf-8',
    )
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    unit = frontend.parse(_command(source), filter_name='Functor')

    constructor = unit.resolve_function(
        'Functor', expected_type='void () noexcept'
    )

    assert constructor.kind == 'CXXConstructorDecl'
    assert constructor.type_name == 'void () noexcept'


def test_function_model_keeps_cuda_kernel_body_from_syntax_only_parse(tmp_path):
    source = tmp_path / 'kernel.cu'
    source.write_text(
        '__global__ void DeviceKernel(int count) {\n'
        '  if (count > 0) {\n'
        '    count = count + 1;\n'
        '  }\n'
        '}\n',
        encoding='utf-8',
    )
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    unit = frontend.parse(_command(source), filter_name='DeviceKernel')

    model = build_function_model(
        unit,
        target='DeviceKernel',
        project_root=tmp_path,
        backend='gpu',
    )

    assert model['effects']['has_body'] is True
    assert model['status'] == 'observed'
    assert all(
        item['code'] != 'function-body-missing' for item in model['gaps']
    )
    assert any(child.kind == 'CompoundStmt' for child in unit.root.walk())


def test_function_model_records_missing_cuda_body_instead_of_inventing_one(
    tmp_path,
):
    source = tmp_path / 'kernel.cu'
    unit = AstUnit.from_dict(
        {
            'source': str(source),
            'command': [
                'clang++',
                '-x',
                'cuda',
                '--cuda-host-only',
                '-fsyntax-only',
            ],
            'root': {
                'kind': 'TranslationUnitDecl',
                'inner': [
                    {
                        'kind': 'FunctionDecl',
                        'name': 'DeviceKernel',
                        'type': {'qualType': 'void (int)'},
                        'inner': [{'kind': 'ParmVarDecl', 'name': 'count'}],
                    }
                ],
            },
        },
        project_root=tmp_path,
    )

    model = build_function_model(
        unit,
        target='DeviceKernel',
        project_root=tmp_path,
        backend='gpu',
    )

    assert model['effects']['has_body'] is False
    assert model['status'] == 'incomplete'
    assert any(
        item['code'] == 'function-body-missing' for item in model['gaps']
    )


def test_function_model_accepts_trivial_defaulted_constructor(tmp_path):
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
    model = build_function_model(
        unit,
        target='Empty',
        project_root=tmp_path,
        expected_type='void () noexcept',
        target_dtype='float',
        backend='GPU',
    )
    assert model['status'] == 'observed'
    assert model['gaps'] == []
