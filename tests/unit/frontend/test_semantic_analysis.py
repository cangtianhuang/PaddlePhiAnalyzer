import json
import os
import shutil
from pathlib import Path

from jsonschema import Draft202012Validator

from paddle_phi_analyzer.frontend.clang_ast import (
    ClangAstFrontend,
)
from paddle_phi_analyzer.frontend.compile_db import NormalizedCommand
from paddle_phi_analyzer.frontend.semantic_analysis import (
    load_ast_artifact,
)
from paddle_phi_analyzer.modeling.semantic_analysis import analyze_semantic_ast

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
        profile_id='test-profile',
        profile_fingerprint='test-profile-sha256',
    )


def test_semantic_frontend_extracts_kernel_facts_and_lowering_coverage(
    tmp_path,
):
    source = tmp_path / 'fixture.cu'
    source.write_text(
        'struct Tensor { long numel() const; };\n'
        'void launch(int, int);\n'
        'void Kernel(const Tensor& x) {\n'
        '  if (x.numel() == 0) return;\n'
        '  int blocks = static_cast<int>((x.numel() + 255) / 256);\n'
        '  launch(blocks, 256);\n'
        '}\n',
        encoding='utf-8',
    )
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    unit = frontend.parse(_command(source), filter_name='Kernel')
    artifact = tmp_path / 'ast.json'
    artifact.write_text(json.dumps(unit.to_dict()), encoding='utf-8')

    restored = load_ast_artifact(artifact)
    result = analyze_semantic_ast(
        restored, project_root=tmp_path, entry='Kernel'
    )

    assert result['analysis_format'] == 'clang-semantic-facts-v1'
    facts = result['facts']
    assert facts['function_count'] >= 1
    assert facts['call_count'] >= 2
    assert facts['tensor_query_count'] >= 2
    assert facts['cast_count'] >= 1
    assert facts['branch_count'] >= 1
    assert result['lowering']['entry'] == 'Kernel'
    model = result['kernel_model']
    assert model['analysis_format'] == 'generic-kernel-semantic-model-v1'
    assert model['function']['parameters'][0]['role'] == 'tensor'
    assert model['summary']['condition_count'] == 1
    launch_dependency = next(
        item for item in model['dependencies'] if item['target'] == 'launch'
    )
    assert launch_dependency['candidate_id'].startswith('dep-')
    assert launch_dependency['location']['path'] == 'fixture.cu'
    assert model['inputs'][0]['shape']['status'] == 'observed'
    assert model['observations']['dtype']['status'] == 'unknown'
    assert model['summary']['function_candidate_count'] == 1
    assert model['coverage']['unknown_values_are_preserved'] is True
    assert result['coverage']['semantic_frontend'] == 'clang-semantic-v1'
    schema = json.loads(
        (
            PROJECT_ROOT
            / 'schemas/phi-boundary/analysis/clang-semantic-facts-v1.schema.json'
        ).read_text(encoding='utf-8')
    )
    Draft202012Validator(schema).validate(result)
    model_schema = json.loads(
        (
            PROJECT_ROOT / 'schemas/phi-boundary/analysis/'
            'generic-kernel-semantic-model-v1.schema.json'
        ).read_text(encoding='utf-8')
    )
    Draft202012Validator(model_schema).validate(model)


def test_semantic_frontend_reports_missing_entry_as_gap(tmp_path):
    source = tmp_path / 'fixture.cu'
    source.write_text('void Existing() {}\n', encoding='utf-8')
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    unit = frontend.parse(_command(source))

    result = analyze_semantic_ast(
        unit,
        project_root=tmp_path,
        entry='Missing',
    )

    assert result['coverage']['complete'] is False
    assert result['gaps'][0]['code'] == 'semantic-entry-not-found'


def test_semantic_frontend_preserves_overload_ambiguity_until_typed(
    tmp_path,
):
    source = tmp_path / 'fixture.cu'
    source.write_text(
        'void Kernel(int value) { if (value) return; }\n'
        'void Kernel(float value) { if (value) return; }\n',
        encoding='utf-8',
    )
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    unit = frontend.parse(_command(source), filter_name='Kernel')

    ambiguous = analyze_semantic_ast(
        unit,
        project_root=tmp_path,
        entry='Kernel',
    )
    assert ambiguous['gaps'][0]['code'] == 'semantic-entry-ambiguous'
    assert ambiguous['lowering']['entry_resolution']['status'] == 'ambiguous'

    selected = analyze_semantic_ast(
        unit,
        project_root=tmp_path,
        entry='Kernel',
        entry_type='void (int)',
        target_dtype='float',
    )
    assert selected['lowering']['entry_resolution']['status'] == 'selected'
    assert selected['lowering']['entry_resolution']['selected_type'] == (
        'void (int)'
    )
    assert selected['kernel_model']['observations']['dtype'] == {
        'status': 'observed',
        'value': 'float',
        'source': 'target-metadata',
        'reason': None,
    }
