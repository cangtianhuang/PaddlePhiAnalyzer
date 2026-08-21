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
from pathlib import Path

import pytest

from paddle_phi_analyzer.frontend.source_bundle import SourceBundle
from paddle_phi_analyzer.frontend.workspace import AnalysisTarget
from paddle_phi_analyzer.modeling.dependency_bundle import (
    DependencyBundleError,
    load_dependency_bundle,
    prepare_dependency_bundle,
)
from paddle_phi_analyzer.modeling.dependency_selection import (
    DependencySelectionError,
    prepare_dependency_selection,
)
from paddle_phi_analyzer.modeling.input_bundle import (
    InputBundleError,
    load_input_bundle,
    prepare_input_bundle,
)
from paddle_phi_analyzer.modeling.selection import SelectionError

COMMIT = '1' * 40


def _node(
    kind, *, name=None, type_name=None, line=1, column=1, children=(), **values
):
    return {
        'kind': kind,
        'name': name,
        'type_name': type_name,
        'value': values.get('value'),
        'opcode': values.get('opcode'),
        'cast_kind': None,
        'value_category': None,
        'referenced_name': values.get('referenced_name'),
        'referenced_kind': values.get('referenced_kind'),
        'has_else': values.get('has_else', False),
        'location': {
            'file': values['source'],
            'line': line,
            'column': column,
        },
        'children': list(children),
    }


def _fixture(tmp_path: Path):
    paddle_root = tmp_path / '.workspace/paddle'
    implementation = paddle_root / 'paddle/phi/kernels/impl/load_kernel_impl.h'
    implementation.parent.mkdir(parents=True)
    implementation.write_text(
        'void LoadKernel(...) {\n'
        '  int setup = 0;\n'
        '  int more_setup = 0;\n'
        '  PADDLE_ENFORCE_NOT_NULL(out, error);\n'
        '  PADDLE_ENFORCE_GE(seek, 0, error);\n'
        '  if (seek != -1) {}\n'
        '  DeserializeFromStream(fin, out, dev_ctx, seek, shape);\n'
        '  out->dtype();\n'
        '  CastKernel(dev_ctx, *out, out_dtype, out);\n'
        '}\n',
        encoding='utf-8',
    )
    source = str(implementation)

    def ref(name, line):
        return _node(
            'DeclRefExpr',
            line=line,
            referenced_name=name,
            source=source,
        )

    parameters = tuple(
        _node(
            'ParmVarDecl',
            name=name,
            type_name=type_name,
            line=index + 1,
            source=source,
        )
        for index, (name, type_name) in enumerate(
            (
                ('dev_ctx', 'const Context &'),
                ('file_path', 'const std::string &'),
                ('seek', 'int64_t'),
                ('shape', 'const std::vector<int64_t> &'),
                ('load_as_fp16', 'bool'),
                ('out', 'DenseTensor *'),
            )
        )
    )
    seek_condition = _node(
        'BinaryOperator',
        line=6,
        opcode='!=',
        source=source,
        children=(
            ref('seek', 6),
            _node(
                'UnaryOperator',
                line=6,
                opcode='-',
                source=source,
                children=(
                    _node('IntegerLiteral', value='1', line=6, source=source),
                ),
            ),
        ),
    )
    deserialize = _node(
        'CallExpr',
        line=7,
        source=source,
        children=(
            _node(
                'UnresolvedLookupExpr',
                name='DeserializeFromStream',
                line=7,
                source=source,
            ),
            ref('out', 7),
            ref('dev_ctx', 7),
            ref('seek', 7),
            ref('shape', 7),
        ),
    )
    dtype = _node(
        'CXXMemberCallExpr',
        line=8,
        source=source,
        children=(
            _node(
                'MemberExpr',
                name='dtype',
                line=8,
                source=source,
                children=(ref('out', 8),),
            ),
        ),
    )
    cast = _node(
        'CallExpr',
        line=9,
        source=source,
        children=(
            _node(
                'UnresolvedLookupExpr',
                name='CastKernel',
                line=9,
                source=source,
            ),
            ref('dev_ctx', 9),
            ref('out', 9),
        ),
    )
    function = _node(
        'FunctionDecl',
        name='LoadKernel',
        type_name='void (...)',
        source=source,
        children=(
            *parameters,
            _node(
                'CompoundStmt',
                source=source,
                children=(
                    _node(
                        'IfStmt',
                        line=6,
                        source=source,
                        children=(seek_condition,),
                    ),
                    deserialize,
                    dtype,
                    cast,
                ),
            ),
        ),
    )
    run_directory = tmp_path / '.workspace/runs/test-run'
    source_directory = run_directory / 'source'
    source_directory.mkdir(parents=True)
    (source_directory / 'ast.json').write_text(
        json.dumps({'source': source, 'command': [], 'root': function}),
        encoding='utf-8',
    )
    source_manifest = source_directory / 'source-manifest.json'
    source_manifest.write_text('{}\n', encoding='utf-8')
    source_bundle = SourceBundle(
        directory=source_directory,
        manifest=source_manifest,
        manifest_sha256='2' * 64,
        ast_sha256='3' * 64,
        recipe_sha256='4' * 64,
        diagnostics_sha256='5' * 64,
        command_sha256='6' * 64,
        clang_version='clang 20.1.2',
        ast_nodes=1,
        entry_type='void (...)',
        from_cache=False,
        profile_id='test',
        profile_fingerprint='7' * 64,
    )
    target = AnalysisTarget(
        target_id='load-gpu-float',
        paddle_commit=COMMIT,
        kernel_name='load',
        backend='GPU',
        layout='ALL_LAYOUT',
        dtype='float',
        source=Path('paddle/phi/kernels/gpu/load_kernel.cu'),
        entry='phi::LoadKernel',
    )
    return paddle_root, run_directory, target, source_bundle


def test_input_bundle_records_parameters_conditions_and_uses(tmp_path):
    paddle_root, run_directory, target, source_bundle = _fixture(tmp_path)

    bundle = prepare_input_bundle(
        project_root=tmp_path,
        run_directory=run_directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        source_bundle=source_bundle,
    )

    model = json.loads(
        (bundle.directory / 'input-model.json').read_text(encoding='utf-8')
    )
    manifest = json.loads(bundle.manifest.read_text(encoding='utf-8'))
    schema = json.loads(
        Path(
            'schemas/phi-boundary/modeling/input-manifest-v1.schema.json'
        ).read_text(encoding='utf-8')
    )
    by_name = {item['name']: item for item in model['parameters']}
    assert set(manifest) == set(schema['required'])
    assert set(manifest['model']) == set(
        schema['properties']['model']['required']
    )
    assert bundle.parameter_count == 6
    assert bundle.boundary_parameter_count == 5
    assert by_name['out']['condition_status'] == 'has_function_condition'
    assert {item['expression'] for item in by_name['seek']['conditions']} >= {
        'seek != -1',
        'seek >= 0',
    }
    assert {
        item['parameter_id'] for item in model['unresolved_conditions']
    } == {'param-file_path', 'param-load_as_fp16'}


def test_dependency_bundle_lists_calls_without_deciding_relevance(tmp_path):
    paddle_root, run_directory, target, source_bundle = _fixture(tmp_path)
    input_bundle = prepare_input_bundle(
        project_root=tmp_path,
        run_directory=run_directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        source_bundle=source_bundle,
    )

    bundle = prepare_dependency_bundle(
        project_root=tmp_path,
        run_directory=run_directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        source_bundle=source_bundle,
        input_bundle=input_bundle,
    )

    payload = json.loads(
        (bundle.directory / 'dependency-candidates.json').read_text(
            encoding='utf-8'
        )
    )
    manifest = json.loads(bundle.manifest.read_text(encoding='utf-8'))
    schema = json.loads(
        Path(
            'schemas/phi-boundary/modeling/dependency-manifest-v1.schema.json'
        ).read_text(encoding='utf-8')
    )
    by_name = {item['function']: item for item in payload['candidates']}
    assert set(manifest) == set(schema['required'])
    assert set(manifest['candidates']) == set(
        schema['properties']['candidates']['required']
    )
    assert set(by_name) == {'DeserializeFromStream', 'dtype', 'CastKernel'}
    assert all(item['relevance'] == 'unreviewed' for item in by_name.values())
    assert by_name['DeserializeFromStream']['resolution'] == ['dependent']
    assert by_name['CastKernel']['parameter_names'] == ['dev_ctx', 'out']


def test_input_bundle_rejects_modified_model(tmp_path):
    paddle_root, run_directory, target, source_bundle = _fixture(tmp_path)
    bundle = prepare_input_bundle(
        project_root=tmp_path,
        run_directory=run_directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        source_bundle=source_bundle,
    )
    (bundle.directory / 'input-model.json').write_text('{}\n', encoding='utf-8')

    with pytest.raises(InputBundleError, match='发生变化'):
        load_input_bundle(
            project_root=tmp_path,
            directory=bundle.directory,
            paddle_root=paddle_root,
            target=target,
            paddle_commit=COMMIT,
            source_bundle=source_bundle,
        )


def test_dependency_bundle_rejects_modified_candidates(tmp_path):
    paddle_root, run_directory, target, source_bundle = _fixture(tmp_path)
    input_bundle = prepare_input_bundle(
        project_root=tmp_path,
        run_directory=run_directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        source_bundle=source_bundle,
    )
    bundle = prepare_dependency_bundle(
        project_root=tmp_path,
        run_directory=run_directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        source_bundle=source_bundle,
        input_bundle=input_bundle,
    )
    (bundle.directory / 'dependency-candidates.json').write_text(
        '{}\n', encoding='utf-8'
    )

    with pytest.raises(DependencyBundleError, match='发生变化'):
        load_dependency_bundle(
            project_root=tmp_path,
            directory=bundle.directory,
            paddle_root=paddle_root,
            target=target,
            paddle_commit=COMMIT,
            source_bundle=source_bundle,
            input_bundle=input_bundle,
        )


def test_dependency_selection_requires_one_reasoned_decision_per_candidate(
    tmp_path,
):
    paddle_root, run_directory, target, source_bundle = _fixture(tmp_path)
    input_bundle = prepare_input_bundle(
        project_root=tmp_path,
        run_directory=run_directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        source_bundle=source_bundle,
    )
    dependency_bundle = prepare_dependency_bundle(
        project_root=tmp_path,
        run_directory=run_directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        source_bundle=source_bundle,
        input_bundle=input_bundle,
    )
    candidates = json.loads(
        (dependency_bundle.directory / 'dependency-candidates.json').read_text(
            encoding='utf-8'
        )
    )['candidates']
    request = tmp_path / '.workspace/requests/selection.json'
    request.parent.mkdir()
    request.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'run_id': 'test-run',
                'target_id': target.target_id,
                'paddle_commit': COMMIT,
                'dependency_evidence_id': '8' * 64,
                'dependency_manifest_sha256': dependency_bundle.manifest_sha256,
                'decisions': [
                    {
                        'candidate_id': item['candidate_id'],
                        'decision': 'follow',
                        'reason': f'需要检查 {item["function"]} 的边界行为',
                    }
                    for item in reversed(candidates)
                ],
            }
        ),
        encoding='utf-8',
    )

    first = prepare_dependency_selection(
        project_root=tmp_path,
        run_directory=run_directory,
        request_path=request,
        target=target,
        paddle_commit=COMMIT,
        dependency_bundle=dependency_bundle,
        dependency_evidence_id='8' * 64,
    )
    second = prepare_dependency_selection(
        project_root=tmp_path,
        run_directory=run_directory,
        request_path=request,
        target=target,
        paddle_commit=COMMIT,
        dependency_bundle=dependency_bundle,
        dependency_evidence_id='8' * 64,
    )

    assert first == second
    assert first.decision_count == 3
    assert first.follow_count == 3
    manifest = json.loads(first.manifest.read_text(encoding='utf-8'))
    schema = json.loads(
        Path(
            'schemas/phi-boundary/modeling/dependency-selection-manifest-v1.schema.json'
        ).read_text(encoding='utf-8')
    )
    assert set(manifest) == set(schema['required'])
    assert set(manifest['selection']) == set(
        schema['properties']['selection']['required']
    )
    selection = json.loads(
        (first.directory / 'dependency-selection.json').read_text(
            encoding='utf-8'
        )
    )
    assert [item['candidate_id'] for item in selection['decisions']] == sorted(
        item['candidate_id'] for item in candidates
    )


def test_dependency_selection_rejects_missing_candidate(tmp_path):
    paddle_root, run_directory, target, source_bundle = _fixture(tmp_path)
    input_bundle = prepare_input_bundle(
        project_root=tmp_path,
        run_directory=run_directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        source_bundle=source_bundle,
    )
    dependency_bundle = prepare_dependency_bundle(
        project_root=tmp_path,
        run_directory=run_directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        source_bundle=source_bundle,
        input_bundle=input_bundle,
    )
    request = tmp_path / 'selection.json'
    request.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'run_id': 'test-run',
                'target_id': target.target_id,
                'paddle_commit': COMMIT,
                'dependency_evidence_id': '8' * 64,
                'dependency_manifest_sha256': dependency_bundle.manifest_sha256,
                'decisions': [],
            }
        ),
        encoding='utf-8',
    )

    with pytest.raises(DependencySelectionError, match='覆盖全部候选') as error:
        prepare_dependency_selection(
            project_root=tmp_path,
            run_directory=run_directory,
            request_path=request,
            target=target,
            paddle_commit=COMMIT,
            dependency_bundle=dependency_bundle,
            dependency_evidence_id='8' * 64,
        )
    assert isinstance(error.value.__cause__, SelectionError)
