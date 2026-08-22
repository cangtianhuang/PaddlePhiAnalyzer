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

import pytest

from paddle_phi_analyzer.modeling.semantic_artifact import (
    SemanticArtifactError,
    prepare_semantic_artifact,
)


def _ast(source):
    node = {
        'kind': 'FunctionDecl',
        'name': 'Kernel',
        'type_name': 'void ()',
        'value': None,
        'opcode': None,
        'cast_kind': None,
        'value_category': None,
        'referenced_name': None,
        'referenced_kind': None,
        'has_else': False,
        'location': None,
        'children': [
            {
                'kind': 'CompoundStmt',
                'name': None,
                'type_name': None,
                'value': None,
                'opcode': None,
                'cast_kind': None,
                'value_category': None,
                'referenced_name': None,
                'referenced_kind': None,
                'has_else': False,
                'location': None,
                'children': [],
            }
        ],
    }
    return {
        'source': str(source),
        'command': ['clang++', '-fsyntax-only'],
        'root': {
            'kind': 'TranslationUnitDecl',
            'name': None,
            'type_name': None,
            'value': None,
            'opcode': None,
            'cast_kind': None,
            'value_category': None,
            'referenced_name': None,
            'referenced_kind': None,
            'has_else': False,
            'location': None,
            'children': [node],
        },
    }


def test_semantic_artifact_is_persistent_and_cached(tmp_path):
    source = tmp_path / 'kernel.cc'
    source.write_text('void Kernel() {}\n', encoding='utf-8')
    ast = tmp_path / 'ast.json'
    ast.write_text(json.dumps(_ast(source)), encoding='utf-8')

    first = prepare_semantic_artifact(
        project_root=tmp_path,
        ast=ast,
        entry='Kernel',
        entry_type='void ()',
        target_dtype='float',
    )
    second = prepare_semantic_artifact(
        project_root=tmp_path,
        ast=ast,
        entry='Kernel',
        entry_type='void ()',
        target_dtype='float',
    )
    record = json.loads(first.semantic.read_text())

    assert first.artifact_id == second.artifact_id
    assert first.from_cache is False
    assert second.from_cache is True
    assert first.to_dict(tmp_path) == second.to_dict(tmp_path)
    assert first.entry_type == 'void ()'
    assert first.target_dtype == 'float'
    assert record['lowering']['entry_resolution']['expected_type'] == 'void ()'
    assert json.loads(first.manifest.read_text())['entry_type'] == 'void ()'
    assert record['analysis_format'] == 'clang-semantic-facts-v1'
    assert record['ast']['sha256'] == first.ast_sha256
    assert record['readiness'] in {'complete', 'with_gaps'}


def test_semantic_artifact_rejects_changed_ast(tmp_path):
    source = tmp_path / 'kernel.cc'
    source.write_text('void Kernel() {}\n', encoding='utf-8')
    ast = tmp_path / 'ast.json'
    ast.write_text(json.dumps(_ast(source)), encoding='utf-8')
    bundle = prepare_semantic_artifact(
        project_root=tmp_path,
        ast=ast,
        entry='Kernel',
        entry_type='void ()',
        target_dtype='float',
    )
    ast.write_text(
        json.dumps({**_ast(source), 'changed': True}), encoding='utf-8'
    )

    with pytest.raises(
        SemanticArtifactError, match='稳定身份不一致|与 AST 输入不一致'
    ):
        from paddle_phi_analyzer.modeling.semantic_artifact import _load_bundle

        _load_bundle(
            directory=bundle.directory,
            project_root=tmp_path,
            ast=ast,
            entry='Kernel',
            from_cache=True,
            entry_type='void ()',
            target_dtype='float',
        )
