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
from types import SimpleNamespace

from paddle_phi_analyzer.runtime.generic_artifacts import (
    prepare_generic_paths,
    prepare_generic_proof_artifacts,
    prepare_generic_report_artifacts,
)


def _node(kind, *, name=None, children=None, type_name=None):
    return {
        'kind': kind,
        'name': name,
        'type_name': type_name,
        'value': None,
        'opcode': None,
        'cast_kind': None,
        'value_category': None,
        'referenced_name': None,
        'referenced_kind': None,
        'has_else': False,
        'location': None,
        'children': children or [],
    }


def test_generic_run_artifacts_share_stable_inputs(tmp_path):
    source = tmp_path / 'kernel.cc'
    source.write_text('void Kernel() {}\n', encoding='utf-8')
    ast_directory = tmp_path / '.workspace/runs/run/source'
    ast_directory.mkdir(parents=True)
    ast = {
        'source': str(source),
        'command': ['clang++', '-fsyntax-only'],
        'root': _node(
            'TranslationUnitDecl',
            children=[
                _node(
                    'FunctionDecl',
                    name='Kernel',
                    type_name='void ()',
                    children=[_node('CompoundStmt')],
                )
            ],
        ),
    }
    (ast_directory / 'ast.json').write_text(json.dumps(ast), encoding='utf-8')
    source_bundle = SimpleNamespace(directory=ast_directory)

    paths = prepare_generic_paths(
        project_root=tmp_path,
        source_bundle=source_bundle,
        entry='Kernel',
    )
    proof = prepare_generic_proof_artifacts(
        project_root=tmp_path,
        source_bundle=source_bundle,
        entry='Kernel',
    )
    report = prepare_generic_report_artifacts(
        project_root=tmp_path,
        source_bundle=source_bundle,
        entry='Kernel',
    )

    assert proof.semantic.artifact_id == paths.semantic.artifact_id
    assert proof.contracts.contract_id == paths.contracts.contract_id
    assert proof.paths.path_id == paths.paths.path_id
    assert report.proof is not None
    assert report.report is not None
    assert (
        report.report.result == report.proof.result
        or report.report.result == 'unknown'
    )
    assert (
        prepare_generic_report_artifacts(
            project_root=tmp_path,
            source_bundle=source_bundle,
            entry='Kernel',
        ).report.report_id
        == report.report.report_id
    )
