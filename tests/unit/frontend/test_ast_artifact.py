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

import hashlib
import json
from pathlib import Path

import pytest

from paddle_phi_analyzer.frontend import ast_artifact
from paddle_phi_analyzer.frontend.ast_artifact import (
    AstArtifactError,
    SourceRevision,
    load_ast_artifact_bundle,
    prepare_ast_artifact,
)
from paddle_phi_analyzer.frontend.clang_ast import AstUnit
from paddle_phi_analyzer.frontend.profile import HeaderProfile


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _profile(root: Path) -> HeaderProfile:
    clang = root / '.workspace/toolchain/bin/clang++'
    clang.parent.mkdir(parents=True)
    clang.write_text('', encoding='utf-8')
    manifest = root / 'configs/profile.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{}\n', encoding='utf-8')
    cuda = root / '.workspace/toolchain/cuda'
    (cuda / 'include').mkdir(parents=True)
    return HeaderProfile(
        profile_id='workspace-test',
        manifest_path=manifest,
        clang=clang,
        clang_version='20.1.2',
        cuda_version='13.0',
        cuda_root=cuda,
        paddle_commit='9' * 40,
        parse_mode='clang-native-cuda-discovery',
        fingerprint='a' * 64,
        include_dirs=(),
    )


class _FakeFrontend:
    def __init__(self, *, clang: Path, cache_dir: Path):
        self.clang = clang
        self.cache_dir = cache_dir
        self.clang_version = 'Ubuntu clang version 20.1.2'

    def parse(self, command, *, filter_name=None):
        arguments = command.arguments
        if filter_name:
            arguments = (
                *arguments[:-1],
                '-Xclang',
                '-ast-dump-filter',
                '-Xclang',
                filter_name,
                arguments[-1],
            )
        return AstUnit.from_dict(
            {
                'source': str(command.source),
                'source_sha256': _sha256(command.source),
                'command': list(arguments),
                'root': {
                    'kind': 'TranslationUnitDecl',
                    'children': [
                        {
                            'kind': 'FunctionDecl',
                            'name': filter_name or 'Kernel',
                            'type_name': 'void ()',
                            'children': [
                                {'kind': 'CompoundStmt', 'children': []}
                            ],
                        }
                    ],
                },
            }
        )


def _context(tmp_path: Path, monkeypatch):
    source = tmp_path / 'src/kernel.cc'
    source.parent.mkdir(parents=True)
    source.write_text('void Kernel() {}\n', encoding='utf-8')
    build = tmp_path / '.workspace/build'
    build.mkdir(parents=True)
    database = build / 'compile_commands.json'
    database.write_text(
        json.dumps(
            [
                {
                    'directory': str(build),
                    'arguments': [
                        'g++',
                        '-std=c++20',
                        '-c',
                        str(source),
                        '-o',
                        'kernel.o',
                    ],
                    'file': str(source),
                }
            ]
        ),
        encoding='utf-8',
    )
    monkeypatch.setattr(ast_artifact, 'ClangAstFrontend', _FakeFrontend)
    monkeypatch.setattr(
        ast_artifact,
        'resolve_source_revision',
        lambda source, project_root: SourceRevision(
            repository=project_root,
            commit='1' * 40,
        ),
    )
    return source, database, _profile(tmp_path)


def test_ast_artifact_builds_and_recovers_from_compile_database(
    tmp_path, monkeypatch
):
    source, database, profile = _context(tmp_path, monkeypatch)

    first = prepare_ast_artifact(
        project_root=tmp_path,
        source=source,
        profile=profile,
        entry='Kernel',
        compile_database=database,
    )
    second = prepare_ast_artifact(
        project_root=tmp_path,
        source=source,
        profile=profile,
        entry='Kernel',
        compile_database=database,
    )
    manifest = json.loads(first.manifest.read_text())

    assert first.artifact_id == second.artifact_id
    assert first.ast_sha256 == second.ast_sha256
    assert first.node_count == 3
    assert manifest['command']['input_kind'] == 'compile-database'
    assert manifest['source']['commit'] == '1' * 40
    assert manifest['profile']['fingerprint'] == 'a' * 64


def test_ast_artifact_accepts_normalized_command_input(tmp_path, monkeypatch):
    source, _, profile = _context(tmp_path, monkeypatch)
    command = tmp_path / '.workspace/normalized.json'
    command.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'directory': '.workspace',
                'source': 'src/kernel.cc',
                'arguments': [
                    str(profile.clang),
                    '-fsyntax-only',
                    '-Xclang',
                    '-ast-dump=json',
                    str(source),
                ],
                'profile_id': profile.profile_id,
                'profile_fingerprint': profile.fingerprint,
            }
        ),
        encoding='utf-8',
    )

    bundle = prepare_ast_artifact(
        project_root=tmp_path,
        source=source,
        profile=profile,
        normalized_command=command,
    )
    manifest = json.loads(bundle.manifest.read_text())

    assert manifest['command']['input_kind'] == 'normalized-command'
    assert manifest['entry'] is None


def test_ast_artifact_rejects_unwrapped_clang_ast_flag(tmp_path, monkeypatch):
    source, _, profile = _context(tmp_path, monkeypatch)
    command = tmp_path / '.workspace/normalized.json'
    command.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'directory': '.workspace',
                'source': 'src/kernel.cc',
                'arguments': [
                    str(profile.clang),
                    '-fsyntax-only',
                    '-ast-dump=json',
                    str(source),
                ],
                'profile_id': profile.profile_id,
                'profile_fingerprint': profile.fingerprint,
            }
        ),
        encoding='utf-8',
    )

    with pytest.raises(AstArtifactError, match='-Xclang -ast-dump=json'):
        prepare_ast_artifact(
            project_root=tmp_path,
            source=source,
            profile=profile,
            normalized_command=command,
        )


@pytest.mark.parametrize('changed_input', ['source', 'command'])
def test_ast_artifact_rejects_changed_inputs(
    tmp_path, monkeypatch, changed_input
):
    source, database, profile = _context(tmp_path, monkeypatch)
    bundle = prepare_ast_artifact(
        project_root=tmp_path,
        source=source,
        profile=profile,
        entry='Kernel',
        compile_database=database,
    )
    if changed_input == 'source':
        source.write_text('void Kernel() { int changed; }\n', encoding='utf-8')
    else:
        database.write_text('[]\n', encoding='utf-8')

    with pytest.raises(AstArtifactError, match='发生变化'):
        load_ast_artifact_bundle(
            directory=bundle.directory,
            project_root=tmp_path,
            profile=profile,
        )


def test_ast_artifact_content_id_rejects_coherent_ast_tamper(
    tmp_path, monkeypatch
):
    source, database, profile = _context(tmp_path, monkeypatch)
    bundle = prepare_ast_artifact(
        project_root=tmp_path,
        source=source,
        profile=profile,
        entry='Kernel',
        compile_database=database,
    )
    ast_value = json.loads(bundle.ast.read_text())
    ast_value['root']['children'].append(
        {'kind': 'OpaqueValueExpr', 'children': []}
    )
    bundle.ast.write_text(json.dumps(ast_value), encoding='utf-8')
    manifest = json.loads(bundle.manifest.read_text())
    manifest['ast']['sha256'] = _sha256(bundle.ast)
    manifest['ast']['node_count'] += 1
    bundle.manifest.write_text(json.dumps(manifest), encoding='utf-8')

    with pytest.raises(AstArtifactError, match='稳定身份'):
        load_ast_artifact_bundle(
            directory=bundle.directory,
            project_root=tmp_path,
            profile=profile,
        )
