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
from dataclasses import replace
from pathlib import Path

import pytest

from paddle_phi_analyzer.frontend.build_bundle import (
    BuildBundleError,
    load_build_bundle,
    prepare_build_bundle,
)
from paddle_phi_analyzer.frontend.clang_ast import (
    AstNode,
    AstUnit,
    SourceLocation,
)
from paddle_phi_analyzer.frontend.profile import HeaderProfile
from paddle_phi_analyzer.frontend.source_bundle import (
    SourceBundleError,
    load_source_bundle,
    prepare_source_bundle,
)
from paddle_phi_analyzer.frontend.workspace import AnalysisTarget

COMMIT = '1' * 40
SOURCE = Path('paddle/phi/kernels/gpu/load_kernel.cu')
PROTO = Path('paddle/phi/core/framework/framework.proto')
GENERATED = Path('generated/paddle/phi/core/framework/framework.pb.h')


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(
    tmp_path: Path,
) -> tuple[Path, Path, AnalysisTarget, HeaderProfile]:
    project_root = tmp_path
    paddle_root = project_root / '.workspace/paddle'
    source = paddle_root / SOURCE
    source.parent.mkdir(parents=True)
    source.write_text('void load_kernel() {}\n', encoding='utf-8')
    proto = paddle_root / PROTO
    proto.parent.mkdir(parents=True)
    proto.write_text(
        'syntax = "proto3";\npackage paddle.framework.proto;\n'
        'message VarType {}\n',
        encoding='utf-8',
    )
    target = AnalysisTarget(
        target_id='load-gpu-float',
        paddle_commit=COMMIT,
        kernel_name='load',
        backend='GPU',
        layout='ALL_LAYOUT',
        dtype='float',
        source=SOURCE,
        entry='phi::LoadKernel',
    )
    profile = HeaderProfile(
        profile_id='test-profile-v1',
        manifest_path=tmp_path / 'profile.json',
        clang=Path('/opt/llvm/bin/clang++'),
        clang_version='20.1.2',
        cuda_version='12.8.2',
        cuda_root=Path('/profiles/cuda-12.8'),
        paddle_commit=COMMIT,
        parse_mode='clang-native-cuda-discovery',
        fingerprint='2' * 64,
        include_dirs=(),
    )
    profile.manifest_path.write_text('{}\n', encoding='utf-8')
    run_directory = project_root / '.workspace/runs/test-run'
    run_directory.mkdir(parents=True)
    return paddle_root, run_directory, target, profile


def _prepare(tmp_path: Path):
    paddle_root, run_directory, target, profile = _fixture(tmp_path)
    bundle = prepare_build_bundle(
        run_directory=run_directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        profile=profile,
    )
    return paddle_root, run_directory, target, profile, bundle


def test_prepare_build_bundle_records_inputs_and_hashes(tmp_path):
    paddle_root, run_directory, target, profile, bundle = _prepare(tmp_path)

    manifest = json.loads(bundle.manifest.read_text(encoding='utf-8'))
    build = run_directory / 'build'
    assert manifest['run_id'] == 'test-run'
    assert manifest['target_id'] == target.target_id
    assert manifest['paddle_commit'] == COMMIT
    assert manifest['source_sha256'] == _sha256(paddle_root / SOURCE)
    assert manifest['generator']['input_sha256'] == _sha256(paddle_root / PROTO)
    assert manifest['generator']['output_sha256'] == _sha256(build / GENERATED)
    assert manifest['profile'] == {
        'id': profile.profile_id,
        'fingerprint': profile.fingerprint,
        'paddle_commit': COMMIT,
    }
    assert bundle.manifest_sha256 == _sha256(bundle.manifest)
    assert bundle.protoc_version.startswith('libprotoc ')
    assert (
        (build / 'build.ninja')
        .read_text(encoding='utf-8')
        .startswith('# Analysis-only')
    )


def test_build_manifest_matches_checked_in_schema_fields(tmp_path):
    _, _, _, _, bundle = _prepare(tmp_path)
    manifest = json.loads(bundle.manifest.read_text(encoding='utf-8'))
    schema = json.loads(
        Path(
            'schemas/phi-boundary/frontend/build-manifest-v1.schema.json'
        ).read_text(encoding='utf-8')
    )

    assert set(manifest) == set(schema['required'])
    assert set(manifest['profile']) == set(
        schema['properties']['profile']['required']
    )
    assert set(manifest['generator']) == set(
        schema['properties']['generator']['required']
    )


def test_prepare_build_bundle_rejects_profile_for_other_commit(tmp_path):
    paddle_root, run_directory, target, profile = _fixture(tmp_path)
    other_profile = replace(profile, paddle_commit='3' * 40)

    with pytest.raises(BuildBundleError, match='profile 与运行 commit 不一致'):
        prepare_build_bundle(
            run_directory=run_directory,
            paddle_root=paddle_root,
            target=target,
            paddle_commit=COMMIT,
            profile=other_profile,
        )


def test_prepare_build_bundle_rejects_missing_proto(tmp_path):
    paddle_root, run_directory, target, profile = _fixture(tmp_path)
    (paddle_root / PROTO).unlink()

    with pytest.raises(BuildBundleError, match='缺少 proto'):
        prepare_build_bundle(
            run_directory=run_directory,
            paddle_root=paddle_root,
            target=target,
            paddle_commit=COMMIT,
            profile=profile,
        )


def test_load_build_bundle_is_repeatable(tmp_path):
    paddle_root, run_directory, target, profile, bundle = _prepare(tmp_path)

    loaded = load_build_bundle(
        directory=run_directory / 'build',
        paddle_root=paddle_root,
        run_id='test-run',
        target=target,
        paddle_commit=COMMIT,
        profile=profile,
    )

    assert loaded == bundle


def test_load_build_bundle_rejects_modified_generated_header(tmp_path):
    paddle_root, run_directory, target, profile, _ = _prepare(tmp_path)
    (run_directory / 'build' / GENERATED).write_text(
        '// modified\n', encoding='utf-8'
    )

    with pytest.raises(BuildBundleError, match='发生变化'):
        load_build_bundle(
            directory=run_directory / 'build',
            paddle_root=paddle_root,
            run_id='test-run',
            target=target,
            paddle_commit=COMMIT,
            profile=profile,
        )


def test_load_build_bundle_rejects_unexpected_manifest_field(tmp_path):
    paddle_root, run_directory, target, profile, bundle = _prepare(tmp_path)
    manifest = json.loads(bundle.manifest.read_text(encoding='utf-8'))
    manifest['unexpected'] = True
    bundle.manifest.write_text(json.dumps(manifest), encoding='utf-8')

    with pytest.raises(BuildBundleError, match='字段集合无效'):
        load_build_bundle(
            directory=run_directory / 'build',
            paddle_root=paddle_root,
            run_id='test-run',
            target=target,
            paddle_commit=COMMIT,
            profile=profile,
        )


def test_source_bundle_records_ast_recipe_and_diagnostics(
    tmp_path, monkeypatch
):
    paddle_root, run_directory, target, profile, build_bundle = _prepare(
        tmp_path
    )

    class FakeFrontend:
        clang_version = 'Ubuntu clang version 20.1.2'
        environment = {'LANG': 'C.UTF-8'}

        def __init__(self, *, clang, cache_dir):
            self.clang = clang
            self.cache_dir = cache_dir

        def parse(self, command, *, filter_name, recipe):
            assert filter_name == 'phi::LoadKernel'
            arguments = (
                *command.arguments[:-1],
                '-Xclang',
                '-ast-dump-filter',
                '-Xclang',
                filter_name,
                command.arguments[-1],
            )
            return AstUnit(
                root=AstNode(
                    kind='FunctionDecl',
                    node_id='unstable-id',
                    name='LoadKernel',
                    type_name='void ()',
                    value=None,
                    opcode=None,
                    cast_kind=None,
                    value_category=None,
                    referenced_name=None,
                    referenced_kind=None,
                    has_else=False,
                    location=SourceLocation(
                        file=str(paddle_root / SOURCE), line=1, column=1
                    ),
                    children=(),
                ),
                source=command.source,
                command=arguments,
                from_cache=False,
                diagnostics='warning: fixture diagnostic\n',
            )

    monkeypatch.setattr(
        'paddle_phi_analyzer.frontend.source_bundle.ClangAstFrontend',
        FakeFrontend,
    )
    bundle = prepare_source_bundle(
        project_root=tmp_path,
        run_directory=run_directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        profile=profile,
        build_bundle=build_bundle,
    )

    source_dir = run_directory / 'source'
    manifest = json.loads(bundle.manifest.read_text(encoding='utf-8'))
    schema = json.loads(
        Path(
            'schemas/phi-boundary/frontend/source-manifest-v1.schema.json'
        ).read_text(encoding='utf-8')
    )
    assert bundle.ast_nodes == 1
    assert bundle.entry_type == 'void ()'
    assert set(manifest) == set(schema['required'])
    assert (source_dir / 'ast.json').is_file()
    assert (source_dir / 'parse-recipe.json').is_file()
    assert (source_dir / 'clang-diagnostics.txt').read_text(
        encoding='utf-8'
    ) == 'warning: fixture diagnostic\n'
    loaded = load_source_bundle(
        project_root=tmp_path,
        directory=source_dir,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        profile=profile,
        build_bundle=build_bundle,
    )
    assert loaded == bundle


def test_source_bundle_rejects_modified_ast(tmp_path, monkeypatch):
    paddle_root, run_directory, target, profile, build_bundle = _prepare(
        tmp_path
    )

    class FakeFrontend:
        clang_version = 'Ubuntu clang version 20.1.2'
        environment = {}

        def __init__(self, *, clang, cache_dir):
            pass

        def parse(self, command, *, filter_name, recipe):
            arguments = (
                *command.arguments[:-1],
                '-Xclang',
                '-ast-dump-filter',
                '-Xclang',
                filter_name,
                command.arguments[-1],
            )
            return AstUnit(
                root=AstNode(
                    kind='FunctionDecl',
                    node_id=None,
                    name='LoadKernel',
                    type_name='void ()',
                    value=None,
                    opcode=None,
                    cast_kind=None,
                    value_category=None,
                    referenced_name=None,
                    referenced_kind=None,
                    has_else=False,
                    location=None,
                    children=(),
                ),
                source=command.source,
                command=arguments,
                from_cache=False,
            )

    monkeypatch.setattr(
        'paddle_phi_analyzer.frontend.source_bundle.ClangAstFrontend',
        FakeFrontend,
    )
    prepare_source_bundle(
        project_root=tmp_path,
        run_directory=run_directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        profile=profile,
        build_bundle=build_bundle,
    )
    (run_directory / 'source/ast.json').write_text('{}\n', encoding='utf-8')

    with pytest.raises(SourceBundleError, match='AST文件缺失或发生变化'):
        load_source_bundle(
            project_root=tmp_path,
            directory=run_directory / 'source',
            paddle_root=paddle_root,
            target=target,
            paddle_commit=COMMIT,
            profile=profile,
            build_bundle=build_bundle,
        )


def test_source_bundle_matches_entry_type_across_overloads(
    tmp_path, monkeypatch
):
    paddle_root, run_directory, target, profile, build_bundle = _prepare(
        tmp_path
    )
    target = replace(target, entry_type='void (float)')

    class FakeFrontend:
        clang_version = 'Ubuntu clang version 20.1.2'
        environment = {}

        def __init__(self, *, clang, cache_dir):
            pass

        def parse(self, command, *, filter_name, recipe):
            arguments = (
                *command.arguments[:-1],
                '-Xclang',
                '-ast-dump-filter',
                '-Xclang',
                filter_name,
                command.arguments[-1],
            )

            def function(type_name):
                return AstNode(
                    kind='FunctionDecl',
                    node_id=None,
                    name='LoadKernel',
                    type_name=type_name,
                    value=None,
                    opcode=None,
                    cast_kind=None,
                    value_category=None,
                    referenced_name=None,
                    referenced_kind=None,
                    has_else=False,
                    location=None,
                    children=(),
                )

            return AstUnit(
                root=AstNode(
                    kind='TranslationUnitDecl',
                    node_id=None,
                    name=None,
                    type_name=None,
                    value=None,
                    opcode=None,
                    cast_kind=None,
                    value_category=None,
                    referenced_name=None,
                    referenced_kind=None,
                    has_else=False,
                    location=None,
                    children=(function('void (int)'), function('void (float)')),
                ),
                source=command.source,
                command=arguments,
                from_cache=False,
            )

    monkeypatch.setattr(
        'paddle_phi_analyzer.frontend.source_bundle.ClangAstFrontend',
        FakeFrontend,
    )
    bundle = prepare_source_bundle(
        project_root=tmp_path,
        run_directory=run_directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        profile=profile,
        build_bundle=build_bundle,
    )

    loaded = load_source_bundle(
        project_root=tmp_path,
        directory=run_directory / 'source',
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        profile=profile,
        build_bundle=build_bundle,
    )
    assert bundle.entry_type == 'void (float)'
    assert loaded.entry_type == 'void (float)'
