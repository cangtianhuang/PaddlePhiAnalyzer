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

from dataclasses import replace
from pathlib import Path

import pytest

from paddle_phi_analyzer.frontend.compile_db import (
    CompileCommand,
    NormalizedCommand,
)
from paddle_phi_analyzer.frontend.profile import HeaderProfile
from paddle_phi_analyzer.frontend.recipe import (
    ParseRecipeError,
    create_parse_recipe,
)


def make_inputs(tmp_path):
    source_root = tmp_path / 'worktree'
    original_root = tmp_path / 'original'
    relative_source = Path('paddle/phi/kernels/gpu/load_kernel.cu')
    source = source_root / relative_source
    original_source = original_root / relative_source
    source.parent.mkdir(parents=True)
    original_source.parent.mkdir(parents=True)
    source.write_text('void LoadKernel() {}\n', encoding='utf-8')
    original_source.write_text('void LoadKernel() {}\n', encoding='utf-8')

    build_dir = tmp_path / 'build'
    generated_include = build_dir / 'generated'
    generated_include.mkdir(parents=True)
    (build_dir / 'build.ninja').write_text('ninja_required_version = 1.3\n')

    manifest = tmp_path / 'profile' / 'manifest' / 'profile.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{}\n', encoding='utf-8')
    clang = tmp_path / 'clang++-20'
    clang.write_text('', encoding='utf-8')
    cuda_root = tmp_path / 'cuda-12.8'
    cuda_root.mkdir()
    profile = HeaderProfile(
        profile_id='profile-v1',
        manifest_path=manifest,
        clang=clang,
        clang_version='20.1.2',
        cuda_version='12.8.2',
        cuda_root=cuda_root,
        paddle_commit='1' * 40,
        parse_mode='clang-native-cuda-discovery',
        fingerprint='profile-sha256',
        include_dirs=(),
    )
    raw = CompileCommand(
        directory=build_dir,
        source=original_source,
        arguments=('nvcc', '-c', str(original_source)),
    )
    normalized = NormalizedCommand(
        directory=build_dir,
        source=source,
        arguments=(
            str(clang),
            '-fsyntax-only',
            f'-I{generated_include}',
            str(source),
        ),
        diagnostics=(),
        profile_id=profile.profile_id,
        profile_fingerprint=profile.fingerprint,
    )
    return {
        'raw_command': raw,
        'normalized_command': normalized,
        'profile': profile,
        'clang_version': 'Ubuntu clang version 20.1.2',
        'build_dir': build_dir,
        'compdb_fingerprint': 'compdb-sha256',
        'compdb_origin': 'compile_commands.json',
        'entry': 'LoadKernel',
        'original_source_root': original_root,
        'source_root': source_root,
        'source_commit': '1' * 40,
        'build_commit': '1' * 40,
        'environment': {
            'HOME': '/tmp/home',
            'LANG': 'C.UTF-8',
        },
    }


def test_parse_recipe_is_deterministic_and_records_inputs(tmp_path):
    inputs = make_inputs(tmp_path)

    first = create_parse_recipe(**inputs)
    second = create_parse_recipe(**inputs)

    assert first.fingerprint == second.fingerprint
    assert first.to_dict() == second.to_dict()
    assert first.provenance == 'verified'
    assert first.provenance_issues == ()
    assert first.to_dict() == {
        'schema_version': 1,
        'fingerprint': first.fingerprint,
        'source': str(inputs['normalized_command'].source),
        'source_sha256': first.source_sha256,
        'entry': 'LoadKernel',
        'source_root_mapping': {
            'original': str(inputs['original_source_root']),
            'mapped': str(inputs['source_root']),
        },
        'source_commit': '1' * 40,
        'build': {
            'directory': str(inputs['build_dir']),
            'commit': '1' * 40,
            'build_ninja_sha256': first.build_ninja_sha256,
            'compdb_sha256': 'compdb-sha256',
            'compdb_origin': 'compile_commands.json',
        },
        'commands': {
            'raw_sha256': first.raw_command_sha256,
            'normalized_sha256': first.normalized_command_sha256,
        },
        'profile': {
            'id': 'profile-v1',
            'manifest': str(inputs['profile'].manifest_path),
            'fingerprint': 'profile-sha256',
            'paddle_commit': '1' * 40,
        },
        'clang_version': 'Ubuntu clang version 20.1.2',
        'environment': {
            'HOME': '/tmp/home',
            'LANG': 'C.UTF-8',
        },
        'provenance': 'verified',
        'provenance_issues': [],
    }


def test_parse_recipe_rejects_missing_generated_include(tmp_path):
    inputs = make_inputs(tmp_path)
    generated_include = inputs['build_dir'] / 'generated'
    generated_include.rmdir()

    with pytest.raises(ParseRecipeError, match='编译参数引用的目录不存在'):
        create_parse_recipe(**inputs)


@pytest.mark.parametrize(
    ('input_path', 'message'),
    (
        ('build', 'build.ninja 不存在'),
        ('profile', 'profile manifest 不存在'),
    ),
)
def test_parse_recipe_rejects_missing_required_evidence(
    tmp_path,
    input_path,
    message,
):
    inputs = make_inputs(tmp_path)
    if input_path == 'build':
        path = inputs['build_dir'] / 'build.ninja'
    else:
        path = inputs['profile'].manifest_path
    path.unlink()

    with pytest.raises(ParseRecipeError, match=message):
        create_parse_recipe(**inputs)


def test_parse_recipe_rejects_wrong_source_root_mapping(tmp_path):
    inputs = make_inputs(tmp_path)
    inputs['original_source_root'] = tmp_path / 'wrong-original-root'

    with pytest.raises(ParseRecipeError, match='原始源码不在指定根目录'):
        create_parse_recipe(**inputs)


def test_parse_recipe_rejects_missing_build_commit(tmp_path):
    inputs = make_inputs(tmp_path)
    inputs['build_commit'] = None

    with pytest.raises(ParseRecipeError, match='build 元数据'):
        create_parse_recipe(**inputs)


def test_parse_recipe_rejects_mismatched_build_commit(tmp_path):
    inputs = make_inputs(tmp_path)
    inputs['build_commit'] = '2' * 40

    with pytest.raises(ParseRecipeError, match='build commit'):
        create_parse_recipe(**inputs)


def test_parse_recipe_rejects_mismatched_profile_commit(tmp_path):
    inputs = make_inputs(tmp_path)
    inputs['profile'] = replace(
        inputs['profile'],
        paddle_commit='2' * 40,
    )

    with pytest.raises(ParseRecipeError, match='profile commit'):
        create_parse_recipe(**inputs)
