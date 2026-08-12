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
import subprocess
import sys
from pathlib import Path

import pytest

from tools.phi_boundary_analyzer.cli import _build_commit


def run_cli(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            '-m',
            'tools.phi_boundary_analyzer.cli',
            *arguments,
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def source_line(path: Path, text: str) -> int:
    return next(
        line_number
        for line_number, line in enumerate(
            path.read_text(encoding='utf-8').splitlines(),
            start=1,
        )
        if text in line
    )


def test_help_lists_inventory_command_in_chinese():
    result = run_cli('--help')

    assert result.returncode == 0
    assert 'PHI 边界静态分析器' in result.stdout
    assert 'inventory' in result.stdout
    assert '检查一个明确的 Kernel 注册' in result.stdout
    assert 'parse' in result.stdout
    assert '重放一次 Clang 语义解析' in result.stdout
    assert 'target-check' in result.stdout
    assert '检查固定版本和单 Kernel 目标' in result.stdout
    assert 'run-create' in result.stdout
    assert '为外部 Agent 创建单 Kernel 分析运行' in result.stdout
    assert 'run-revise' in result.stdout
    assert 'run-list' in result.stdout
    assert '列出可恢复的单 Kernel 分析运行' in result.stdout
    assert 'run-status' in result.stdout
    assert 'run-target-check' in result.stdout
    assert 'run-source-read' in result.stdout
    assert 'run-input-describe' in result.stdout
    assert 'run-dependency-list' in result.stdout
    assert 'run-dependency-select' in result.stdout
    assert 'run-dependency-source-read' in result.stdout
    assert 'run-report-build' in result.stdout
    assert 'run-dependency-model' in result.stdout
    assert 'run-model-call-list' in result.stdout
    assert 'run-model-call-select' in result.stdout
    assert 'run-model-call-source-read' in result.stdout
    assert 'run-model-call-model' in result.stdout
    assert 'run-boundary-compose' in result.stdout
    assert 'run-boundary-condition-build' in result.stdout
    assert 'run-path-check' in result.stdout
    assert 'run-classify' in result.stdout


def test_unknown_command_returns_nonzero():
    result = run_cli('unknown-command')

    assert result.returncode != 0
    assert 'invalid choice' in result.stderr


def test_inventory_command_outputs_deterministic_json():
    fixture = Path('test/tools/phi_boundary_analyzer/fixtures/registrations.cu')
    result = run_cli(
        'inventory',
        '--source',
        str(fixture),
        '--kernel',
        'relu',
        '--backend',
        'GPU',
        '--layout',
        'ALL_LAYOUT',
        '--dtype',
        'float',
        '--format',
        'json',
    )

    assert result.returncode == 0
    payload = json.loads(result.stdout)
    ids = [item['inventory_id'] for item in payload['kernels']]
    assert ids == sorted(ids)
    assert len(payload['kernels']) == 1
    assert {item['kernel_name'] for item in payload['kernels']} == {'relu'}
    assert payload['kernels'][0]['dtype'] == 'float'
    assert payload['diagnostics'] == []


def test_inventory_command_rejects_missing_kernel_target():
    fixture = Path('test/tools/phi_boundary_analyzer/fixtures/registrations.cu')

    result = run_cli('inventory', '--source', str(fixture))

    assert result.returncode != 0
    assert '--kernel' in result.stderr


def test_inventory_command_rejects_unknown_kernel():
    fixture = Path('test/tools/phi_boundary_analyzer/fixtures/registrations.cu')

    result = run_cli(
        'inventory',
        '--source',
        str(fixture),
        '--kernel',
        'missing',
        '--backend',
        'GPU',
        '--layout',
        'ALL_LAYOUT',
        '--dtype',
        'float',
    )

    assert result.returncode == 2
    assert '目标 Kernel 注册匹配数为 0，期望 1' in result.stderr
    assert 'missing/GPU/ALL_LAYOUT/float' in result.stderr


def test_build_commit_reads_paddle_generated_version(tmp_path):
    version = tmp_path / 'paddle_inference_install_dir' / 'version.txt'
    version.parent.mkdir()
    version.write_text(
        'Paddle version: 3.5.0\n'
        'GIT COMMIT ID: 3058009c2d403d1bf3af3e49219de947699e6d68\n',
        encoding='utf-8',
    )

    assert _build_commit(tmp_path) == (
        '3058009c2d403d1bf3af3e49219de947699e6d68'
    )


def test_build_commit_rejects_conflicting_evidence(tmp_path):
    (tmp_path / '.phi-boundary-build-commit').write_text(
        '1111111111111111111111111111111111111111\n',
        encoding='utf-8',
    )
    version = tmp_path / 'paddle_inference_install_dir' / 'version.txt'
    version.parent.mkdir()
    version.write_text(
        'GIT COMMIT ID: 2222222222222222222222222222222222222222\n',
        encoding='utf-8',
    )

    with pytest.raises(ValueError, match='build commit 证据不一致'):
        _build_commit(tmp_path)


def prepare_parse_environment(tmp_path):
    original_root = tmp_path / 'original'
    source_root = tmp_path / 'worktree'
    relative_source = Path('paddle/phi/kernels/gpu/load_kernel.cu')
    original_source = original_root / relative_source
    mapped_source = source_root / relative_source
    original_source.parent.mkdir(parents=True)
    mapped_source.parent.mkdir(parents=True)
    original_source.write_text('void LoadKernel() {}\n', encoding='utf-8')
    mapped_source.write_text('void LoadKernel() {}\n', encoding='utf-8')
    subprocess.run(
        ['git', 'init', '-b', 'develop', str(source_root)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ['git', '-C', str(source_root), 'add', '.'],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            'git',
            '-C',
            str(source_root),
            '-c',
            'user.name=Test',
            '-c',
            'user.email=test@example.com',
            'commit',
            '-m',
            'fixture',
        ],
        check=True,
        capture_output=True,
    )
    source_commit = subprocess.run(
        ['git', '-C', str(source_root), 'rev-parse', 'HEAD'],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    clang = tmp_path / 'bin' / 'clang++-20'
    clang.parent.mkdir()
    clang.write_text(
        '#!/bin/sh\n'
        'if [ "$1" = "--version" ]; then\n'
        '  echo "Ubuntu clang version 20.1.2"\n'
        'else\n'
        '  echo \'{"kind":"TranslationUnitDecl",'
        '"inner":[{"kind":"FunctionDecl",'
        '"name":"LoadKernel",'
        '"type":{"qualType":"void ()"}}]}\'\n'
        'fi\n',
        encoding='utf-8',
    )
    clang.chmod(0o755)

    cuda_root = tmp_path / 'profile' / 'sysroot' / 'usr/local/cuda-12.8'
    include = cuda_root / 'include'
    (include / 'crt').mkdir(parents=True)
    (cuda_root / 'bin').mkdir()
    (include / 'cuda_runtime.h').write_text('', encoding='utf-8')
    (include / 'crt' / 'host_defines.h').write_text('', encoding='utf-8')
    (include / 'curand_mtgp32_kernel.h').write_text('', encoding='utf-8')
    package = tmp_path / 'profile' / 'packages' / 'cuda-headers.deb'
    package.parent.mkdir()
    package.write_bytes(b'cuda headers')
    manifest = tmp_path / 'profile' / 'manifest' / 'profile.json'
    manifest.parent.mkdir()
    manifest.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'profile_id': 'test-profile-v1',
                'clang': {
                    'path': str(clang),
                    'version': '20.1.2',
                },
                'cuda': {
                    'version': '12.8.2',
                    'root': '../sysroot/usr/local/cuda-12.8',
                },
                'paddle': {'commit': source_commit},
                'parse': {
                    'mode': 'clang-native-cuda-discovery',
                    'codegen': False,
                    'link': False,
                },
                'packages': [
                    {
                        'name': 'cuda-headers',
                        'version': '1',
                        'archive': '../packages/cuda-headers.deb',
                        'sha256': hashlib.sha256(
                            package.read_bytes()
                        ).hexdigest(),
                    }
                ],
            }
        ),
        encoding='utf-8',
    )

    build_dir = tmp_path / 'build'
    build_dir.mkdir()
    (build_dir / 'build.ninja').write_text('rule noop\n', encoding='utf-8')
    (build_dir / '.phi-boundary-build-commit').write_text(
        source_commit + '\n',
        encoding='utf-8',
    )
    (build_dir / 'compile_commands.json').write_text(
        json.dumps(
            [
                {
                    'directory': str(build_dir),
                    'arguments': [
                        '/usr/local/cuda/bin/nvcc',
                        '-std=c++17',
                        '-c',
                        str(original_source),
                    ],
                    'file': str(original_source),
                }
            ]
        ),
        encoding='utf-8',
    )
    return manifest, build_dir, mapped_source, source_root


def test_parse_command_outputs_recipe_and_ast_summary(tmp_path):
    manifest, build_dir, source, source_root = prepare_parse_environment(
        tmp_path
    )

    result = run_cli(
        'parse',
        '--profile',
        str(manifest),
        '--build-dir',
        str(build_dir),
        '--source',
        str(source),
        '--entry',
        'LoadKernel',
        '--source-root',
        str(source_root),
        '--cache-dir',
        str(tmp_path / 'cache'),
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload['recipe']['profile']['id'] == 'test-profile-v1'
    assert payload['recipe']['provenance'] == 'verified'
    assert payload['parse']['entry'] == 'LoadKernel'
    assert payload['parse']['entry_type'] == 'void ()'
    assert payload['parse']['ast_nodes'] == 2
    assert payload['parse']['from_cache'] is False
    assert payload['diagnostics'] == []


def test_parse_command_rejects_missing_build_commit(tmp_path):
    manifest, build_dir, source, source_root = prepare_parse_environment(
        tmp_path
    )
    (build_dir / '.phi-boundary-build-commit').unlink()

    result = run_cli(
        'parse',
        '--profile',
        str(manifest),
        '--build-dir',
        str(build_dir),
        '--source',
        str(source),
        '--entry',
        'LoadKernel',
        '--source-root',
        str(source_root),
        '--cache-dir',
        str(tmp_path / 'cache'),
    )

    assert result.returncode == 2
    assert 'build 元数据没有可验证的生成 commit' in result.stderr


def test_parse_command_rejects_profile_from_other_commit(tmp_path):
    manifest, build_dir, source, source_root = prepare_parse_environment(
        tmp_path
    )
    payload = json.loads(manifest.read_text(encoding='utf-8'))
    payload['paddle']['commit'] = '0' * 40
    manifest.write_text(json.dumps(payload), encoding='utf-8')

    result = run_cli(
        'parse',
        '--profile',
        str(manifest),
        '--build-dir',
        str(build_dir),
        '--source',
        str(source),
        '--entry',
        'LoadKernel',
        '--source-root',
        str(source_root),
        '--cache-dir',
        str(tmp_path / 'cache'),
    )

    assert result.returncode == 2
    assert 'profile commit 与源码 commit 不一致' in result.stderr
