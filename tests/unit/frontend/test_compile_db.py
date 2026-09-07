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
from pathlib import Path

from paddle_phi_analyzer.frontend import compile_db
from paddle_phi_analyzer.frontend.compile_db import (
    CompileCommand,
    cuda_device_syntax_command,
    load_compilation_database,
    normalize_compile_command,
    normalize_nvcc_command,
    remap_compile_command,
)
from paddle_phi_analyzer.frontend.profile import HeaderProfile


def header_profile(tmp_path):
    return HeaderProfile(
        profile_id='clang20-cuda12.8-base-v1',
        manifest_path=tmp_path / 'profile.json',
        clang=Path('/opt/llvm/bin/clang++'),
        clang_version='20.1.2',
        cuda_version='12.8.2',
        cuda_root=Path('/profiles/cuda-12.8'),
        paddle_commit='1' * 40,
        parse_mode='clang-native-cuda-discovery',
        fingerprint='profile-sha256',
        include_dirs=(Path('/profiles/cudnn/include'),),
    )


def test_load_compilation_database_supports_command_and_arguments(tmp_path):
    source_a = tmp_path / 'a.cu'
    source_b = tmp_path / 'b.cu'
    database = tmp_path / 'compile_commands.json'
    database.write_text(
        json.dumps(
            [
                {
                    'directory': str(tmp_path),
                    'command': 'nvcc -DVALUE=1 -c a.cu -o a.o',
                    'file': 'a.cu',
                },
                {
                    'directory': str(tmp_path),
                    'arguments': ['nvcc', '-DVALUE=2', '-c', 'b.cu'],
                    'file': 'b.cu',
                },
            ]
        ),
        encoding='utf-8',
    )

    commands = load_compilation_database(tmp_path).commands

    assert commands[source_a].arguments == (
        'nvcc',
        '-DVALUE=1',
        '-c',
        'a.cu',
        '-o',
        'a.o',
    )
    assert commands[source_b].arguments == (
        'nvcc',
        '-DVALUE=2',
        '-c',
        'b.cu',
    )


def test_normalize_nvcc_command_is_clang_syntax_only(tmp_path):
    source = tmp_path / 'kernel.cu'
    command = CompileCommand(
        directory=tmp_path,
        source=source,
        arguments=(
            '/usr/bin/ccache',
            '/usr/local/cuda/bin/nvcc',
            '-I/include/path',
            '-isystem',
            '/system/include',
            '-DGOOGLE_CUDA=1',
            '-DCUDA_TOOLKIT_ROOT_DIR="/usr/local/cuda"',
            '-DCUDA_VERSION_MAJOR="13"',
            '-DCUDA_VERSION_MINOR="2"',
            '-I/usr/local/cuda/include',
            '-I/project/third_party/cccl/libcudacxx/include',
            '-std=c++17',
            '-Xcompiler=-mavx',
            '-gencode',
            'arch=compute_80,code=sm_80',
            '--cudart',
            'shared',
            '-Wno-deprecated-gpu-targets',
            '-O3',
            '-MD',
            '-MT',
            'kernel.cu.o',
            '-MF',
            'kernel.cu.o.d',
            '-x',
            'cu',
            '-c',
            str(source),
            '-o',
            'kernel.cu.o',
        ),
    )

    normalized = normalize_nvcc_command(
        command,
        profile=header_profile(tmp_path),
    )

    assert normalized.arguments[0] == '/opt/llvm/bin/clang++'
    assert '-I/include/path' in normalized.arguments
    system_index = normalized.arguments.index('/system/include')
    assert normalized.arguments[system_index - 1] == '-isystem'
    assert '-DGOOGLE_CUDA=1' in normalized.arguments
    assert (
        '-DCUDA_TOOLKIT_ROOT_DIR="/profiles/cuda-12.8"' in normalized.arguments
    )
    assert '-DCUDA_VERSION_MAJOR="12"' in normalized.arguments
    assert '-DCUDA_VERSION_MINOR="8"' in normalized.arguments
    assert '-I/usr/local/cuda/include' not in normalized.arguments
    assert (
        '-I/project/third_party/cccl/libcudacxx/include' in normalized.arguments
    )
    assert '-std=c++17' in normalized.arguments
    assert '-mavx' in normalized.arguments
    assert '-fsyntax-only' in normalized.arguments
    assert '--cuda-host-only' in normalized.arguments
    assert '-nocudainc' not in normalized.arguments
    assert '-nocudalib' in normalized.arguments
    assert '-include' not in normalized.arguments
    assert '--cuda-path=/profiles/cuda-12.8' in normalized.arguments
    vendor_index = normalized.arguments.index('/profiles/cudnn/include')
    assert normalized.arguments[vendor_index - 1] == '-isystem'
    assert '--no-cuda-version-check' not in normalized.arguments
    assert '-ast-dump=json' in normalized.arguments
    assert str(source) == normalized.arguments[-1]
    assert '-c' not in normalized.arguments
    assert '-o' not in normalized.arguments
    assert '-gencode' not in normalized.arguments
    assert 'kernel.cu.o' not in normalized.arguments
    assert normalized.diagnostics == ()
    assert normalized.profile_id == 'clang20-cuda12.8-base-v1'
    assert normalized.profile_fingerprint == 'profile-sha256'


def test_cuda_device_syntax_command_keeps_syntax_only_dump(tmp_path):
    source = tmp_path / 'kernel.cu'
    command = CompileCommand(
        directory=tmp_path,
        source=source,
        arguments=('nvcc', '-std=c++17', '-c', str(source), '-o', 'kernel.o'),
    )
    profile = header_profile(tmp_path)

    host = normalize_nvcc_command(command, profile=profile)
    device = cuda_device_syntax_command(host)
    clang = normalize_compile_command(
        CompileCommand(
            directory=tmp_path,
            source=source,
            arguments=('clang++', '-std=c++17', '-c', str(source)),
        ),
        profile=profile,
    )
    clang_device = cuda_device_syntax_command(clang)

    assert device is not None
    assert clang_device is not None
    assert '--cuda-host-only' in host.arguments
    assert '--cuda-host-only' in clang.arguments
    assert '--cuda-device-only' in device.arguments
    assert '--cuda-device-only' in clang_device.arguments
    assert '--cuda-host-only' not in device.arguments
    assert '-fsyntax-only' in device.arguments
    assert '-ast-dump=json' in device.arguments
    assert '-c' not in device.arguments
    assert '-o' not in device.arguments
    assert device.arguments[0] == '/opt/llvm/bin/clang++'
    assert device.arguments[-1] == str(source)
    assert cuda_device_syntax_command(device) is None


def test_unknown_nvcc_flag_produces_diagnostic(tmp_path):
    source = tmp_path / 'kernel.cu'
    command = CompileCommand(
        directory=tmp_path,
        source=source,
        arguments=(
            'nvcc',
            '--mystery-nvcc-flag',
            '-c',
            str(source),
        ),
    )

    normalized = normalize_nvcc_command(
        command,
        profile=header_profile(tmp_path),
    )

    assert '--mystery-nvcc-flag' not in normalized.arguments
    assert len(normalized.diagnostics) == 1
    assert normalized.diagnostics[0].argument == '--mystery-nvcc-flag'
    assert '无法映射' in normalized.diagnostics[0].reason


def test_normalize_cxx_command_is_clang_ast_only(tmp_path):
    source = tmp_path / 'kernel.cc'
    command = CompileCommand(
        directory=tmp_path,
        source=source,
        arguments=(
            '/usr/bin/ccache',
            '/usr/bin/g++',
            '-I',
            str(tmp_path),
            '-DVALUE=1',
            '-std=c++20',
            '-O2',
            '-Wall',
            '-c',
            str(source),
            '-o',
            'kernel.o',
        ),
    )

    normalized = normalize_compile_command(
        command, profile=header_profile(tmp_path)
    )

    assert normalized.arguments[0] == '/opt/llvm/bin/clang++'
    assert '-fsyntax-only' in normalized.arguments
    assert '-ast-dump=json' in normalized.arguments
    assert '-DVALUE=1' in normalized.arguments
    assert '-std=c++20' in normalized.arguments
    assert '-c' not in normalized.arguments
    assert '-o' not in normalized.arguments
    assert '-O2' not in normalized.arguments
    assert normalized.arguments[-1] == str(source.resolve())
    assert normalized.diagnostics == ()


def test_load_compilation_database_reads_ninja_metadata(tmp_path, monkeypatch):
    source = tmp_path / 'kernel.cu'
    payload = json.dumps(
        [
            {
                'directory': str(tmp_path),
                'command': f'nvcc -c {source} -o kernel.cu.o',
                'file': str(source),
            }
        ]
    )
    calls = []

    def fake_run(*arguments, **keywords):
        calls.append((arguments, keywords))
        return subprocess.CompletedProcess(
            args=arguments[0],
            returncode=0,
            stdout=payload,
            stderr='',
        )

    monkeypatch.setattr(compile_db.subprocess, 'run', fake_run)

    commands = load_compilation_database(tmp_path).commands

    assert commands[source].source == source
    assert calls[0][0][0] == ['ninja', '-C', str(tmp_path), '-t', 'compdb']
    assert calls[0][1]['check'] is True
    assert calls[0][1]['capture_output'] is True
    assert calls[0][1]['text'] is True


def test_load_compilation_database_keeps_payload_fingerprint(tmp_path):
    source = tmp_path / 'kernel.cu'
    payload = json.dumps(
        [
            {
                'directory': str(tmp_path),
                'arguments': ['nvcc', '-c', str(source)],
                'file': str(source),
            }
        ]
    )
    (tmp_path / 'compile_commands.json').write_text(payload, encoding='utf-8')

    database = load_compilation_database(tmp_path)

    assert database.origin == 'compile_commands.json'
    assert database.commands[source].source == source
    assert database.fingerprint == hashlib.sha256(payload.encode()).hexdigest()


def test_remap_compile_command_prefers_mapped_source_root(tmp_path):
    original_root = tmp_path / 'original'
    source_root = tmp_path / 'worktree'
    relative_source = Path('paddle/phi/kernels/gpu/load_kernel.cu')
    original_source = original_root / relative_source
    mapped_source = source_root / relative_source
    command = CompileCommand(
        directory=tmp_path / 'build',
        source=original_source,
        arguments=(
            '/usr/bin/ccache',
            '/usr/local/cuda/bin/nvcc',
            f'-I{original_root}',
            '-c',
            str(original_source),
        ),
    )

    mapped = remap_compile_command(
        command,
        original_source_root=original_root,
        source_root=source_root,
    )

    nvcc_index = mapped.arguments.index('/usr/local/cuda/bin/nvcc')
    assert mapped.arguments[nvcc_index + 1] == f'-I{source_root.resolve()}'
    assert mapped.source == mapped_source.resolve()
    assert str(mapped_source.resolve()) in mapped.arguments
    assert str(original_source) not in mapped.arguments
