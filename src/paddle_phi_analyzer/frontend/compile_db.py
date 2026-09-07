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
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .profile import HeaderProfile


@dataclass(frozen=True)
class CompileCommand:
    directory: Path
    source: Path
    arguments: tuple[str, ...]


@dataclass(frozen=True)
class CompilationDatabase:
    commands: dict[Path, CompileCommand]
    fingerprint: str
    origin: str


@dataclass(frozen=True)
class CommandDiagnostic:
    argument: str
    reason: str


@dataclass(frozen=True)
class NormalizedCommand:
    directory: Path
    source: Path
    arguments: tuple[str, ...]
    diagnostics: tuple[CommandDiagnostic, ...]
    profile_id: str | None = None
    profile_fingerprint: str | None = None


def _resolve_source(directory: Path, source: str) -> Path:
    source_path = Path(source)
    if not source_path.is_absolute():
        source_path = directory / source_path
    return source_path.resolve()


def _parse_entry(entry: dict[str, Any]) -> CompileCommand:
    directory = Path(entry['directory']).resolve()
    source = _resolve_source(directory, entry['file'])
    if 'arguments' in entry:
        arguments = tuple(str(item) for item in entry['arguments'])
    else:
        arguments = tuple(shlex.split(entry['command']))
    return CompileCommand(
        directory=directory,
        source=source,
        arguments=arguments,
    )


def _commands_from_payload(payload: Any) -> dict[Path, CompileCommand]:
    if not isinstance(payload, list):
        raise ValueError('编译数据库顶层必须是 JSON 数组')

    commands: dict[Path, CompileCommand] = {}
    for entry in payload:
        if not isinstance(entry, dict):
            raise ValueError('编译数据库条目必须是 JSON 对象')
        command = _parse_entry(entry)
        commands[command.source] = command
    return commands


def _database_from_text(payload: str, origin: str) -> CompilationDatabase:
    return CompilationDatabase(
        commands=_commands_from_payload(json.loads(payload)),
        fingerprint=hashlib.sha256(payload.encode()).hexdigest(),
        origin=origin,
    )


def load_ninja_compdb_evidence(build_dir: Path) -> CompilationDatabase:
    result = subprocess.run(
        ['ninja', '-C', str(build_dir), '-t', 'compdb'],
        check=True,
        capture_output=True,
        text=True,
    )
    return _database_from_text(result.stdout, 'ninja -t compdb')


def load_compilation_database(build_dir: Path) -> CompilationDatabase:
    compile_commands = build_dir / 'compile_commands.json'
    if compile_commands.is_file():
        return _database_from_text(
            compile_commands.read_text(encoding='utf-8'),
            'compile_commands.json',
        )
    return load_ninja_compdb_evidence(build_dir)


def remap_compile_command(
    command: CompileCommand,
    *,
    original_source_root: Path,
    source_root: Path,
) -> CompileCommand:
    original_source_root = original_source_root.resolve()
    source_root = source_root.resolve()
    try:
        relative_source = command.source.resolve().relative_to(
            original_source_root
        )
    except ValueError as error:
        raise ValueError(f'原始源码不在指定根目录：{command.source}') from error
    mapped_source = (source_root / relative_source).resolve()
    nvcc_index = next(
        (
            index
            for index, argument in enumerate(command.arguments)
            if Path(argument).name == 'nvcc'
        ),
        None,
    )
    if nvcc_index is None:
        raise ValueError('编译命令中未找到 nvcc')

    arguments = list(command.arguments)
    arguments.insert(nvcc_index + 1, f'-I{source_root}')
    arguments = [
        str(mapped_source) if argument == str(command.source) else argument
        for argument in arguments
    ]
    return CompileCommand(
        directory=command.directory,
        source=mapped_source,
        arguments=tuple(arguments),
    )


def _append_xcompiler_argument(
    value: str,
    normalized: list[str],
) -> None:
    for argument in value.split(','):
        argument = argument.strip()
        if not argument or argument == '-fPIC' or argument.startswith('-W'):
            continue
        normalized.append(argument)


def _is_conflicting_cuda_include(value: str) -> bool:
    normalized = value.replace('\\', '/')
    return normalized == '/usr/local/cuda' or normalized.startswith(
        '/usr/local/cuda/'
    )


def _profile_define(value: str, profile: HeaderProfile) -> str:
    name, separator, _ = value.partition('=')
    if not separator:
        return value
    cuda_version = profile.cuda_version.split('.')
    replacements = {
        'CUDA_TOOLKIT_ROOT_DIR': f'"{profile.cuda_root}"',
        'CUDA_VERSION_MAJOR': f'"{cuda_version[0]}"',
        'CUDA_VERSION_MINOR': f'"{cuda_version[1]}"',
    }
    replacement = replacements.get(name)
    if replacement is None:
        return value
    return f'{name}={replacement}'


def normalize_nvcc_command(
    command: CompileCommand,
    *,
    profile: HeaderProfile,
) -> NormalizedCommand:
    arguments = command.arguments
    nvcc_index = next(
        (
            index
            for index, argument in enumerate(arguments)
            if Path(argument).name == 'nvcc'
        ),
        None,
    )
    if nvcc_index is None:
        raise ValueError('编译命令中未找到 nvcc')

    normalized = [
        str(profile.clang),
        '-x',
        'cuda',
        '--cuda-host-only',
        f'--cuda-path={profile.cuda_root}',
        '-nocudalib',
        '-fsyntax-only',
        '-Xclang',
        '-ast-dump=json',
        '-Xclang',
        '-detailed-preprocessing-record',
    ]
    for include_dir in profile.include_dirs:
        normalized.extend(('-isystem', str(include_dir)))
    diagnostics: list[CommandDiagnostic] = []
    index = nvcc_index + 1

    paired_preserved = {'-iquote', '-include', '-U'}
    paired_dropped = {
        '-o',
        '-MT',
        '-MF',
        '-gencode',
        '--generate-code',
        '--cudart',
        '-Xfatbin',
        '-Xptxas',
        '--compiler-options',
        '-arch',
        '-code',
    }
    single_dropped = {
        '-c',
        '-MD',
        '-MMD',
        '-MP',
        '-w',
        '-forward-unknown-to-host-compiler',
        '--expt-relaxed-constexpr',
        '--expt-extended-lambda',
        '--use_fast_math',
        '-lineinfo',
    }

    while index < len(arguments):
        argument = arguments[index]

        if argument in {'-I', '-isystem'}:
            if index + 1 >= len(arguments):
                diagnostics.append(
                    CommandDiagnostic(argument, '参数缺少对应值')
                )
                break
            value = arguments[index + 1]
            if not _is_conflicting_cuda_include(value):
                normalized.extend((argument, value))
            index += 2
            continue

        if argument == '-D':
            if index + 1 >= len(arguments):
                diagnostics.append(
                    CommandDiagnostic(argument, '参数缺少对应值')
                )
                break
            normalized.extend(
                (argument, _profile_define(arguments[index + 1], profile))
            )
            index += 2
            continue

        if argument in paired_preserved:
            if index + 1 >= len(arguments):
                diagnostics.append(
                    CommandDiagnostic(argument, '参数缺少对应值')
                )
                break
            normalized.extend((argument, arguments[index + 1]))
            index += 2
            continue

        if argument in paired_dropped:
            if index + 1 >= len(arguments):
                diagnostics.append(
                    CommandDiagnostic(argument, '参数缺少对应值')
                )
                break
            index += 2
            continue

        if argument == '-x':
            index += 2
            continue

        if argument == '-Xcompiler':
            if index + 1 >= len(arguments):
                diagnostics.append(
                    CommandDiagnostic(argument, '参数缺少对应值')
                )
                break
            _append_xcompiler_argument(arguments[index + 1], normalized)
            index += 2
            continue

        if argument.startswith('-Xcompiler='):
            _append_xcompiler_argument(argument.split('=', 1)[1], normalized)
            index += 1
            continue

        if argument in single_dropped or argument.startswith(('-O', '-W')):
            index += 1
            continue

        if argument.startswith('-I'):
            if not _is_conflicting_cuda_include(argument[2:]):
                normalized.append(argument)
            index += 1
            continue

        if argument.startswith('-D'):
            normalized.append(f'-D{_profile_define(argument[2:], profile)}')
            index += 1
            continue

        if argument.startswith(
            (
                '-U',
                '-std=',
                '--std=',
                '-m',
                '-f',
            )
        ):
            normalized.append(argument.replace('--std=', '-std=', 1))
            index += 1
            continue

        if argument.startswith(
            (
                '--generate-code=',
                '--cudart=',
                '-gencode=',
                '-Xfatbin=',
                '-Xptxas=',
            )
        ):
            index += 1
            continue

        argument_path = Path(argument)
        if (
            argument_path == command.source
            or argument_path.name == command.source.name
        ):
            index += 1
            continue

        diagnostics.append(
            CommandDiagnostic(argument, 'NVCC 参数无法映射到 Clang 纯语法命令')
        )
        index += 1

    normalized.append(str(command.source))
    return NormalizedCommand(
        directory=command.directory,
        source=command.source,
        arguments=tuple(normalized),
        diagnostics=tuple(diagnostics),
        profile_id=profile.profile_id,
        profile_fingerprint=profile.fingerprint,
    )


def _compiler_index(arguments: tuple[str, ...]) -> int | None:
    compiler_names = {
        'c++',
        'cc',
        'clang',
        'clang++',
        'gcc',
        'g++',
    }
    return next(
        (
            index
            for index, argument in enumerate(arguments)
            if Path(argument).name in compiler_names
        ),
        None,
    )


def _is_source_argument(argument: str, *, command: CompileCommand) -> bool:
    path = Path(argument)
    if not path.is_absolute():
        path = command.directory / path
    return path.resolve() == command.source.resolve()


def normalize_clang_command(
    command: CompileCommand,
    *,
    profile: HeaderProfile,
) -> NormalizedCommand:
    """Normalize a C/C++ compile command into a Clang AST-only command."""
    compiler_index = _compiler_index(command.arguments)
    if compiler_index is None:
        raise ValueError('编译命令中未找到 C/C++ 编译器')
    language = None
    for index, argument in enumerate(command.arguments):
        if argument == '-x' and index + 1 < len(command.arguments):
            language = command.arguments[index + 1]
    is_cuda = command.source.suffix.lower() == '.cu' or language in {
        'cu',
        'cuda',
    }
    normalized = [str(profile.clang)]
    if is_cuda:
        normalized.extend(
            (
                '-x',
                'cuda',
                '--cuda-host-only',
                f'--cuda-path={profile.cuda_root}',
                '-nocudalib',
            )
        )
        for include_dir in profile.include_dirs:
            normalized.extend(('-isystem', str(include_dir)))
    normalized.extend(
        (
            '-fsyntax-only',
            '-Xclang',
            '-ast-dump=json',
            '-Xclang',
            '-detailed-preprocessing-record',
        )
    )
    diagnostics: list[CommandDiagnostic] = []
    paired_preserved = {'-I', '-isystem', '-iquote', '-include', '-D', '-U'}
    paired_dropped = {'-o', '-MT', '-MF', '-MQ'}
    single_dropped = {
        '-c',
        '-S',
        '-E',
        '-MD',
        '-MMD',
        '-MP',
        '-MM',
        '-M',
        '-w',
    }
    index = compiler_index + 1
    while index < len(command.arguments):
        argument = command.arguments[index]
        if argument in paired_preserved:
            if index + 1 >= len(command.arguments):
                diagnostics.append(
                    CommandDiagnostic(argument, '参数缺少对应值')
                )
                break
            normalized.extend((argument, command.arguments[index + 1]))
            index += 2
            continue
        if argument in paired_dropped:
            if index + 1 >= len(command.arguments):
                diagnostics.append(
                    CommandDiagnostic(argument, '参数缺少对应值')
                )
                break
            index += 2
            continue
        if argument == '-x':
            if index + 1 >= len(command.arguments):
                diagnostics.append(
                    CommandDiagnostic(argument, '参数缺少对应值')
                )
                break
            index += 2
            continue
        if argument in single_dropped or argument.startswith(('-O', '-W')):
            index += 1
            continue
        if _is_source_argument(argument, command=command):
            index += 1
            continue
        if argument == '-pthread' or argument.startswith(
            ('-I', '-D', '-U', '-std=', '--std=', '-m', '-f')
        ):
            normalized.append(argument.replace('--std=', '-std=', 1))
            index += 1
            continue
        diagnostics.append(
            CommandDiagnostic(
                argument,
                'C/C++ 参数无法映射到 Clang 纯语法命令',
            )
        )
        index += 1
    normalized.append(str(command.source.resolve()))
    return NormalizedCommand(
        directory=command.directory.resolve(),
        source=command.source.resolve(),
        arguments=tuple(normalized),
        diagnostics=tuple(diagnostics),
        profile_id=profile.profile_id,
        profile_fingerprint=profile.fingerprint,
    )


def normalize_compile_command(
    command: CompileCommand,
    *,
    profile: HeaderProfile,
) -> NormalizedCommand:
    if any(Path(argument).name == 'nvcc' for argument in command.arguments):
        return normalize_nvcc_command(command, profile=profile)
    return normalize_clang_command(command, profile=profile)


def cuda_device_syntax_command(
    command: NormalizedCommand,
) -> NormalizedCommand | None:
    """Map a CUDA host-only syntax dump to a device-only syntax dump."""
    if '--cuda-host-only' not in command.arguments:
        return None
    arguments = tuple(
        '--cuda-device-only' if argument == '--cuda-host-only' else argument
        for argument in command.arguments
    )
    if arguments == command.arguments:
        return None
    return NormalizedCommand(
        directory=command.directory,
        source=command.source,
        arguments=arguments,
        diagnostics=command.diagnostics,
        profile_id=command.profile_id,
        profile_fingerprint=command.profile_fingerprint,
    )
