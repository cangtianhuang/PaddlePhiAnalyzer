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

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .compile_db import load_compilation_database, normalize_nvcc_command
from .profile import HeaderProfile
from .recipe import command_fingerprint
from .workspace import AnalysisTarget

BUILD_BUNDLE_SCHEMA_VERSION = 1
_PROTO = Path('paddle/phi/core/framework/framework.proto')
_GENERATED_HEADER = Path('paddle/phi/core/framework/framework.pb.h')
_MANIFEST_FIELDS = {
    'schema_version',
    'run_id',
    'target_id',
    'paddle_commit',
    'source',
    'source_sha256',
    'profile',
    'generator',
    'compile_database_sha256',
    'normalized_command_sha256',
    'build_ninja_sha256',
}
_PROFILE_FIELDS = {'id', 'fingerprint', 'paddle_commit'}
_GENERATOR_FIELDS = {
    'tool',
    'version',
    'input',
    'input_sha256',
    'output',
    'output_sha256',
}


class BuildBundleError(ValueError):
    pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )


def _sha256_value(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or re.fullmatch(r'[0-9a-f]{64}', value) is None
    ):
        raise BuildBundleError(f'build manifest 的 {field} 不是 SHA256')
    return value


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise BuildBundleError(f'build manifest 的 {field} 必须是非空字符串')
    return value


def _run_protoc(
    arguments: list[str], *, action: str
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            arguments,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or error.stdout or '').strip()
        suffix = f'：{detail}' if detail else ''
        raise BuildBundleError(f'protoc {action}失败{suffix}') from error


@dataclass(frozen=True)
class BuildBundle:
    directory: Path
    manifest: Path
    manifest_sha256: str
    compdb_fingerprint: str
    normalized_command_sha256: str
    generated_header_sha256: str
    protoc_version: str
    profile_id: str
    profile_fingerprint: str

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'compdb_fingerprint': self.compdb_fingerprint,
            'normalized_command_sha256': self.normalized_command_sha256,
            'generated_header_sha256': self.generated_header_sha256,
            'protoc_version': self.protoc_version,
            'profile_id': self.profile_id,
            'profile_fingerprint': self.profile_fingerprint,
        }


def prepare_build_bundle(
    *,
    run_directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    profile: HeaderProfile,
) -> BuildBundle:
    if profile.paddle_commit != paddle_commit:
        raise BuildBundleError('固定 profile 与运行 commit 不一致')
    directory = run_directory / 'build'
    if directory.exists():
        return load_build_bundle(
            directory=directory,
            paddle_root=paddle_root,
            run_id=run_directory.name,
            target=target,
            paddle_commit=paddle_commit,
            profile=profile,
        )

    protoc = os.environ.get('PADDLE_PHI_PROTOC') or shutil.which('protoc')
    if protoc is None:
        raise BuildBundleError('当前镜像中找不到 protoc')
    version = _run_protoc(
        [protoc, '--version'], action='版本检查'
    ).stdout.strip()
    if not version:
        raise BuildBundleError('protoc 没有返回版本信息')
    proto = paddle_root / _PROTO
    source = paddle_root / target.source
    if not proto.is_file():
        raise BuildBundleError(f'当前 commit 缺少 proto：{proto}')
    if not source.is_file():
        raise BuildBundleError(f'目标源码不存在：{source}')

    temporary = Path(tempfile.mkdtemp(prefix='.build.', dir=run_directory))
    try:
        generated = temporary / 'generated'
        generated.mkdir()
        _run_protoc(
            [
                protoc,
                f'--cpp_out={generated}',
                '-I',
                str(paddle_root),
                str(proto),
            ],
            action='生成头文件',
        )
        generated_header = generated / _GENERATED_HEADER
        if not generated_header.is_file():
            raise BuildBundleError(
                f'protoc 没有生成预期头文件：{generated_header}'
            )

        compile_commands = temporary / 'compile_commands.json'
        arguments = [
            'nvcc',
            '-std=c++17',
            '-DPADDLE_WITH_CUDA',
            f'-I{directory / "generated"}',
            f'-I{paddle_root}',
            '-c',
            str(source),
        ]
        _write_json(
            compile_commands,
            [
                {
                    'directory': str(directory),
                    'arguments': arguments,
                    'file': str(source),
                }
            ],
        )
        (temporary / '.phi-boundary-build-commit').write_text(
            paddle_commit + '\n', encoding='utf-8'
        )
        (temporary / 'build.ninja').write_text(
            '# Analysis-only build evidence; no build targets.\n',
            encoding='utf-8',
        )
        database = load_compilation_database(temporary)
        command = database.commands[source.resolve()]
        normalized = normalize_nvcc_command(command, profile=profile)
        if normalized.diagnostics:
            raise BuildBundleError('最小编译命令包含无法处理的参数')
        manifest_payload = {
            'schema_version': BUILD_BUNDLE_SCHEMA_VERSION,
            'run_id': run_directory.name,
            'target_id': target.target_id,
            'paddle_commit': paddle_commit,
            'source': target.source.as_posix(),
            'source_sha256': _sha256(source),
            'profile': {
                'id': profile.profile_id,
                'fingerprint': profile.fingerprint,
                'paddle_commit': profile.paddle_commit,
            },
            'generator': {
                'tool': str(Path(protoc).resolve()),
                'version': version,
                'input': _PROTO.as_posix(),
                'input_sha256': _sha256(proto),
                'output': ('generated/' + _GENERATED_HEADER.as_posix()),
                'output_sha256': _sha256(generated_header),
            },
            'compile_database_sha256': _sha256(compile_commands),
            'normalized_command_sha256': command_fingerprint(normalized),
            'build_ninja_sha256': _sha256(temporary / 'build.ninja'),
        }
        _write_json(temporary / 'build-manifest.json', manifest_payload)
        os.replace(temporary, directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    return load_build_bundle(
        directory=directory,
        paddle_root=paddle_root,
        run_id=run_directory.name,
        target=target,
        paddle_commit=paddle_commit,
        profile=profile,
    )


def load_build_bundle(
    *,
    directory: Path,
    paddle_root: Path,
    run_id: str,
    target: AnalysisTarget,
    paddle_commit: str,
    profile: HeaderProfile,
) -> BuildBundle:
    manifest = directory / 'build-manifest.json'
    try:
        payload: Any = json.loads(manifest.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        json.JSONDecodeError,
        OSError,
        UnicodeError,
    ) as error:
        raise BuildBundleError(
            f'build manifest 无法读取：{manifest}'
        ) from error
    if not isinstance(payload, dict) or payload.get('schema_version') != 1:
        raise BuildBundleError('build manifest 版本无效')
    if set(payload) != _MANIFEST_FIELDS:
        raise BuildBundleError('build manifest 字段集合无效')
    expected = (
        ('run_id', run_id),
        ('target_id', target.target_id),
        ('paddle_commit', paddle_commit),
        ('source', target.source.as_posix()),
    )
    for field, value in expected:
        if payload.get(field) != value:
            raise BuildBundleError(f'build manifest 的 {field} 不一致')
    profile_data = payload.get('profile')
    generator = payload.get('generator')
    if not isinstance(profile_data, dict) or not isinstance(generator, dict):
        raise BuildBundleError('build manifest 缺少 profile 或生成记录')
    if set(profile_data) != _PROFILE_FIELDS:
        raise BuildBundleError('build manifest 的 profile 字段集合无效')
    if set(generator) != _GENERATOR_FIELDS:
        raise BuildBundleError('build manifest 的 generator 字段集合无效')
    _text(generator.get('tool'), 'generator.tool')
    protoc_version = _text(generator.get('version'), 'generator.version')
    if (
        profile_data.get('id') != profile.profile_id
        or profile_data.get('fingerprint') != profile.fingerprint
        or profile_data.get('paddle_commit') != profile.paddle_commit
    ):
        raise BuildBundleError('build manifest 与固定 profile 不一致')
    if generator.get('input') != _PROTO.as_posix():
        raise BuildBundleError('build manifest 的 proto 输入路径不一致')
    expected_output = 'generated/' + _GENERATED_HEADER.as_posix()
    if generator.get('output') != expected_output:
        raise BuildBundleError('build manifest 的生成文件路径不一致')
    hashes = {
        field: _sha256_value(payload.get(field), field)
        for field in (
            'source_sha256',
            'compile_database_sha256',
            'normalized_command_sha256',
            'build_ninja_sha256',
        )
    }
    input_sha256 = _sha256_value(
        generator.get('input_sha256'), 'generator.input_sha256'
    )
    output_sha256 = _sha256_value(
        generator.get('output_sha256'), 'generator.output_sha256'
    )
    source = paddle_root / target.source
    proto = paddle_root / _PROTO
    if not source.is_file() or _sha256(source) != hashes['source_sha256']:
        raise BuildBundleError('目标源码缺失或发生变化')
    if not proto.is_file() or _sha256(proto) != input_sha256:
        raise BuildBundleError('proto 输入缺失或发生变化')
    checks = (
        (
            directory / 'compile_commands.json',
            hashes['compile_database_sha256'],
        ),
        (directory / 'build.ninja', hashes['build_ninja_sha256']),
        (directory / expected_output, output_sha256),
    )
    for path, expected_sha256 in checks:
        if not path.is_file() or _sha256(path) != expected_sha256:
            raise BuildBundleError(f'build 文件缺失或发生变化：{path}')
    sidecar = directory / '.phi-boundary-build-commit'
    try:
        sidecar_commit = sidecar.read_text(encoding='utf-8').strip()
    except FileNotFoundError as error:
        raise BuildBundleError('build commit sidecar 不存在') from error
    if sidecar_commit != paddle_commit:
        raise BuildBundleError('build commit sidecar 不一致')
    try:
        database = load_compilation_database(directory)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise BuildBundleError('编译数据库无法读取') from error
    source = source.resolve()
    command = database.commands.get(source)
    if command is None:
        raise BuildBundleError('编译数据库中找不到当前目标源码')
    normalized = normalize_nvcc_command(command, profile=profile)
    if normalized.diagnostics:
        raise BuildBundleError('最小编译命令包含无法处理的参数')
    normalized_sha = command_fingerprint(normalized)
    if normalized_sha != hashes['normalized_command_sha256']:
        raise BuildBundleError('规范化编译命令发生变化')
    return BuildBundle(
        directory=directory,
        manifest=manifest,
        manifest_sha256=_sha256(manifest),
        compdb_fingerprint=database.fingerprint,
        normalized_command_sha256=normalized_sha,
        generated_header_sha256=output_sha256,
        protoc_version=protoc_version,
        profile_id=profile.profile_id,
        profile_fingerprint=profile.fingerprint,
    )
