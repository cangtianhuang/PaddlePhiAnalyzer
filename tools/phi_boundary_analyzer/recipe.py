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
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .compile_db import CompileCommand, NormalizedCommand
from .profile import HeaderProfile


class ParseRecipeError(ValueError):
    pass


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _command_payload(
    command: CompileCommand | NormalizedCommand,
) -> dict[str, Any]:
    return {
        'directory': str(command.directory),
        'source': str(command.source),
        'arguments': list(command.arguments),
    }


def _json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(',', ':'),
        sort_keys=True,
    ).encode()


def command_fingerprint(command: CompileCommand | NormalizedCommand) -> str:
    return _sha256_bytes(_json_bytes(_command_payload(command)))


def _include_directories(arguments: tuple[str, ...]) -> tuple[Path, ...]:
    directories = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument in {'-I', '-isystem', '-iquote'}:
            if index + 1 < len(arguments):
                directories.append(Path(arguments[index + 1]))
            index += 2
            continue
        for prefix in ('-I', '-isystem', '-iquote'):
            if argument.startswith(prefix) and argument != prefix:
                directories.append(Path(argument[len(prefix) :]))
                break
        index += 1
    return tuple(directories)


@dataclass(frozen=True)
class ParseRecipe:
    source: Path
    source_sha256: str
    entry: str
    original_source_root: Path
    source_root: Path
    source_commit: str
    build_dir: Path
    build_commit: str | None
    build_ninja_sha256: str
    compdb_fingerprint: str
    compdb_origin: str
    raw_command_sha256: str
    normalized_command_sha256: str
    profile_id: str
    profile_manifest: Path
    profile_fingerprint: str
    clang_version: str
    environment: tuple[tuple[str, str], ...]
    provenance: str
    provenance_issues: tuple[str, ...]

    def _payload(self) -> dict[str, Any]:
        return {
            'schema_version': 1,
            'source': str(self.source),
            'source_sha256': self.source_sha256,
            'entry': self.entry,
            'source_root_mapping': {
                'original': str(self.original_source_root),
                'mapped': str(self.source_root),
            },
            'source_commit': self.source_commit,
            'build': {
                'directory': str(self.build_dir),
                'commit': self.build_commit,
                'build_ninja_sha256': self.build_ninja_sha256,
                'compdb_sha256': self.compdb_fingerprint,
                'compdb_origin': self.compdb_origin,
            },
            'commands': {
                'raw_sha256': self.raw_command_sha256,
                'normalized_sha256': self.normalized_command_sha256,
            },
            'profile': {
                'id': self.profile_id,
                'manifest': str(self.profile_manifest),
                'fingerprint': self.profile_fingerprint,
                'paddle_commit': self.source_commit,
            },
            'clang_version': self.clang_version,
            'environment': dict(self.environment),
            'provenance': self.provenance,
            'provenance_issues': list(self.provenance_issues),
        }

    @property
    def fingerprint(self) -> str:
        return _sha256_bytes(_json_bytes(self._payload()))

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        return {
            'schema_version': payload.pop('schema_version'),
            'fingerprint': self.fingerprint,
            **payload,
        }


def create_parse_recipe(
    *,
    raw_command: CompileCommand,
    normalized_command: NormalizedCommand,
    profile: HeaderProfile,
    clang_version: str,
    build_dir: Path,
    compdb_fingerprint: str,
    compdb_origin: str,
    entry: str,
    original_source_root: Path,
    source_root: Path,
    source_commit: str,
    build_commit: str | None,
    environment: Mapping[str, str],
) -> ParseRecipe:
    build_dir = build_dir.resolve()
    original_source_root = original_source_root.resolve()
    source_root = source_root.resolve()
    build_ninja = build_dir / 'build.ninja'
    required_files = (
        (normalized_command.source, '待解析源码不存在'),
        (profile.manifest_path, 'profile manifest 不存在'),
        (build_ninja, 'build.ninja 不存在'),
    )
    for path, reason in required_files:
        if not path.is_file():
            raise ParseRecipeError(f'{reason}：{path}')

    try:
        original_relative = raw_command.source.resolve().relative_to(
            original_source_root
        )
    except ValueError as error:
        raise ParseRecipeError(
            f'原始源码不在指定根目录：{raw_command.source}'
        ) from error
    try:
        mapped_relative = normalized_command.source.resolve().relative_to(
            source_root
        )
    except ValueError as error:
        raise ParseRecipeError(
            f'映射后源码不在指定根目录：{normalized_command.source}'
        ) from error
    if original_relative != mapped_relative:
        raise ParseRecipeError(
            '源码根映射前后的相对路径不同：'
            f'{original_relative} != {mapped_relative}'
        )

    for include_dir in _include_directories(normalized_command.arguments):
        path = include_dir
        if not path.is_absolute():
            path = normalized_command.directory / path
        if not path.is_dir():
            raise ParseRecipeError(f'编译参数引用的目录不存在：{path}')

    if normalized_command.diagnostics:
        raise ParseRecipeError('规范化命令仍有未处理参数，不能生成解析记录')
    if normalized_command.profile_id != profile.profile_id:
        raise ParseRecipeError('规范化命令与 profile ID 不一致')
    if normalized_command.profile_fingerprint != profile.fingerprint:
        raise ParseRecipeError('规范化命令与 profile 指纹不一致')

    if not source_commit or source_commit == 'unversioned':
        raise ParseRecipeError('源码目录没有可验证的 commit')
    if profile.paddle_commit != source_commit:
        raise ParseRecipeError('profile commit 与源码 commit 不一致')
    if build_commit is None:
        raise ParseRecipeError('build 元数据没有可验证的生成 commit')
    if build_commit != source_commit:
        raise ParseRecipeError('build commit 与源码 commit 不一致')

    return ParseRecipe(
        source=normalized_command.source.resolve(),
        source_sha256=_sha256_file(normalized_command.source),
        entry=entry,
        original_source_root=original_source_root,
        source_root=source_root,
        source_commit=source_commit,
        build_dir=build_dir,
        build_commit=build_commit,
        build_ninja_sha256=_sha256_file(build_ninja),
        compdb_fingerprint=compdb_fingerprint,
        compdb_origin=compdb_origin,
        raw_command_sha256=command_fingerprint(raw_command),
        normalized_command_sha256=command_fingerprint(normalized_command),
        profile_id=profile.profile_id,
        profile_manifest=profile.manifest_path.resolve(),
        profile_fingerprint=profile.fingerprint,
        clang_version=clang_version,
        environment=tuple(sorted(environment.items())),
        provenance='verified',
        provenance_issues=(),
    )
