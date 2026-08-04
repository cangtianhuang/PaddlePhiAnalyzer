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
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ProfileManifestError(ValueError):
    pass


@dataclass(frozen=True)
class HeaderProfile:
    profile_id: str
    manifest_path: Path
    clang: Path
    clang_version: str
    cuda_version: str
    cuda_root: Path
    parse_mode: str
    fingerprint: str
    include_dirs: tuple[Path, ...]


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProfileManifestError(f'profile 字段必须是对象：{field}')
    return value


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ProfileManifestError(f'profile 字段必须是非空字符串：{field}')
    return value


def _resolve(manifest: Path, value: Any, field: str) -> Path:
    path = Path(_text(value, field))
    if not path.is_absolute():
        path = manifest.parent / path
    return path.resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_header_profile(path: Path) -> HeaderProfile:
    manifest = path.resolve()
    raw = manifest.read_bytes()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ProfileManifestError(
            f'profile manifest 不是有效 JSON：{error}'
        ) from error
    payload = _mapping(payload, 'root')

    if payload.get('schema_version') != 1:
        raise ProfileManifestError('仅支持 schema_version=1')

    clang = _mapping(payload.get('clang'), 'clang')
    cuda = _mapping(payload.get('cuda'), 'cuda')
    parse = _mapping(payload.get('parse'), 'parse')
    clang_path = _resolve(manifest, clang.get('path'), 'clang.path')
    cuda_root = _resolve(manifest, cuda.get('root'), 'cuda.root')
    parse_mode = _text(parse.get('mode'), 'parse.mode')

    if not clang_path.is_file():
        raise ProfileManifestError(f'Clang 不存在：{clang_path}')
    if not (cuda_root / 'include' / 'cuda_runtime.h').is_file():
        raise ProfileManifestError(f'CUDA Header 根目录无效：{cuda_root}')
    if parse_mode != 'clang-native-cuda-discovery':
        raise ProfileManifestError(f'不支持的 profile 解析模式：{parse_mode}')
    if not (cuda_root / 'bin').is_dir():
        raise ProfileManifestError(
            f'缺少 Clang CUDA 探测目录：{cuda_root / "bin"}'
        )
    for required_header in (
        cuda_root / 'include' / 'crt' / 'host_defines.h',
        cuda_root / 'include' / 'curand_mtgp32_kernel.h',
    ):
        if not required_header.is_file():
            raise ProfileManifestError(
                f'缺少 Clang CUDA 必需 Header：{required_header}'
            )
    if parse.get('codegen') is not False or parse.get('link') is not False:
        raise ProfileManifestError('profile 必须禁用代码生成和链接')

    packages = payload.get('packages')
    if not isinstance(packages, list) or not packages:
        raise ProfileManifestError('profile 至少需要一个 Header 软件包')
    for index, package_value in enumerate(packages):
        package = _mapping(package_value, f'packages[{index}]')
        archive = _resolve(
            manifest,
            package.get('archive'),
            f'packages[{index}].archive',
        )
        expected = _text(
            package.get('sha256'),
            f'packages[{index}].sha256',
        )
        if not archive.is_file():
            raise ProfileManifestError(f'软件包不存在：{archive}')
        if _sha256(archive) != expected:
            raise ProfileManifestError(f'软件包哈希不匹配：{archive}')

    include_values = payload.get('include_dirs', [])
    if not isinstance(include_values, list):
        raise ProfileManifestError('profile 字段必须是数组：include_dirs')
    include_dirs = tuple(
        _resolve(manifest, value, f'include_dirs[{index}]')
        for index, value in enumerate(include_values)
    )
    for include_dir in include_dirs:
        if not include_dir.is_dir():
            raise ProfileManifestError(
                f'额外 include 目录不存在：{include_dir}'
            )

    return HeaderProfile(
        profile_id=_text(payload.get('profile_id'), 'profile_id'),
        manifest_path=manifest,
        clang=clang_path,
        clang_version=_text(clang.get('version'), 'clang.version'),
        cuda_version=_text(cuda.get('version'), 'cuda.version'),
        cuda_root=cuda_root,
        parse_mode=parse_mode,
        fingerprint=hashlib.sha256(raw).hexdigest(),
        include_dirs=include_dirs,
    )
