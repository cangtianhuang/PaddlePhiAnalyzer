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
import os
import re
import shutil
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
    paddle_commit: str
    parse_mode: str
    fingerprint: str
    include_dirs: tuple[Path, ...]
    environment_mode: str = 'verified'
    provenance: str = 'locked'


@dataclass(frozen=True)
class HeaderProfileLock:
    profile_id: str
    paddle_commit: str
    manifest: Path
    fingerprint: str


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProfileManifestError(f'profile 字段必须是对象：{field}')
    return value


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ProfileManifestError(f'profile 字段必须是非空字符串：{field}')
    return value


def _commit(value: Any, field: str) -> str:
    commit = _text(value, field).lower()
    if re.fullmatch(r'[0-9a-f]{40}', commit) is None:
        raise ProfileManifestError(
            f'profile 字段必须是完整 Git commit：{field}'
        )
    return commit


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


def load_header_profile_lock(path: Path) -> HeaderProfileLock:
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError as error:
        raise ProfileManifestError(f'profile lock 不存在：{path}') from error
    except json.JSONDecodeError as error:
        raise ProfileManifestError(
            f'profile lock 不是有效 JSON：{error}'
        ) from error
    payload = _mapping(payload, 'lock root')
    expected_fields = {
        'schema_version',
        'profile_id',
        'paddle_commit',
        'manifest',
        'fingerprint',
    }
    if set(payload) != expected_fields:
        raise ProfileManifestError('profile lock 字段集合无效')
    if payload.get('schema_version') != 1:
        raise ProfileManifestError('仅支持 profile lock schema_version=1')
    manifest = Path(_text(payload.get('manifest'), 'manifest')).resolve()
    fingerprint = _text(payload.get('fingerprint'), 'fingerprint')
    if re.fullmatch(r'[0-9a-f]{64}', fingerprint) is None:
        raise ProfileManifestError('profile lock 指纹必须是 SHA256')
    return HeaderProfileLock(
        profile_id=_text(payload.get('profile_id'), 'profile_id'),
        paddle_commit=_commit(payload.get('paddle_commit'), 'paddle_commit'),
        manifest=manifest,
        fingerprint=fingerprint,
    )


def load_locked_header_profile(path: Path) -> HeaderProfile:
    if os.environ.get('PADDLE_PHI_ENV_MODE', 'verified') == 'development':
        return discover_development_profile(path)
    lock = load_header_profile_lock(path)
    profile = load_header_profile(lock.manifest)
    checks = (
        ('profile_id', profile.profile_id, lock.profile_id),
        ('paddle_commit', profile.paddle_commit, lock.paddle_commit),
        ('fingerprint', profile.fingerprint, lock.fingerprint),
    )
    for field, actual, expected in checks:
        if actual != expected:
            raise ProfileManifestError(
                f'profile lock 的 {field} 不一致：期望 {expected}，实际 {actual}'
            )
    return profile


def discover_development_profile(lock_path: Path) -> HeaderProfile:
    """Build a lightweight profile from tools already present on the host.

    Development mode intentionally does not inspect APT or package archives.
    It is suitable for local analysis and records the discovered environment as
    non-verified provenance.  The Paddle commit still comes from the project
    lock so a run cannot silently change its source target.
    """
    project_root = lock_path.resolve().parents[1]
    local_clang = (
        project_root / '.workspace/toolchain/usr/lib/llvm-20/bin/clang++'
    )
    clang = next(
        (
            Path(value)
            for value in ('clang++', 'clang++-20', 'clang++-19', 'clang++-18')
            if shutil.which(value)
        ),
        local_clang if local_clang.is_file() else None,
    )
    if clang is None:
        raise ProfileManifestError('development mode requires clang++')
    clang = clang.resolve()
    cuda_candidates = (
        os.environ.get('CUDA_HOME'),
        os.environ.get('CUDA_PATH'),
        str(project_root / '.workspace/toolchain/cuda-13.0'),
        '/usr/local/cuda',
        '/usr/local/cuda-13.2',
    )
    cuda_root = next(
        (
            Path(value).resolve()
            for value in cuda_candidates
            if value and (Path(value) / 'include' / 'cuda_runtime.h').is_file()
        ),
        None,
    )
    if cuda_root is None:
        raise ProfileManifestError(
            'development mode requires CUDA headers (set CUDA_HOME)'
        )
    lock = load_header_profile_lock(lock_path)
    clang_version = 'unknown'
    try:
        import subprocess

        clang_version = subprocess.check_output(
            [str(clang), '--version'], text=True
        ).splitlines()[0]
    except (OSError, subprocess.SubprocessError):
        pass
    cuda_version = 'discovered'
    cuda_header = cuda_root / 'include' / 'cuda.h'
    if cuda_header.is_file():
        match = re.search(
            r'^#define CUDA_VERSION (\d+)$',
            cuda_header.read_text(encoding='utf-8', errors='replace'),
            re.MULTILINE,
        )
        if match:
            numeric = int(match.group(1))
            cuda_version = f'{numeric // 1000}.{(numeric % 1000) // 10}'
    payload = {
        'profile_id': f'development-{clang.name}-{cuda_root.name}',
        'clang': str(clang),
        'clang_version': clang_version,
        'cuda_root': str(cuda_root),
        'cuda_version': cuda_version,
        'paddle_commit': lock.paddle_commit,
    }
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode('utf-8')
    ).hexdigest()
    return HeaderProfile(
        profile_id=payload['profile_id'],
        manifest_path=lock_path.resolve(),
        clang=clang,
        clang_version=clang_version,
        cuda_version=cuda_version,
        cuda_root=cuda_root,
        paddle_commit=lock.paddle_commit,
        parse_mode='clang-native-cuda-discovery',
        fingerprint=fingerprint,
        include_dirs=(),
        environment_mode='development',
        provenance='local-discovery',
    )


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
    paddle = _mapping(payload.get('paddle'), 'paddle')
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
        paddle_commit=_commit(paddle.get('commit'), 'paddle.commit'),
        parse_mode=parse_mode,
        fingerprint=hashlib.sha256(raw).hexdigest(),
        include_dirs=include_dirs,
    )
