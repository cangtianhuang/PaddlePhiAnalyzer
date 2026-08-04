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

import pytest

from tools.phi_boundary_analyzer.profile import (
    ProfileManifestError,
    load_header_profile,
)


def write_manifest(tmp_path):
    clang = tmp_path / 'bin' / 'clang++-20'
    clang.parent.mkdir()
    clang.write_text('', encoding='utf-8')
    clang.chmod(0o755)

    cuda_root = tmp_path / 'sysroot' / 'usr' / 'local' / 'cuda-12.8'
    include = cuda_root / 'include'
    include.mkdir(parents=True)
    (cuda_root / 'bin').mkdir()
    (include / 'cuda_runtime.h').write_text('', encoding='utf-8')
    crt = include / 'crt'
    crt.mkdir()
    (crt / 'host_defines.h').write_text('', encoding='utf-8')
    (include / 'curand_mtgp32_kernel.h').write_text('', encoding='utf-8')
    vendor_include = tmp_path / 'sysroot' / 'usr' / 'include' / 'vendor'
    vendor_include.mkdir(parents=True)

    package = tmp_path / 'packages' / 'cuda-cudart-dev.deb'
    package.parent.mkdir()
    package.write_bytes(b'cuda-header-package')
    package_sha256 = hashlib.sha256(package.read_bytes()).hexdigest()

    manifest = tmp_path / 'manifest' / 'profile.json'
    manifest.parent.mkdir()
    manifest.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'profile_id': 'clang20-cuda12.8-base-v1',
                'clang': {
                    'path': '../bin/clang++-20',
                    'version': '20.1.2',
                },
                'cuda': {
                    'version': '12.8.2',
                    'root': '../sysroot/usr/local/cuda-12.8',
                },
                'parse': {
                    'mode': 'clang-native-cuda-discovery',
                    'codegen': False,
                    'link': False,
                },
                'include_dirs': ['../sysroot/usr/include/vendor'],
                'packages': [
                    {
                        'name': 'cuda-cudart-dev-12-8',
                        'version': '12.8.90-1',
                        'archive': '../packages/cuda-cudart-dev.deb',
                        'sha256': package_sha256,
                    }
                ],
            },
            indent=2,
        ),
        encoding='utf-8',
    )
    return manifest, package


def test_load_header_profile_validates_paths_and_fingerprint(tmp_path):
    manifest, _ = write_manifest(tmp_path)

    profile = load_header_profile(manifest)

    assert profile.profile_id == 'clang20-cuda12.8-base-v1'
    assert profile.clang == (tmp_path / 'bin' / 'clang++-20').resolve()
    assert (
        profile.cuda_root
        == (tmp_path / 'sysroot' / 'usr' / 'local' / 'cuda-12.8').resolve()
    )
    assert profile.parse_mode == 'clang-native-cuda-discovery'
    expected_vendor_include = (
        tmp_path / 'sysroot' / 'usr' / 'include' / 'vendor'
    ).resolve()
    assert profile.include_dirs == (expected_vendor_include,)
    assert (
        profile.fingerprint == hashlib.sha256(manifest.read_bytes()).hexdigest()
    )


def test_load_header_profile_rejects_tampered_package(tmp_path):
    manifest, package = write_manifest(tmp_path)
    package.write_bytes(b'tampered')

    with pytest.raises(ProfileManifestError, match='哈希不匹配'):
        load_header_profile(manifest)


def test_load_native_profile_rejects_incomplete_cuda_layout(tmp_path):
    manifest, _ = write_manifest(tmp_path)
    (tmp_path / 'sysroot' / 'usr' / 'local' / 'cuda-12.8' / 'bin').rmdir()

    with pytest.raises(ProfileManifestError, match='Clang CUDA 探测目录'):
        load_header_profile(manifest)
