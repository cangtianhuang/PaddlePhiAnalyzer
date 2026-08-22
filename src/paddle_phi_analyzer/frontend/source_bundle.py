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
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .build_bundle import BuildBundle, load_build_bundle
from .clang_ast import ClangAstFrontend
from .compile_db import load_compilation_database, normalize_nvcc_command
from .profile import HeaderProfile
from .recipe import command_fingerprint, create_parse_recipe
from .workspace import AnalysisTarget

SOURCE_BUNDLE_SCHEMA_VERSION = 1
_AST = Path('ast.json')
_RECIPE = Path('parse-recipe.json')
_DIAGNOSTICS = Path('clang-diagnostics.txt')
_MANIFEST = Path('source-manifest.json')
_MANIFEST_FIELDS = {
    'schema_version',
    'run_id',
    'target_id',
    'paddle_commit',
    'source',
    'source_sha256',
    'build_manifest_sha256',
    'profile',
    'command_sha256',
    'clang_version',
    'ast',
    'recipe',
    'diagnostics',
}
_PROFILE_FIELDS = {
    'id',
    'fingerprint',
    'paddle_commit',
    'environment_mode',
    'provenance',
}
_AST_FIELDS = {'path', 'sha256', 'format', 'nodes', 'entry_type'}
_RECIPE_FIELDS = {'path', 'sha256'}
_DIAGNOSTIC_FIELDS = {'path', 'sha256', 'line_count'}


class SourceBundleError(ValueError):
    pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_value(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or re.fullmatch(r'[0-9a-f]{64}', value) is None
    ):
        raise SourceBundleError(f'source manifest 的 {field} 不是 SHA256')
    return value


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise SourceBundleError(f'source manifest 的 {field} 必须是非空字符串')
    return value


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )


def _ast_summary(
    root: dict[str, Any], entry: str, expected_type: str | None = None
) -> tuple[int, object]:
    count = 0
    entry_type: object = None
    short_name = entry.rsplit('::', 1)[-1]
    stack = [root]
    while stack:
        node = stack.pop()
        count += 1
        if (
            node.get('kind')
            in {
                'FunctionDecl',
                'CXXMethodDecl',
                'CXXConstructorDecl',
                'CXXConversionDecl',
            }
            and node.get('name') == short_name
        ):
            node_type = node.get('type_name')
            if expected_type is None or node_type == expected_type:
                entry_type = node_type
        children = node.get('children')
        if not isinstance(children, list) or not all(
            isinstance(child, dict) for child in children
        ):
            raise SourceBundleError('规范化 AST 的 children 结构无效')
        stack.extend(reversed(children))
    return count, entry_type


@dataclass(frozen=True)
class SourceBundle:
    directory: Path
    manifest: Path
    manifest_sha256: str
    ast_sha256: str
    recipe_sha256: str
    diagnostics_sha256: str
    command_sha256: str
    clang_version: str
    ast_nodes: int
    entry_type: str | None
    from_cache: bool
    profile_id: str
    profile_fingerprint: str

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'ast_sha256': self.ast_sha256,
            'recipe_sha256': self.recipe_sha256,
            'diagnostics_sha256': self.diagnostics_sha256,
            'command_sha256': self.command_sha256,
            'clang_version': self.clang_version,
            'ast_nodes': self.ast_nodes,
            'entry_type': self.entry_type,
            'from_cache': self.from_cache,
            'profile_id': self.profile_id,
            'profile_fingerprint': self.profile_fingerprint,
        }


def prepare_source_bundle(
    *,
    project_root: Path,
    run_directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    profile: HeaderProfile,
    build_bundle: BuildBundle,
) -> SourceBundle:
    if profile.paddle_commit != paddle_commit:
        raise SourceBundleError('固定 profile 与运行 commit 不一致')
    directory = run_directory / 'source'
    if directory.exists():
        return load_source_bundle(
            project_root=project_root,
            directory=directory,
            paddle_root=paddle_root,
            target=target,
            paddle_commit=paddle_commit,
            profile=profile,
            build_bundle=build_bundle,
        )

    database = load_compilation_database(build_bundle.directory)
    source = (paddle_root / target.source).resolve()
    command = database.commands.get(source)
    if command is None:
        raise SourceBundleError('编译数据库中找不到当前目标源码')
    normalized = normalize_nvcc_command(command, profile=profile)
    if normalized.diagnostics:
        raise SourceBundleError('最小编译命令包含无法处理的参数')

    temporary = Path(tempfile.mkdtemp(prefix='.source.', dir=run_directory))
    try:
        frontend = ClangAstFrontend(
            clang=profile.clang,
            cache_dir=temporary / 'cache',
        )
        recipe = create_parse_recipe(
            raw_command=command,
            normalized_command=normalized,
            profile=profile,
            clang_version=frontend.clang_version,
            build_dir=build_bundle.directory,
            compdb_fingerprint=database.fingerprint,
            compdb_origin=database.origin,
            entry=target.entry,
            original_source_root=paddle_root,
            source_root=paddle_root,
            source_commit=paddle_commit,
            build_commit=paddle_commit,
            environment=frontend.environment,
        )
        unit = frontend.parse(
            normalized,
            filter_name=target.entry,
            recipe=recipe,
        )
        entry = unit.resolve_function(
            target.entry,
            expected_type=target.entry_type,
        )

        ast_path = temporary / _AST
        recipe_path = temporary / _RECIPE
        diagnostics_path = temporary / _DIAGNOSTICS
        _write_json(ast_path, unit.to_dict())
        _write_json(recipe_path, recipe.to_dict())
        diagnostics_path.write_text(unit.diagnostics, encoding='utf-8')
        manifest_payload = {
            'schema_version': SOURCE_BUNDLE_SCHEMA_VERSION,
            'run_id': run_directory.name,
            'target_id': target.target_id,
            'paddle_commit': paddle_commit,
            'source': target.source.as_posix(),
            'source_sha256': _sha256(source),
            'build_manifest_sha256': build_bundle.manifest_sha256,
            'profile': {
                'id': profile.profile_id,
                'fingerprint': profile.fingerprint,
                'paddle_commit': profile.paddle_commit,
                'environment_mode': profile.environment_mode,
                'provenance': profile.provenance,
            },
            'command_sha256': command_fingerprint(normalized),
            'clang_version': frontend.clang_version,
            'ast': {
                'path': _AST.as_posix(),
                'sha256': _sha256(ast_path),
                'format': 'normalized-clang-ast-v1',
                'nodes': len(unit.root.walk()),
                'entry_type': entry.type_name,
            },
            'recipe': {
                'path': _RECIPE.as_posix(),
                'sha256': _sha256(recipe_path),
            },
            'diagnostics': {
                'path': _DIAGNOSTICS.as_posix(),
                'sha256': _sha256(diagnostics_path),
                'line_count': len(unit.diagnostics.splitlines()),
            },
        }
        _write_json(temporary / _MANIFEST, manifest_payload)
        shutil.rmtree(temporary / 'cache', ignore_errors=True)
        temporary.rename(directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    return load_source_bundle(
        project_root=project_root,
        directory=directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=paddle_commit,
        profile=profile,
        build_bundle=build_bundle,
    )


def load_source_bundle(
    *,
    project_root: Path,
    directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    profile: HeaderProfile,
    build_bundle: BuildBundle | None = None,
) -> SourceBundle:
    manifest = directory / _MANIFEST
    try:
        payload: Any = json.loads(manifest.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        json.JSONDecodeError,
        OSError,
        UnicodeError,
    ) as error:
        raise SourceBundleError(
            f'source manifest 无法读取：{manifest}'
        ) from error
    if not isinstance(payload, dict) or payload.get('schema_version') != 1:
        raise SourceBundleError('source manifest 版本无效')
    if set(payload) != _MANIFEST_FIELDS:
        raise SourceBundleError('source manifest 字段集合无效')
    expected = (
        ('run_id', directory.parent.name),
        ('target_id', target.target_id),
        ('paddle_commit', paddle_commit),
        ('source', target.source.as_posix()),
    )
    for field, value in expected:
        if payload.get(field) != value:
            raise SourceBundleError(f'source manifest 的 {field} 不一致')
    profile_data = payload.get('profile')
    ast_data = payload.get('ast')
    recipe_data = payload.get('recipe')
    diagnostic_data = payload.get('diagnostics')
    if not all(
        isinstance(value, dict)
        for value in (profile_data, ast_data, recipe_data, diagnostic_data)
    ):
        raise SourceBundleError('source manifest 缺少 profile 或产物记录')
    if set(profile_data) != _PROFILE_FIELDS:
        raise SourceBundleError('source manifest 的 profile 字段集合无效')
    if set(ast_data) != _AST_FIELDS:
        raise SourceBundleError('source manifest 的 ast 字段集合无效')
    if set(recipe_data) != _RECIPE_FIELDS:
        raise SourceBundleError('source manifest 的 recipe 字段集合无效')
    if set(diagnostic_data) != _DIAGNOSTIC_FIELDS:
        raise SourceBundleError('source manifest 的 diagnostics 字段集合无效')
    if (
        profile_data.get('id') != profile.profile_id
        or profile_data.get('fingerprint') != profile.fingerprint
        or profile_data.get('paddle_commit') != profile.paddle_commit
        or profile_data.get('environment_mode') != profile.environment_mode
        or profile_data.get('provenance') != profile.provenance
    ):
        raise SourceBundleError('source manifest 与固定 profile 不一致')
    source = (paddle_root / target.source).resolve()
    source_sha256 = _sha256_value(payload.get('source_sha256'), 'source_sha256')
    if not source.is_file() or _sha256(source) != source_sha256:
        raise SourceBundleError('目标源码缺失或发生变化')
    if build_bundle is None:
        build_bundle = load_build_bundle(
            directory=directory.parent / 'build',
            paddle_root=paddle_root,
            run_id=directory.parent.name,
            target=target,
            paddle_commit=paddle_commit,
            profile=profile,
        )
    if payload.get('build_manifest_sha256') != build_bundle.manifest_sha256:
        raise SourceBundleError('source manifest 与 build 资料不一致')
    ast_path = directory / _text(ast_data.get('path'), 'ast.path')
    recipe_path = directory / _text(recipe_data.get('path'), 'recipe.path')
    diagnostics_path = directory / _text(
        diagnostic_data.get('path'), 'diagnostics.path'
    )
    if (
        ast_data.get('path') != _AST.as_posix()
        or recipe_data.get('path') != _RECIPE.as_posix()
        or diagnostic_data.get('path') != _DIAGNOSTICS.as_posix()
    ):
        raise SourceBundleError('source manifest 的产物路径不一致')
    ast_sha256 = _sha256_value(ast_data.get('sha256'), 'ast.sha256')
    recipe_sha256 = _sha256_value(recipe_data.get('sha256'), 'recipe.sha256')
    diagnostics_sha256 = _sha256_value(
        diagnostic_data.get('sha256'), 'diagnostics.sha256'
    )
    for path, expected_sha256, label in (
        (ast_path, ast_sha256, 'AST'),
        (recipe_path, recipe_sha256, '解析记录'),
        (diagnostics_path, diagnostics_sha256, 'Clang 诊断'),
    ):
        if not path.is_file() or _sha256(path) != expected_sha256:
            raise SourceBundleError(f'{label}文件缺失或发生变化：{path}')
    try:
        ast_payload = json.loads(ast_path.read_text(encoding='utf-8'))
        recipe_payload = json.loads(recipe_path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, OSError, UnicodeError) as error:
        raise SourceBundleError('AST 或解析记录不是有效 JSON') from error
    if (
        not isinstance(ast_payload, dict)
        or not isinstance(ast_payload.get('root'), dict)
        or not isinstance(recipe_payload, dict)
    ):
        raise SourceBundleError('AST 或解析记录结构无效')
    ast_fields = {'source', 'command', 'root', 'source_sha256'}
    if not {'source', 'command', 'root'}.issubset(ast_payload) or not set(
        ast_payload
    ).issubset(ast_fields):
        raise SourceBundleError('规范化 AST 字段集合无效')
    if ast_data.get('format') != 'normalized-clang-ast-v1':
        raise SourceBundleError('不支持的 AST 文件格式')
    clang_version = _text(payload.get('clang_version'), 'clang_version')
    recipe_clang_version = recipe_payload.get('clang_version')
    if recipe_clang_version != clang_version:
        raise SourceBundleError(
            '解析记录与 source manifest 的 Clang 版本不一致'
        )
    source_command = load_compilation_database(
        build_bundle.directory
    ).commands.get(source.resolve())
    if source_command is None:
        raise SourceBundleError('编译数据库中找不到当前目标源码')
    normalized = normalize_nvcc_command(source_command, profile=profile)
    if normalized.diagnostics:
        raise SourceBundleError('最小编译命令包含无法处理的参数')
    command_sha256 = command_fingerprint(normalized)
    if command_sha256 != payload.get('command_sha256'):
        raise SourceBundleError('规范化编译命令发生变化')
    if ast_payload.get('source') != str(source):
        raise SourceBundleError('规范化 AST 与目标源码不一致')
    ast_source_sha256 = ast_payload.get('source_sha256')
    if ast_source_sha256 is not None and ast_source_sha256 != source_sha256:
        raise SourceBundleError('规范化 AST 与目标源码 SHA256 不一致')
    executed_arguments = (
        *normalized.arguments[:-1],
        '-Xclang',
        '-ast-dump-filter',
        '-Xclang',
        target.entry,
        normalized.arguments[-1],
    )
    if ast_payload.get('command') != list(executed_arguments):
        raise SourceBundleError('规范化 AST 与编译命令不一致')
    nodes = ast_data.get('nodes')
    if not isinstance(nodes, int) or nodes < 1:
        raise SourceBundleError('AST 节点数无效')
    actual_nodes, actual_entry_type = _ast_summary(
        ast_payload['root'], target.entry, target.entry_type
    )
    if nodes != actual_nodes or ast_data.get('entry_type') != actual_entry_type:
        raise SourceBundleError('AST 摘要与文件内容不一致')
    line_count = diagnostic_data.get('line_count')
    if not isinstance(line_count, int) or line_count < 0:
        raise SourceBundleError('Clang 诊断行数无效')
    try:
        actual_line_count = len(
            diagnostics_path.read_text(encoding='utf-8').splitlines()
        )
    except (OSError, UnicodeError) as error:
        raise SourceBundleError('Clang 诊断无法读取') from error
    if line_count != actual_line_count:
        raise SourceBundleError('Clang 诊断行数与文件内容不一致')
    return SourceBundle(
        directory=directory,
        manifest=manifest,
        manifest_sha256=_sha256(manifest),
        ast_sha256=ast_sha256,
        recipe_sha256=recipe_sha256,
        diagnostics_sha256=diagnostics_sha256,
        command_sha256=command_sha256,
        clang_version=clang_version,
        ast_nodes=nodes,
        entry_type=ast_data.get('entry_type'),
        from_cache=False,
        profile_id=profile.profile_id,
        profile_fingerprint=profile.fingerprint,
    )
