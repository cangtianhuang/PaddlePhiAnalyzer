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

"""Persistent generic Clang AST artifacts bound to all parse inputs."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .clang_ast import AstParseError, AstUnit, ClangAstFrontend
from .compile_db import (
    NormalizedCommand,
    load_compilation_database,
    normalize_compile_command,
)
from .profile import HeaderProfile
from .recipe import command_fingerprint

AST_ARTIFACT_SCHEMA_VERSION = 1
_AST = Path('ast.json')
_COMMAND = Path('normalized-command.json')
_DIAGNOSTICS = Path('clang-diagnostics.txt')
_MANIFEST = Path('ast-manifest.json')
_SHA256 = re.compile(r'^[0-9a-f]{64}$')
_COMMIT = re.compile(r'^[0-9a-f]{40}$')
_MANIFEST_FIELDS = {
    'schema_version',
    'artifact_id',
    'source',
    'entry',
    'profile',
    'clang',
    'command',
    'ast',
    'diagnostics',
}
_SOURCE_FIELDS = {'path', 'sha256', 'repository', 'commit'}
_PROFILE_FIELDS = {'id', 'fingerprint', 'manifest', 'paddle_commit'}
_CLANG_FIELDS = {'path', 'version'}
_COMMAND_FIELDS = {
    'input_kind',
    'input_path',
    'input_sha256',
    'database_sha256',
    'origin',
    'normalized_path',
    'normalized_file_sha256',
    'normalized_sha256',
    'executed_sha256',
}
_AST_FIELDS = {'path', 'sha256', 'format', 'node_count'}
_DIAGNOSTICS_FIELDS = {'path', 'sha256', 'line_count'}


class AstArtifactError(ValueError):
    pass


@dataclass(frozen=True)
class SourceRevision:
    repository: Path
    commit: str


@dataclass(frozen=True)
class CommandEvidence:
    kind: str
    path: Path
    sha256: str
    database_sha256: str | None
    origin: str


@dataclass(frozen=True)
class AstArtifactBundle:
    artifact_id: str
    directory: Path
    manifest: Path
    manifest_sha256: str
    source: Path
    source_sha256: str
    source_commit: str
    command_sha256: str
    ast: Path
    ast_sha256: str
    diagnostics_sha256: str
    node_count: int
    entry: str | None
    from_cache: bool

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'artifact_id': self.artifact_id,
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'source': self.source.relative_to(project_root).as_posix(),
            'source_sha256': self.source_sha256,
            'source_commit': self.source_commit,
            'command_sha256': self.command_sha256,
            'ast': self.ast.relative_to(project_root).as_posix(),
            'ast_sha256': self.ast_sha256,
            'diagnostics_sha256': self.diagnostics_sha256,
            'node_count': self.node_count,
            'entry': self.entry,
            'from_cache': self.from_cache,
        }


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(',', ':'), sort_keys=True
    ).encode('utf-8')


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise AstArtifactError(f'无法读取 AST artifact 输入：{path}') from error


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )


def _read_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value: Any = json.loads(path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        OSError,
        UnicodeError,
        json.JSONDecodeError,
    ) as error:
        raise AstArtifactError(f'无法读取{label}：{path}') from error
    if not isinstance(value, dict):
        raise AstArtifactError(f'{label}根节点必须是对象')
    return value


def _project_path(project_root: Path, value: Path, label: str) -> Path:
    root = project_root.resolve()
    path = value if value.is_absolute() else root / value
    path = path.resolve()
    if not path.is_relative_to(root):
        raise AstArtifactError(f'{label}必须位于 project-root 内')
    return path


def _relative(project_root: Path, path: Path, label: str) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError as error:
        raise AstArtifactError(f'{label}必须位于 project-root 内') from error


def resolve_source_revision(
    source: Path, *, project_root: Path
) -> SourceRevision:
    try:
        result = subprocess.run(
            [
                'git',
                '-C',
                str(source.parent),
                'rev-parse',
                '--show-toplevel',
                'HEAD',
            ],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as error:
        raise AstArtifactError('无法读取源码 Git revision') from error
    lines = result.stdout.splitlines()
    if result.returncode != 0 or len(lines) != 2:
        detail = result.stderr.strip() or result.stdout.strip()
        raise AstArtifactError(f'源码没有可验证的 Git revision：{detail}')
    repository = _project_path(
        project_root, Path(lines[0]), '源码 Git repository'
    )
    commit = lines[1].lower()
    if _COMMIT.fullmatch(commit) is None:
        raise AstArtifactError('源码 Git commit 不是完整 revision')
    return SourceRevision(repository=repository, commit=commit)


def _load_normalized_command(
    path: Path,
    *,
    project_root: Path,
    source: Path,
    profile: HeaderProfile,
) -> NormalizedCommand:
    value = _read_object(path, 'normalized command')
    expected = {
        'schema_version',
        'directory',
        'source',
        'arguments',
        'profile_id',
        'profile_fingerprint',
    }
    if set(value) != expected or value.get('schema_version') != 1:
        raise AstArtifactError('normalized command 字段或版本无效')
    directory_value = value.get('directory')
    source_value = value.get('source')
    arguments = value.get('arguments')
    if not isinstance(directory_value, str) or not directory_value:
        raise AstArtifactError('normalized command directory 无效')
    if not isinstance(source_value, str) or not source_value:
        raise AstArtifactError('normalized command source 无效')
    if not isinstance(arguments, list) or not all(
        isinstance(item, str) and item for item in arguments
    ):
        raise AstArtifactError('normalized command arguments 无效')
    directory = _project_path(
        project_root, Path(directory_value), '命令工作目录'
    )
    command_source = _project_path(project_root, Path(source_value), '命令源码')
    if command_source != source:
        raise AstArtifactError('normalized command 与指定 source 不一致')
    if (
        value.get('profile_id') != profile.profile_id
        or value.get('profile_fingerprint') != profile.fingerprint
    ):
        raise AstArtifactError('normalized command 与固定 profile 不一致')
    normalized_arguments = list(arguments)
    if Path(normalized_arguments[0]).resolve() != profile.clang.resolve():
        raise AstArtifactError('normalized command 没有使用 workspace Clang')
    last = Path(normalized_arguments[-1])
    if not last.is_absolute():
        last = directory / last
    if last.resolve() != source:
        raise AstArtifactError('normalized command 最后一个参数不是 source')
    normalized_arguments[-1] = str(source)
    command = NormalizedCommand(
        directory=directory,
        source=source,
        arguments=tuple(normalized_arguments),
        diagnostics=(),
        profile_id=profile.profile_id,
        profile_fingerprint=profile.fingerprint,
    )
    _validate_normalized_command(
        command, project_root=project_root, profile=profile
    )
    return command


def _dependency_paths(command: NormalizedCommand) -> list[Path]:
    result = []
    index = 0
    while index < len(command.arguments):
        argument = command.arguments[index]
        if argument in {'-I', '-isystem', '-iquote', '-include'}:
            if index + 1 >= len(command.arguments):
                raise AstArtifactError(f'编译参数缺少对应值：{argument}')
            result.append(Path(command.arguments[index + 1]))
            index += 2
            continue
        for prefix in ('-I', '-isystem', '-iquote'):
            if argument.startswith(prefix) and argument != prefix:
                result.append(Path(argument[len(prefix) :]))
                break
        index += 1
    return result


def _validate_normalized_command(
    command: NormalizedCommand,
    *,
    project_root: Path,
    profile: HeaderProfile,
) -> None:
    if command.diagnostics:
        detail = '; '.join(
            f'{item.argument}: {item.reason}' for item in command.diagnostics
        )
        raise AstArtifactError(f'编译命令仍有未处理参数：{detail}')
    if not command.directory.is_dir():
        raise AstArtifactError('编译命令工作目录不存在')
    _project_path(project_root, command.directory, '编译命令工作目录')
    required = {'-fsyntax-only', '-ast-dump=json'}
    if not required.issubset(command.arguments):
        raise AstArtifactError('normalized command 不是 Clang AST 纯语法命令')
    forbidden = {'-c', '-S', '-emit-obj', '-emit-llvm', '-o'}
    if forbidden.intersection(command.arguments):
        raise AstArtifactError('normalized command 包含代码生成或输出参数')
    if Path(command.arguments[0]).resolve() != profile.clang.resolve():
        raise AstArtifactError('normalized command 没有使用 workspace Clang')
    if Path(command.arguments[-1]).resolve() != command.source.resolve():
        raise AstArtifactError('normalized command 的 source 参数不一致')
    for raw_path in _dependency_paths(command):
        path = raw_path
        if not path.is_absolute():
            path = command.directory / path
        path = _project_path(project_root, path, '编译依赖路径')
        if not path.exists():
            raise AstArtifactError(f'编译依赖路径不存在：{path}')


def _command_input(
    *,
    project_root: Path,
    source: Path,
    profile: HeaderProfile,
    compile_database: Path | None,
    normalized_command: Path | None,
) -> tuple[NormalizedCommand, CommandEvidence]:
    if (compile_database is None) == (normalized_command is None):
        raise AstArtifactError(
            '必须且只能指定 compile database 或 normalized command'
        )
    if normalized_command is not None:
        path = _project_path(
            project_root, normalized_command, 'normalized command'
        )
        command = _load_normalized_command(
            path,
            project_root=project_root,
            source=source,
            profile=profile,
        )
        return command, CommandEvidence(
            kind='normalized-command',
            path=path,
            sha256=_sha256(path),
            database_sha256=None,
            origin='normalized-command-v1',
        )
    assert compile_database is not None
    path = _project_path(project_root, compile_database, 'compile database')
    if path.is_dir():
        path = path / 'compile_commands.json'
    if not path.is_file() or path.name != 'compile_commands.json':
        raise AstArtifactError('compile database 必须是 compile_commands.json')
    database = load_compilation_database(path.parent)
    raw = database.commands.get(source)
    if raw is None:
        raise AstArtifactError('compile database 中找不到指定 source')
    command = normalize_compile_command(raw, profile=profile)
    _validate_normalized_command(
        command, project_root=project_root, profile=profile
    )
    return command, CommandEvidence(
        kind='compile-database',
        path=path,
        sha256=_sha256(path),
        database_sha256=database.fingerprint,
        origin=database.origin,
    )


def _command_payload(
    command: NormalizedCommand, *, project_root: Path
) -> dict[str, object]:
    return {
        'schema_version': 1,
        'directory': _relative(project_root, command.directory, '命令工作目录'),
        'source': _relative(project_root, command.source, '命令源码'),
        'arguments': list(command.arguments),
        'profile_id': command.profile_id,
        'profile_fingerprint': command.profile_fingerprint,
    }


def _executed_sha256(arguments: object) -> str:
    if not isinstance(arguments, list) or not all(
        isinstance(item, str) for item in arguments
    ):
        raise AstArtifactError('AST command 字段无效')
    return hashlib.sha256(_canonical_json(arguments)).hexdigest()


def _manifest_identity(
    *,
    source_relative: str,
    source_sha256: str,
    revision: SourceRevision,
    entry: str | None,
    profile: HeaderProfile,
    command: NormalizedCommand,
    evidence: CommandEvidence,
    clang_version: str,
    ast_sha256: str,
    diagnostics_sha256: str,
    executed_sha256: str,
) -> dict[str, object]:
    return {
        'source': source_relative,
        'source_sha256': source_sha256,
        'source_commit': revision.commit,
        'entry': entry,
        'profile_fingerprint': profile.fingerprint,
        'command_sha256': command_fingerprint(command),
        'command_input_sha256': evidence.sha256,
        'clang_version': clang_version,
        'ast_sha256': ast_sha256,
        'diagnostics_sha256': diagnostics_sha256,
        'executed_sha256': executed_sha256,
    }


def prepare_ast_artifact(
    *,
    project_root: Path,
    source: Path,
    profile: HeaderProfile,
    entry: str | None = None,
    compile_database: Path | None = None,
    normalized_command: Path | None = None,
    artifact_root: Path | None = None,
) -> AstArtifactBundle:
    root = project_root.resolve()
    source = _project_path(root, source, 'source')
    if not source.is_file():
        raise AstArtifactError(f'source 不存在：{source}')
    revision = resolve_source_revision(source, project_root=root)
    paddle_root = root / '.workspace' / 'paddle'
    if source.is_relative_to(paddle_root.resolve()) and (
        revision.commit != profile.paddle_commit
    ):
        raise AstArtifactError('Paddle source commit 与固定 profile 不一致')
    command, evidence = _command_input(
        project_root=root,
        source=source,
        profile=profile,
        compile_database=compile_database,
        normalized_command=normalized_command,
    )
    try:
        frontend = ClangAstFrontend(
            clang=profile.clang,
            cache_dir=root / '.workspace' / 'cache' / 'clang-ast',
        )
    except AstParseError as error:
        raise AstArtifactError(str(error)) from error
    artifacts = (
        artifact_root or root / '.workspace' / 'ast-artifacts'
    ).resolve()
    artifacts.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.ast-artifact.', dir=artifacts))
    try:
        try:
            unit = frontend.parse(command, filter_name=entry)
            if entry is not None:
                unit.require_function(entry)
        except (AstParseError, KeyError, ValueError) as error:
            raise AstArtifactError(str(error)) from error
        ast_path = temporary / _AST
        command_path = temporary / _COMMAND
        diagnostics_path = temporary / _DIAGNOSTICS
        _write_json(ast_path, unit.to_dict())
        _write_json(command_path, _command_payload(command, project_root=root))
        diagnostics_path.write_text(unit.diagnostics, encoding='utf-8')
        ast_sha256 = _sha256(ast_path)
        diagnostics_sha256 = _sha256(diagnostics_path)
        executed_sha256 = _executed_sha256(list(unit.command))
        identity = _manifest_identity(
            source_relative=_relative(root, source, 'source'),
            source_sha256=_sha256(source),
            revision=revision,
            entry=entry,
            profile=profile,
            command=command,
            evidence=evidence,
            clang_version=frontend.clang_version,
            ast_sha256=ast_sha256,
            diagnostics_sha256=diagnostics_sha256,
            executed_sha256=executed_sha256,
        )
        artifact_id = (
            'ast-' + hashlib.sha256(_canonical_json(identity)).hexdigest()[:24]
        )
        directory = artifacts / artifact_id
        if directory.exists():
            shutil.rmtree(temporary, ignore_errors=True)
            return load_ast_artifact_bundle(
                directory=directory,
                project_root=root,
                profile=profile,
                from_cache=unit.from_cache,
            )
        manifest = {
            'schema_version': AST_ARTIFACT_SCHEMA_VERSION,
            'artifact_id': artifact_id,
            'source': {
                'path': _relative(root, source, 'source'),
                'sha256': _sha256(source),
                'repository': _relative(
                    root, revision.repository, 'source repository'
                ),
                'commit': revision.commit,
            },
            'entry': entry,
            'profile': {
                'id': profile.profile_id,
                'fingerprint': profile.fingerprint,
                'manifest': _relative(
                    root, profile.manifest_path, 'profile manifest'
                ),
                'paddle_commit': profile.paddle_commit,
            },
            'clang': {
                'path': _relative(root, profile.clang, 'workspace Clang'),
                'version': frontend.clang_version,
            },
            'command': {
                'input_kind': evidence.kind,
                'input_path': _relative(root, evidence.path, 'command input'),
                'input_sha256': evidence.sha256,
                'database_sha256': evidence.database_sha256,
                'origin': evidence.origin,
                'normalized_path': _COMMAND.as_posix(),
                'normalized_file_sha256': _sha256(command_path),
                'normalized_sha256': command_fingerprint(command),
                'executed_sha256': executed_sha256,
            },
            'ast': {
                'path': _AST.as_posix(),
                'sha256': ast_sha256,
                'format': 'normalized-clang-ast-v1',
                'node_count': len(unit.root.walk()),
            },
            'diagnostics': {
                'path': _DIAGNOSTICS.as_posix(),
                'sha256': diagnostics_sha256,
                'line_count': len(unit.diagnostics.splitlines()),
            },
        }
        _write_json(temporary / _MANIFEST, manifest)
        temporary.rename(directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return load_ast_artifact_bundle(
        directory=directory,
        project_root=root,
        profile=profile,
        from_cache=unit.from_cache,
    )


def _object_field(value: object, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise AstArtifactError(f'AST manifest 缺少对象字段：{field}')
    return value


def load_ast_artifact_bundle(
    *,
    directory: Path,
    project_root: Path,
    profile: HeaderProfile,
    from_cache: bool = True,
) -> AstArtifactBundle:
    root = project_root.resolve()
    directory = _project_path(root, directory, 'AST artifact directory')
    manifest_path = directory / _MANIFEST
    manifest = _read_object(manifest_path, 'AST manifest')
    if set(manifest) != _MANIFEST_FIELDS or manifest.get('schema_version') != 1:
        raise AstArtifactError('AST manifest 字段或版本无效')
    artifact_id = manifest.get('artifact_id')
    if not isinstance(artifact_id, str) or directory.name != artifact_id:
        raise AstArtifactError('AST artifact_id 与目录不一致')
    source_data = _object_field(manifest.get('source'), 'source')
    profile_data = _object_field(manifest.get('profile'), 'profile')
    clang_data = _object_field(manifest.get('clang'), 'clang')
    command_data = _object_field(manifest.get('command'), 'command')
    ast_data = _object_field(manifest.get('ast'), 'ast')
    diagnostics_data = _object_field(manifest.get('diagnostics'), 'diagnostics')
    for value, fields, label in (
        (source_data, _SOURCE_FIELDS, 'source'),
        (profile_data, _PROFILE_FIELDS, 'profile'),
        (clang_data, _CLANG_FIELDS, 'clang'),
        (command_data, _COMMAND_FIELDS, 'command'),
        (ast_data, _AST_FIELDS, 'ast'),
        (diagnostics_data, _DIAGNOSTICS_FIELDS, 'diagnostics'),
    ):
        if set(value) != fields:
            raise AstArtifactError(f'AST manifest 的 {label} 字段无效')
    source = _project_path(root, Path(str(source_data.get('path'))), 'source')
    source_sha256 = str(source_data.get('sha256'))
    if (
        _SHA256.fullmatch(source_sha256) is None
        or _sha256(source) != source_sha256
    ):
        raise AstArtifactError('AST artifact 的 source 缺失或发生变化')
    revision = resolve_source_revision(source, project_root=root)
    if source_data.get('commit') != revision.commit or source_data.get(
        'repository'
    ) != _relative(root, revision.repository, 'source repository'):
        raise AstArtifactError('AST artifact 的 source revision 发生变化')
    if (
        profile_data.get('id') != profile.profile_id
        or profile_data.get('fingerprint') != profile.fingerprint
        or profile_data.get('paddle_commit') != profile.paddle_commit
        or profile_data.get('manifest')
        != _relative(root, profile.manifest_path, 'profile manifest')
    ):
        raise AstArtifactError('AST artifact 与固定 profile 不一致')
    try:
        current_frontend = ClangAstFrontend(
            clang=profile.clang,
            cache_dir=root / '.workspace' / 'cache' / 'clang-ast',
        )
    except AstParseError as error:
        raise AstArtifactError(str(error)) from error
    if (
        clang_data.get('path')
        != _relative(root, profile.clang, 'workspace Clang')
        or clang_data.get('version') != current_frontend.clang_version
    ):
        raise AstArtifactError('AST artifact 的 Clang 记录无效')
    input_path = _project_path(
        root, Path(str(command_data.get('input_path'))), 'command input'
    )
    if _sha256(input_path) != command_data.get('input_sha256'):
        raise AstArtifactError('AST artifact 的 command input 发生变化')
    input_kind = command_data.get('input_kind')
    if input_kind == 'compile-database':
        if (
            command_data.get('database_sha256')
            != command_data.get('input_sha256')
            or command_data.get('origin') != 'compile_commands.json'
        ):
            raise AstArtifactError('AST artifact 的 compile database 记录无效')
    elif input_kind == 'normalized-command':
        if (
            command_data.get('database_sha256') is not None
            or command_data.get('origin') != 'normalized-command-v1'
        ):
            raise AstArtifactError('AST artifact 的 normalized input 记录无效')
    else:
        raise AstArtifactError('AST artifact 的 command input 类型无效')
    command_path = directory / str(command_data.get('normalized_path'))
    if command_data.get('normalized_path') != _COMMAND.as_posix() or _sha256(
        command_path
    ) != command_data.get('normalized_file_sha256'):
        raise AstArtifactError('AST artifact 的 normalized command 发生变化')
    command = _load_normalized_command(
        command_path,
        project_root=root,
        source=source,
        profile=profile,
    )
    command_sha256 = command_fingerprint(command)
    if command_sha256 != command_data.get('normalized_sha256'):
        raise AstArtifactError('AST artifact 的 command hash 不一致')
    ast_path = directory / str(ast_data.get('path'))
    if ast_data.get('path') != _AST.as_posix() or _sha256(
        ast_path
    ) != ast_data.get('sha256'):
        raise AstArtifactError('AST artifact 的 AST 文件发生变化')
    ast_value = _read_object(ast_path, 'normalized AST')
    unit = AstUnit.from_dict(ast_value)
    if unit.source.resolve() != source:
        raise AstArtifactError('normalized AST 与 source 不一致')
    if unit.source_sha256 != source_sha256:
        raise AstArtifactError('normalized AST 与 source hash 不一致')
    if _executed_sha256(list(unit.command)) != command_data.get(
        'executed_sha256'
    ):
        raise AstArtifactError('normalized AST 与 executed command 不一致')
    node_count = ast_data.get('node_count')
    if not isinstance(node_count, int) or node_count != len(unit.root.walk()):
        raise AstArtifactError('AST artifact 的节点摘要不一致')
    entry = manifest.get('entry')
    if entry is not None and not isinstance(entry, str):
        raise AstArtifactError('AST artifact 的 entry 无效')
    if entry is not None:
        try:
            unit.require_function(entry)
        except KeyError as error:
            raise AstArtifactError(str(error)) from error
    diagnostics_path = directory / str(diagnostics_data.get('path'))
    if diagnostics_data.get('path') != _DIAGNOSTICS.as_posix() or _sha256(
        diagnostics_path
    ) != diagnostics_data.get('sha256'):
        raise AstArtifactError('AST artifact 的诊断文件发生变化')
    try:
        line_count = len(
            diagnostics_path.read_text(encoding='utf-8').splitlines()
        )
    except (OSError, UnicodeError) as error:
        raise AstArtifactError('AST artifact 的诊断文件无法读取') from error
    if line_count != diagnostics_data.get('line_count'):
        raise AstArtifactError('AST artifact 的诊断摘要不一致')
    identity = _manifest_identity(
        source_relative=str(source_data.get('path')),
        source_sha256=source_sha256,
        revision=revision,
        entry=entry,
        profile=profile,
        command=command,
        evidence=CommandEvidence(
            kind=str(command_data.get('input_kind')),
            path=input_path,
            sha256=str(command_data.get('input_sha256')),
            database_sha256=(
                command_data.get('database_sha256')
                if isinstance(command_data.get('database_sha256'), str)
                else None
            ),
            origin=str(command_data.get('origin')),
        ),
        clang_version=str(clang_data.get('version')),
        ast_sha256=str(ast_data.get('sha256')),
        diagnostics_sha256=str(diagnostics_data.get('sha256')),
        executed_sha256=str(command_data.get('executed_sha256')),
    )
    expected_id = (
        'ast-' + hashlib.sha256(_canonical_json(identity)).hexdigest()[:24]
    )
    if expected_id != artifact_id:
        raise AstArtifactError('AST artifact 的稳定身份不一致')
    return AstArtifactBundle(
        artifact_id=artifact_id,
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        source=source,
        source_sha256=source_sha256,
        source_commit=revision.commit,
        command_sha256=command_sha256,
        ast=ast_path,
        ast_sha256=str(ast_data.get('sha256')),
        diagnostics_sha256=str(diagnostics_data.get('sha256')),
        node_count=node_count,
        entry=entry,
        from_cache=from_cache,
    )
