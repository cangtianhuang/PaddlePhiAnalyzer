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
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..canonical_io import canonical_json, sha256_file
from .compile_db import NormalizedCommand, cuda_device_syntax_command
from .recipe import ParseRecipe, command_fingerprint

_CACHE_SCHEMA_VERSION = '2'
_ALLOWED_ENVIRONMENT = (
    'LANG',
    'LC_ALL',
    'LC_CTYPE',
    'TEMP',
    'TMP',
    'TMPDIR',
)
_CALL_KINDS = frozenset(
    {
        'CallExpr',
        'CXXMemberCallExpr',
        'CXXOperatorCallExpr',
        'CXXConstructExpr',
        'CXXTemporaryObjectExpr',
        'CXXUnresolvedConstructExpr',
        'CXXNewExpr',
    }
)
_CALLEE_KINDS = frozenset(
    {
        'DeclRefExpr',
        'UnresolvedLookupExpr',
        'DependentScopeDeclRefExpr',
        'MemberExpr',
        'CXXDependentScopeMemberExpr',
    }
)
_CALLABLE_REFERENCES = frozenset(
    {
        'FunctionDecl',
        'FunctionTemplateDecl',
        'CXXMethodDecl',
        'CXXConstructorDecl',
        'CXXConversionDecl',
    }
)
_CONSTRUCT_KINDS = frozenset(
    {
        'CXXConstructExpr',
        'CXXTemporaryObjectExpr',
        'CXXUnresolvedConstructExpr',
    }
)
_UNRESOLVED_CALLEE_KINDS = frozenset(
    {
        'UnresolvedLookupExpr',
        'DependentScopeDeclRefExpr',
        'CXXDependentScopeMemberExpr',
    }
)


def clang_subprocess_environment(
    *, include_runtime_library_path: bool = False
) -> dict[str, str]:
    environment = {
        name: os.environ[name]
        for name in _ALLOWED_ENVIRONMENT
        if name in os.environ
    }
    if include_runtime_library_path:
        workspace_entries = [
            item
            for item in os.environ.get('LD_LIBRARY_PATH', '').split(os.pathsep)
            if item and '/.workspace/toolchain/' in f'/{item.strip("/")}/'
        ]
        if workspace_entries:
            environment['LD_LIBRARY_PATH'] = os.pathsep.join(workspace_entries)
    return environment


@dataclass(frozen=True)
class SourceLocation:
    file: str | None
    line: int | None
    column: int | None

    def to_dict(self) -> dict[str, object]:
        return {
            'file': self.file,
            'line': self.line,
            'column': self.column,
        }


@dataclass(frozen=True)
class AstNode:
    kind: str
    node_id: str | None
    name: str | None
    type_name: str | None
    canonical_type_name: str | None
    callable_type_name: str | None
    value: str | None
    opcode: str | None
    cast_kind: str | None
    value_category: str | None
    referenced_name: str | None
    referenced_kind: str | None
    referenced_decl_id: str | None
    referenced_member_decl_id: str | None
    owner_name: str | None
    mangled_name: str | None
    is_implicit: bool
    is_explicitly_defaulted: bool
    has_else: bool
    location: SourceLocation | None
    children: tuple['AstNode', ...]

    def to_dict(self) -> dict[str, object]:
        return {
            'kind': self.kind,
            'node_id': self.node_id,
            'name': self.name,
            'type_name': self.type_name,
            'canonical_type_name': self.canonical_type_name,
            'callable_type_name': self.callable_type_name,
            'value': self.value,
            'opcode': self.opcode,
            'cast_kind': self.cast_kind,
            'value_category': self.value_category,
            'referenced_name': self.referenced_name,
            'referenced_kind': self.referenced_kind,
            'referenced_decl_id': self.referenced_decl_id,
            'referenced_member_decl_id': self.referenced_member_decl_id,
            'owner_name': self.owner_name,
            'mangled_name': self.mangled_name,
            'is_implicit': self.is_implicit,
            'is_explicitly_defaulted': self.is_explicitly_defaulted,
            'has_else': self.has_else,
            'location': (
                self.location.to_dict() if self.location is not None else None
            ),
            'children': [child.to_dict() for child in self.children],
        }

    def walk(self) -> tuple['AstNode', ...]:
        nodes = []
        stack = [self]
        while stack:
            node = stack.pop()
            nodes.append(node)
            stack.extend(reversed(node.children))
        return tuple(nodes)

    def find_all(self, kind: str) -> tuple['AstNode', ...]:
        return tuple(node for node in self.walk() if node.kind == kind)


def _semantic_node_payload(value: object) -> object:
    """Remove source locations while retaining AST meaning for identity."""
    if isinstance(value, dict):
        return {
            key: _semantic_node_payload(item)
            for key, item in value.items()
            if key != 'location'
        }
    if isinstance(value, list):
        return [_semantic_node_payload(item) for item in value]
    return value


def _deduplicate_nodes(nodes: tuple[AstNode, ...]) -> tuple[AstNode, ...]:
    seen: set[bytes] = set()
    unique: list[AstNode] = []
    for node in nodes:
        identity = canonical_json(_semantic_node_payload(node.to_dict()))
        if identity in seen:
            continue
        seen.add(identity)
        unique.append(node)
    return tuple(unique)


def _normalized_callable_type(value: str | None) -> str | None:
    """Normalize harmless Clang spacing differences in callable types."""
    if not isinstance(value, str):
        return None
    value = re.sub(r'\s+', ' ', value.strip())
    return re.sub(r'\s*([*&(),<>])\s*', r'\1', value)


def _filtered_qualified_matches(
    root: AstNode, name: str
) -> tuple[AstNode, ...]:
    """Recover namespace qualification omitted by ``-ast-dump-filter``."""
    if '::' not in name:
        return ()
    parts = name.split('::')
    short_name = parts[-1]
    owner_suffix = parts[-2]
    function_kinds = {
        'FunctionDecl',
        'CXXMethodDecl',
        'CXXConstructorDecl',
        'CXXConversionDecl',
    }
    return tuple(
        node
        for node in root.walk()
        if node.kind in function_kinds
        and node.name == short_name
        and (
            node.owner_name is None
            or node.owner_name == owner_suffix
            or node.owner_name.endswith(f'::{owner_suffix}')
        )
    )


@dataclass(frozen=True)
class AstUnit:
    root: AstNode
    source: Path
    command: tuple[str, ...]
    from_cache: bool
    diagnostics: str = ''
    source_sha256: str | None = None
    returncode: int = 0

    def find_functions(self, name: str) -> tuple[AstNode, ...]:
        function_kinds = {
            'FunctionDecl',
            'CXXMethodDecl',
            'CXXConstructorDecl',
            'CXXConversionDecl',
        }
        matches = tuple(
            node
            for node in self.root.walk()
            if node.kind in function_kinds
            and (
                node.name == name
                if '::' not in name
                else self.qualified_function_name(node) == name
            )
        )
        if matches:
            return matches
        if '::' in name:
            filtered = _filtered_qualified_matches(self.root, name)
            if filtered:
                return filtered
            short_name = name.rsplit('::', 1)[-1]
            constructor_fallback = tuple(
                node
                for node in self.root.walk()
                if node.kind == 'CXXConstructorDecl'
                and node.name == short_name
                and node.owner_name is not None
                and node.owner_name.rsplit('::', 1)[-1] == short_name
            )
            if constructor_fallback:
                return constructor_fallback
        return ()

    @staticmethod
    def qualified_function_name(node: AstNode) -> str | None:
        if not node.name:
            return None
        return (
            f'{node.owner_name}::{node.name}' if node.owner_name else node.name
        )

    def referenced_member(self, node: AstNode) -> AstNode | None:
        """Find the declaration identified by a normalized member reference."""
        reference_id = node.referenced_member_decl_id
        if reference_id is None:
            return None
        return next(
            (
                candidate
                for candidate in self.root.walk()
                if candidate.node_id == reference_id
            ),
            None,
        )

    def qualified_member_name(self, node: AstNode) -> str | None:
        """Return a stable owner-qualified name for an exact member reference."""
        if node.kind not in {
            'MemberExpr',
            'CXXDependentScopeMemberExpr',
        }:
            return None
        declaration = self.referenced_member(node)
        if (
            declaration is not None
            and declaration.name
            and declaration.owner_name
        ):
            return f'{declaration.owner_name}::{declaration.name}'
        if not node.name:
            return None
        receiver = next(iter(node.children), None)
        if receiver is None:
            return None
        receiver_type = receiver.canonical_type_name or receiver.type_name
        owner = _member_receiver_owner(receiver_type)
        return f'{owner}::{node.name}' if owner else None

    def _referenced_declaration(self, node: AstNode) -> AstNode | None:
        reference_id = node.referenced_decl_id or node.referenced_member_decl_id
        if reference_id is None:
            return None
        return next(
            (
                candidate
                for candidate in self.root.walk()
                if candidate.node_id == reference_id
            ),
            None,
        )

    def _qualified_callee_name(self, node: AstNode, fallback: str) -> str:
        qualified = self.qualified_member_name(node)
        if qualified:
            return qualified
        declaration = self._referenced_declaration(node)
        if declaration is not None:
            qualified = self.qualified_function_name(declaration)
            if qualified:
                return qualified
        return fallback

    def call_target(self, node: AstNode) -> tuple[str, bool, str | None]:
        """Identify one call, constructor, or member target from an AST node."""
        if node.kind in _CONSTRUCT_KINDS:
            type_name = node.canonical_type_name or node.type_name
            if isinstance(type_name, str) and type_name:
                return (
                    f'construct:{type_name}',
                    node.kind != 'CXXUnresolvedConstructExpr',
                    node.callable_type_name,
                )
            return '<unknown-constructor>', False, node.callable_type_name
        for child in node.walk():
            if child.kind not in _CALLEE_KINDS:
                continue
            if child.referenced_kind not in _CALLABLE_REFERENCES:
                continue
            name = child.referenced_name or child.name
            if isinstance(name, str) and name:
                return (
                    self._qualified_callee_name(child, name),
                    True,
                    child.type_name or child.canonical_type_name,
                )
        for child in node.walk():
            if child.kind not in _CALLEE_KINDS:
                continue
            name = child.referenced_name or child.name
            if isinstance(name, str) and name:
                return (
                    self._qualified_callee_name(child, name),
                    child.kind not in _UNRESOLVED_CALLEE_KINDS,
                    child.type_name or child.canonical_type_name,
                )
        if isinstance(node.referenced_name, str) and node.referenced_name:
            return (
                self._qualified_callee_name(node, node.referenced_name),
                True,
                node.callable_type_name,
            )
        if isinstance(node.name, str) and node.name:
            resolved = node.kind not in _UNRESOLVED_CALLEE_KINDS
            return (
                self._qualified_callee_name(node, node.name),
                resolved,
                node.type_name or node.canonical_type_name,
            )
        return '<unknown>', False, None

    def source_location(
        self, node: AstNode, *, project_root: Path
    ) -> dict[str, object] | None:
        """Project a node location onto the analysis root when possible."""
        value = node.location
        if value is None or not isinstance(value.file, str):
            return None
        path = Path(value.file)
        try:
            path_value = (
                path.resolve().relative_to(project_root.resolve()).as_posix()
            )
        except ValueError:
            path_value = path.as_posix()
        return {'path': path_value, 'line': value.line, 'column': value.column}

    def resolve_function(
        self,
        name: str,
        *,
        expected_type: str | None = None,
        expected_template_type: str | None = None,
    ) -> AstNode:
        """Resolve one function definition without silently choosing overloads."""
        matches = self.find_functions(name)
        # Filtered Clang dumps can omit namespace owners. Keep all matching
        # unowned candidates here so signature/template filtering can still
        # select the exact qualified function without guessing.
        if not matches and '::' in name:
            matches = _filtered_qualified_matches(self.root, name)
        definitions = tuple(
            node
            for node in matches
            if any(child.kind == 'CompoundStmt' for child in node.children)
        )
        if expected_type is not None:
            typed = tuple(
                node
                for node in matches
                if _normalized_callable_type(node.type_name)
                == _normalized_callable_type(expected_type)
            )
            typed_definitions = tuple(
                node
                for node in typed
                if any(child.kind == 'CompoundStmt' for child in node.children)
            )
            candidates = typed_definitions or typed or definitions or matches
        else:
            candidates = definitions or matches
        if expected_template_type is not None:
            explicit_template_candidates = tuple(
                node
                for node in candidates
                if any(
                    child.kind == 'TemplateArgument'
                    and child.type_name is not None
                    for child in node.children
                )
            )
            if explicit_template_candidates:
                candidates = tuple(
                    node
                    for node in explicit_template_candidates
                    if any(
                        child.kind == 'TemplateArgument'
                        and child.type_name == expected_template_type
                        for child in node.children
                    )
                )
        candidates = _deduplicate_nodes(candidates)
        if len(candidates) == 1:
            return candidates[0]
        raise FunctionResolutionError(
            name,
            candidates or definitions or matches,
            expected_type=expected_type,
            expected_template_type=expected_template_type,
        )

    def require_function(self, name: str) -> AstNode:
        matches = self.find_functions(name)
        if not matches and '::' in name:
            matches = _filtered_qualified_matches(self.root, name)
        if matches:
            with_body = tuple(
                node
                for node in matches
                if any(child.kind == 'CompoundStmt' for child in node.children)
            )
            return with_body[0] if with_body else matches[0]
        raise KeyError(f'AST 中不存在函数：{name}')

    def is_trivial_defaulted_constructor(self, function: AstNode) -> bool:
        """Prove a defaulted constructor has no member/base initialization."""
        if (
            function.kind != 'CXXConstructorDecl'
            or not function.is_implicit
            or not function.is_explicitly_defaulted
        ):
            return False

        def find_record(node: AstNode) -> AstNode | None:
            for child in node.children:
                if child is function:
                    return node if node.kind == 'CXXRecordDecl' else None
                result = find_record(child)
                if result is not None:
                    return result
            return None

        record = find_record(self.root)
        if record is None:
            return False
        return not any(
            child.kind in {'FieldDecl', 'IndirectFieldDecl', 'CXXBaseSpecifier'}
            for child in record.children
        )

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            'source': str(self.source),
            'command': list(self.command),
            'root': self.root.to_dict(),
        }
        if self.source_sha256 is not None:
            payload['source_sha256'] = self.source_sha256
        return payload

    @classmethod
    def from_dict(
        cls, payload: dict[str, Any], *, project_root: Path | None = None
    ) -> 'AstUnit':
        """Restore a normalized AST artifact without invoking Clang."""
        source = payload.get('source')
        command = payload.get('command')
        root = payload.get('root')
        if not isinstance(source, str) or not source:
            raise ValueError('AST artifact 缺少 source')
        if not isinstance(command, list) or not all(
            isinstance(item, str) for item in command
        ):
            raise ValueError('AST artifact 的 command 结构无效')
        if not isinstance(root, dict):
            raise ValueError('AST artifact 缺少 root')
        source_path = Path(source)
        if project_root is not None and not source_path.is_absolute():
            source_path = (project_root / source_path).resolve()
        return cls(
            root=_ast_node(root, project_root=project_root),
            source=source_path,
            command=tuple(command),
            from_cache=True,
            diagnostics=str(payload.get('diagnostics') or ''),
            source_sha256=(
                payload.get('source_sha256')
                if isinstance(payload.get('source_sha256'), str)
                else None
            ),
            returncode=(
                payload.get('returncode')
                if isinstance(payload.get('returncode'), int)
                else 0
            ),
        )


class AstParseError(RuntimeError):
    def __init__(
        self,
        command: tuple[str, ...],
        stderr: str,
        returncode: int | None,
        *,
        has_function_definition: bool = False,
    ) -> None:
        self.command = command
        self.stderr = stderr
        self.returncode = returncode
        self.has_function_definition = has_function_definition
        super().__init__(
            f'Clang AST 解析失败，退出码 {returncode}：'
            f'{" ".join(command)}\n{stderr}'
        )


class FunctionResolutionError(ValueError):
    """Raised when an entry name does not identify one function definition."""

    def __init__(
        self,
        name: str,
        candidates: tuple[AstNode, ...],
        *,
        expected_type: str | None = None,
        expected_template_type: str | None = None,
    ) -> None:
        self.name = name
        self.candidates = candidates
        self.expected_type = expected_type
        self.expected_template_type = expected_template_type
        detail = ', '.join(
            sorted(
                {
                    f'{candidate.owner_name}::{candidate.name}: '
                    f'{candidate.type_name or "<unknown type>"}'
                    if candidate.owner_name and candidate.name
                    else candidate.type_name or '<unknown type>'
                    for candidate in candidates
                }
            )
        )
        qualifier = (
            f' matching type {expected_type!r}'
            if expected_type is not None
            else ''
        )
        template_qualifier = (
            f' and template type {expected_template_type!r}'
            if expected_template_type is not None
            else ''
        )
        super().__init__(
            f'函数入口 {name!r}{qualifier}{template_qualifier} '
            f'无法唯一解析；候选类型：{detail}'
        )


def _member_receiver_owner(type_name: str | None) -> str | None:
    """Normalize a member receiver's static record type for call identity."""
    if not isinstance(type_name, str) or not type_name:
        return None
    owner = re.sub(r'\b(?:const|volatile|class|struct|union)\s+', '', type_name)
    owner = owner.replace('&&', '').replace('&', '').replace('*', '').strip()
    return owner or None


def _source_location(
    payload: dict[str, Any], *, project_root: Path | None = None
) -> SourceLocation | None:
    location = payload.get('loc')
    if not isinstance(location, dict):
        location = payload.get('location')
    if not isinstance(location, dict):
        range_payload = payload.get('range')
        if isinstance(range_payload, dict):
            location = range_payload.get('begin')
    if not isinstance(location, dict):
        return None
    for nested_name in ('expansionLoc', 'spellingLoc'):
        nested = location.get(nested_name)
        if isinstance(nested, dict):
            location = nested
            break
    file_value = location.get('file')
    if (
        project_root is not None
        and isinstance(file_value, str)
        and file_value
        and not Path(file_value).is_absolute()
    ):
        file_value = str((project_root / file_value).resolve())
    return SourceLocation(
        file=file_value,
        line=location.get('line'),
        column=location.get('col'),
    )


def _merge_location(
    location: SourceLocation | None,
    parent: SourceLocation | None,
) -> SourceLocation | None:
    if location is None:
        return parent
    if parent is None:
        return location
    return SourceLocation(
        file=location.file or parent.file,
        line=location.line or parent.line,
        column=location.column,
    )


def _ast_node(
    payload: dict[str, Any],
    parent_location: SourceLocation | None = None,
    parent_owner: str | None = None,
    *,
    project_root: Path | None = None,
) -> AstNode:
    type_payload = payload.get('type')
    type_name = (
        type_payload.get('qualType') if isinstance(type_payload, dict) else None
    )
    canonical_type_name = (
        type_payload.get('desugaredQualType')
        if isinstance(type_payload, dict)
        else None
    )
    if not isinstance(type_name, str):
        normalized_type = payload.get('type_name')
        type_name = (
            normalized_type if isinstance(normalized_type, str) else None
        )
    if not isinstance(canonical_type_name, str):
        normalized_type = payload.get('canonical_type_name')
        canonical_type_name = (
            normalized_type if isinstance(normalized_type, str) else type_name
        )
    callable_payload = payload.get('ctorType')
    callable_type_name = (
        callable_payload.get('qualType')
        if isinstance(callable_payload, dict)
        else payload.get('callable_type_name')
    )
    if not isinstance(callable_type_name, str):
        callable_type_name = None
    location = _merge_location(
        _source_location(payload, project_root=project_root), parent_location
    )
    raw_children = payload.get('inner')
    if not isinstance(raw_children, list):
        raw_children = payload.get('children', ())
    record_name = payload.get('name')
    owner_name = parent_owner
    if (
        payload.get('kind')
        in {
            'CXXRecordDecl',
            'RecordDecl',
            'NamespaceDecl',
        }
        and isinstance(record_name, str)
        and record_name
    ):
        owner_name = (
            f'{parent_owner}::{record_name}' if parent_owner else record_name
        )
    children = tuple(
        _ast_node(
            child,
            location,
            owner_name,
            project_root=project_root,
        )
        for child in raw_children
        if isinstance(child, dict)
    )
    referenced = payload.get('referencedDecl')
    if not isinstance(referenced, dict):
        referenced = {
            'name': payload.get('referenced_name'),
            'kind': payload.get('referenced_kind'),
        }
    return AstNode(
        kind=str(payload.get('kind', 'Unknown')),
        node_id=payload.get('id'),
        name=payload.get('name'),
        type_name=type_name,
        canonical_type_name=canonical_type_name,
        callable_type_name=callable_type_name,
        value=payload.get('value'),
        opcode=payload.get('opcode'),
        cast_kind=payload.get('castKind') or payload.get('cast_kind'),
        value_category=payload.get('valueCategory')
        or payload.get('value_category'),
        referenced_name=referenced.get('name'),
        referenced_kind=referenced.get('kind'),
        referenced_decl_id=(
            referenced.get('id')
            if isinstance(referenced.get('id'), str)
            else payload.get('referenced_decl_id')
        ),
        referenced_member_decl_id=(
            payload.get('referencedMemberDecl')
            if isinstance(payload.get('referencedMemberDecl'), str)
            else payload.get('referenced_member_decl_id')
        ),
        owner_name=parent_owner,
        mangled_name=(
            payload.get('mangledName')
            if isinstance(payload.get('mangledName'), str)
            else payload.get('mangled_name')
        ),
        is_implicit=payload.get('isImplicit') is True
        or payload.get('is_implicit') is True,
        is_explicitly_defaulted=(
            payload.get('explicitlyDefaulted') == 'default'
            or payload.get('explicitlyDefaulted') is True
            or payload.get('is_explicitly_defaulted') is True
        ),
        has_else=(
            payload.get('hasElse') is True or payload.get('has_else') is True
        ),
        location=location,
        children=children,
    )


def _json_ast_payload(text: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    payloads: list[dict[str, Any]] = []
    index = 0
    while index < len(text):
        while index < len(text) and text[index].isspace():
            index += 1
        if index >= len(text):
            break
        payload, index = decoder.raw_decode(text, index)
        if not isinstance(payload, dict):
            raise json.JSONDecodeError('AST 根节点不是对象', text, index)
        payloads.append(payload)
    if not payloads:
        raise json.JSONDecodeError('Clang 没有返回 JSON AST', text, 0)
    if len(payloads) == 1:
        return payloads[0]
    return {
        'kind': 'TranslationUnitDecl',
        'inner': payloads,
    }


class ClangAstFrontend:
    def __init__(
        self,
        *,
        clang: Path,
        cache_dir: Path,
        timeout_seconds: int = 60,
    ) -> None:
        self.clang = clang.resolve()
        self.cache_dir = cache_dir
        self.timeout_seconds = timeout_seconds
        self.environment = clang_subprocess_environment(
            include_runtime_library_path='.workspace/toolchain'
            in str(self.clang)
        )
        self.clang_version = self._read_clang_version()

    def _read_clang_version(self) -> str:
        arguments = (str(self.clang), '--version')
        try:
            result = subprocess.run(
                list(arguments),
                check=True,
                capture_output=True,
                text=True,
                env=self.environment,
            )
        except subprocess.CalledProcessError as error:
            raise AstParseError(
                arguments,
                error.stderr or '',
                error.returncode,
            ) from error
        except OSError as error:
            raise AstParseError(arguments, str(error), None) from error
        lines = result.stdout.splitlines()
        if not lines:
            raise AstParseError(arguments, 'Clang 没有返回版本信息', 0)
        return lines[0]

    def _cache_path(
        self,
        command: NormalizedCommand,
        arguments: tuple[str, ...],
        recipe: ParseRecipe | None,
    ) -> Path:
        digest = hashlib.sha256()
        digest.update(_CACHE_SCHEMA_VERSION.encode())
        digest.update(self.clang_version.encode())
        digest.update((command.profile_id or '').encode())
        digest.update((command.profile_fingerprint or '').encode())
        digest.update((recipe.fingerprint if recipe else '').encode())
        digest.update(canonical_json(self.environment))
        digest.update('\0'.join(arguments).encode())
        digest.update(command.source.read_bytes())
        return self.cache_dir / f'{digest.hexdigest()}.json'

    @staticmethod
    def _cache_metadata_path(cache_path: Path) -> Path:
        return cache_path.with_suffix('.diagnostics')

    @staticmethod
    def _has_function_definition(root: AstNode, name: str) -> bool:
        short_name = name.rsplit('::', 1)[-1]
        function_kinds = {
            'FunctionDecl',
            'CXXMethodDecl',
            'CXXConstructorDecl',
            'CXXConversionDecl',
        }
        return any(
            node.kind in function_kinds
            and node.name in {name, short_name}
            and any(child.kind == 'CompoundStmt' for child in node.children)
            for node in root.walk()
        )

    def _keep_diagnostic_dump(
        self,
        root: AstNode,
        *,
        filter_name: str | None,
        allow_diagnostics: bool,
        keep_definition: bool,
    ) -> bool:
        if not (allow_diagnostics or keep_definition):
            return False
        return filter_name is not None and self._has_function_definition(
            root, filter_name
        )

    def parse(
        self,
        command: NormalizedCommand,
        *,
        filter_name: str | None = None,
        recipe: ParseRecipe | None = None,
        allow_diagnostics: bool = False,
    ) -> AstUnit:
        keep_cuda_body = filter_name is not None and (
            cuda_device_syntax_command(command) is not None
            or '--cuda-device-only' in command.arguments
        )
        host_error: AstParseError | None = None
        try:
            unit: AstUnit | None = self._parse_once(
                command,
                filter_name=filter_name,
                recipe=recipe,
                allow_diagnostics=allow_diagnostics,
                keep_definition=keep_cuda_body,
            )
        except AstParseError as error:
            unit = None
            host_error = error
        else:
            if filter_name is None or self._has_function_definition(
                unit.root, filter_name
            ):
                return unit

        missing_body = (
            host_error is None or not host_error.has_function_definition
        )
        device_command = (
            cuda_device_syntax_command(command) if missing_body else None
        )
        if device_command is not None:
            try:
                device_unit = self._parse_once(
                    device_command,
                    filter_name=filter_name,
                    recipe=None,
                    allow_diagnostics=allow_diagnostics,
                    keep_definition=True,
                )
            except AstParseError as device_error:
                if host_error is not None:
                    raise host_error from device_error
            else:
                if filter_name is None or self._has_function_definition(
                    device_unit.root, filter_name
                ):
                    return device_unit
        if host_error is not None:
            raise host_error
        if unit is None:
            raise AstParseError(command.arguments, 'CUDA 函数体解析失败', None)
        return unit

    def _parse_once(
        self,
        command: NormalizedCommand,
        *,
        filter_name: str | None = None,
        recipe: ParseRecipe | None = None,
        allow_diagnostics: bool = False,
        keep_definition: bool = False,
    ) -> AstUnit:
        if command.diagnostics:
            raise ValueError('存在未处理的编译参数诊断，拒绝执行 Clang')
        if Path(command.arguments[0]).resolve() != self.clang:
            raise ValueError('规范化命令使用的 Clang 与前端配置不一致')
        if recipe is not None:
            if recipe.source.resolve() != command.source.resolve():
                raise ValueError('解析记录中的源码与本次命令不一致')
            if recipe.normalized_command_sha256 != command_fingerprint(command):
                raise ValueError('解析记录中的命令与本次命令不一致')
            if recipe.profile_id != command.profile_id:
                raise ValueError('解析记录中的 profile ID 与命令不一致')
            if recipe.profile_fingerprint != command.profile_fingerprint:
                raise ValueError('解析记录中的 profile 指纹与命令不一致')
            if filter_name is not None and recipe.entry != filter_name:
                raise ValueError('解析记录中的入口函数与本次过滤条件不一致')
            if dict(recipe.environment) != self.environment:
                raise ValueError('解析记录中的子进程环境与本次执行不一致')

        arguments = command.arguments
        if allow_diagnostics and '-ferror-limit=0' not in arguments:
            arguments = (*arguments[:-1], '-ferror-limit=0', arguments[-1])
        if filter_name:
            arguments = (
                *arguments[:-1],
                '-Xclang',
                '-ast-dump-filter',
                '-Xclang',
                filter_name,
                arguments[-1],
            )

        cache_path = self._cache_path(command, arguments, recipe)
        if cache_path.exists():
            payload = _json_ast_payload(cache_path.read_text(encoding='utf-8'))
            diagnostics = ''
            returncode = 0
            metadata_path = self._cache_metadata_path(cache_path)
            if metadata_path.exists():
                try:
                    metadata = json.loads(
                        metadata_path.read_text(encoding='utf-8')
                    )
                except (OSError, UnicodeError, json.JSONDecodeError):
                    metadata = None
                if isinstance(metadata, dict):
                    diagnostics = str(metadata.get('diagnostics') or '')
                    value = metadata.get('returncode')
                    if isinstance(value, int):
                        returncode = value
            root = _ast_node(payload)
            has_definition = filter_name is not None and (
                self._has_function_definition(root, filter_name)
            )
            if returncode != 0 and not (allow_diagnostics or keep_definition):
                raise AstParseError(
                    arguments,
                    diagnostics,
                    returncode,
                    has_function_definition=has_definition,
                )
            if returncode != 0 and not self._keep_diagnostic_dump(
                root,
                filter_name=filter_name,
                allow_diagnostics=allow_diagnostics,
                keep_definition=keep_definition,
            ):
                raise AstParseError(
                    arguments,
                    diagnostics + '\n带诊断 AST 中不存在目标函数定义。',
                    returncode,
                    has_function_definition=has_definition,
                )
            return AstUnit(
                root=root,
                source=command.source,
                command=arguments,
                from_cache=True,
                diagnostics=diagnostics,
                source_sha256=sha256_file(command.source),
                returncode=returncode,
            )

        try:
            result = subprocess.run(
                list(arguments),
                cwd=command.directory,
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                env=self.environment,
            )
        except subprocess.TimeoutExpired as error:
            stderr = error.stderr if isinstance(error.stderr, str) else ''
            raise AstParseError(arguments, stderr, None) from error

        try:
            payload = _json_ast_payload(result.stdout)
        except json.JSONDecodeError as error:
            raise AstParseError(
                arguments,
                f'{result.stderr}\nJSON AST 无法解析：{error}',
                result.returncode,
            ) from error

        root = _ast_node(payload)
        if result.returncode != 0 and not self._keep_diagnostic_dump(
            root,
            filter_name=filter_name,
            allow_diagnostics=allow_diagnostics,
            keep_definition=keep_definition,
        ):
            has_definition = filter_name is not None and (
                self._has_function_definition(root, filter_name)
            )
            raise AstParseError(
                arguments,
                result.stderr
                + (
                    '\n带诊断 AST 中不存在目标函数定义。'
                    if (allow_diagnostics or keep_definition)
                    and not has_definition
                    else ''
                ),
                result.returncode,
                has_function_definition=has_definition,
            )

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(result.stdout, encoding='utf-8')
        if result.returncode != 0:
            self._cache_metadata_path(cache_path).write_text(
                json.dumps(
                    {
                        'diagnostics': result.stderr,
                        'returncode': result.returncode,
                    },
                    ensure_ascii=False,
                    separators=(',', ':'),
                ),
                encoding='utf-8',
            )
        return AstUnit(
            root=root,
            source=command.source,
            command=arguments,
            from_cache=False,
            diagnostics=result.stderr,
            source_sha256=sha256_file(command.source),
            returncode=result.returncode,
        )
