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

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any


class EntryAstError(ValueError):
    pass


def load_entry_ast(path: Path, entry: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        json.JSONDecodeError,
        OSError,
        UnicodeError,
    ) as error:
        raise EntryAstError(f'无法读取入口 AST：{path}') from error
    if not isinstance(payload, dict) or not isinstance(
        payload.get('root'), dict
    ):
        raise EntryAstError('入口 AST 结构无效')
    root = payload['root']
    short_name = entry.rsplit('::', 1)[-1]
    if (
        root.get('kind') == 'FunctionTemplateDecl'
        and root.get('name') == short_name
    ):
        direct = [
            child
            for child in _children(root)
            if child.get('kind') == 'FunctionDecl'
            and child.get('name') == short_name
        ]
        if direct:
            return direct[0]
    for node in walk_nodes(root):
        if (
            node.get('kind') == 'FunctionDecl'
            and node.get('name') == short_name
        ):
            return node
    raise EntryAstError(f'入口 AST 中不存在函数：{entry}')


def walk_nodes(root: dict[str, Any]) -> Iterator[dict[str, Any]]:
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(_children(node)))


def node_location(
    node: dict[str, Any],
    *,
    paddle_root: Path,
) -> dict[str, object] | None:
    location = node.get('location')
    if not isinstance(location, dict):
        return None
    file_value = location.get('file')
    line = location.get('line')
    column = location.get('column')
    if not isinstance(file_value, str) or not file_value:
        return None
    try:
        relative = Path(file_value).resolve().relative_to(paddle_root.resolve())
    except ValueError as error:
        raise EntryAstError(
            f'入口 AST 位置不属于固定 Paddle：{file_value}'
        ) from error
    if not isinstance(line, int) or line < 1:
        raise EntryAstError('入口 AST 位置缺少有效行号')
    if not isinstance(column, int) or column < 1:
        raise EntryAstError('入口 AST 位置缺少有效列号')
    return {'path': relative.as_posix(), 'line': line, 'column': column}


def referenced_names(node: dict[str, Any]) -> tuple[str, ...]:
    names = []
    for candidate in walk_nodes(node):
        if candidate.get('kind') != 'DeclRefExpr':
            continue
        value = candidate.get('referenced_name') or candidate.get('name')
        if isinstance(value, str) and value and value not in names:
            names.append(value)
    return tuple(names)


def called_target(node: dict[str, Any]) -> tuple[str | None, bool]:
    children = _children(node)
    if not children:
        return None, False
    first = children[0]
    if node.get('kind') == 'CXXMemberCallExpr':
        for candidate in walk_nodes(first):
            if candidate.get('kind') != 'MemberExpr':
                continue
            name = candidate.get('name')
            if isinstance(name, str) and name:
                receiver = next(iter(_children(candidate)), None)
                receiver_type = (
                    receiver.get('canonical_type_name')
                    or receiver.get('type_name')
                    if isinstance(receiver, dict)
                    else None
                )
                owner = _receiver_owner(receiver_type)
                return (f'{owner}::{name}' if owner else name), True
        return None, False
    for candidate in walk_nodes(first):
        if candidate.get('kind') not in {'DeclRefExpr', 'UnresolvedLookupExpr'}:
            continue
        name = candidate.get('referenced_name') or candidate.get('name')
        if isinstance(name, str) and name:
            return name, candidate.get('kind') == 'DeclRefExpr'
    return None, False


def _receiver_owner(type_name: object) -> str | None:
    if not isinstance(type_name, str) or not type_name:
        return None
    owner = re.sub(r'\b(?:const|volatile|class|struct|union)\s+', '', type_name)
    owner = owner.replace('&&', '').replace('&', '').replace('*', '').strip()
    return owner or None


def expression_text(node: dict[str, Any]) -> str | None:
    kind = node.get('kind')
    children = _children(node)
    if kind == 'DeclRefExpr':
        value = node.get('referenced_name') or node.get('name')
        return value if isinstance(value, str) and value else None
    if kind in {'IntegerLiteral', 'CXXBoolLiteralExpr'}:
        value = node.get('value')
        return str(value).lower() if value is not None else None
    if kind == 'UnaryOperator' and len(children) == 1:
        value = expression_text(children[0])
        opcode = node.get('opcode')
        if value is not None and isinstance(opcode, str):
            return f'{opcode}{value}'
    if kind == 'BinaryOperator' and len(children) == 2:
        left = expression_text(children[0])
        right = expression_text(children[1])
        opcode = node.get('opcode')
        if left is not None and right is not None and isinstance(opcode, str):
            return f'{left} {opcode} {right}'
    if (
        kind
        in {
            'ImplicitCastExpr',
            'CXXStaticCastExpr',
            'ParenExpr',
            'ExprWithCleanups',
        }
        and len(children) == 1
    ):
        return expression_text(children[0])
    return None


def _children(node: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    children = node.get('children')
    if not isinstance(children, list) or not all(
        isinstance(child, dict) for child in children
    ):
        raise EntryAstError('入口 AST 的 children 结构无效')
    return tuple(children)
