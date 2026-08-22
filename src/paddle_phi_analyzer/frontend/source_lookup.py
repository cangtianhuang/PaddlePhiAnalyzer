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

import re
from pathlib import Path

_INCLUDE = re.compile(r'^\s*#\s*include\s*["<]([^">]+)[">]', re.MULTILINE)
_SOURCE_SUFFIXES = {'.h', '.hh', '.hpp', '.cc', '.cpp', '.cu', '.cuh'}
_MAX_INCLUDE_FILES = 64
_MAX_INCLUDE_DEPTH = 4


def relevant_include_paths(
    paddle_root: Path,
    seeds: set[Path],
    *,
    function: str,
    type_name: str | None,
) -> tuple[Path, ...]:
    """Find bounded include paths that contain the requested symbol."""
    root = paddle_root.resolve()
    queue = [(path, 0) for path in sorted(seeds)]
    seen: set[Path] = set()
    matches: list[tuple[Path, int]] = []
    while queue and len(seen) < _MAX_INCLUDE_FILES:
        relative, depth = queue.pop(0)
        if relative in seen or relative.suffix not in _SOURCE_SUFFIXES:
            continue
        absolute = (root / relative).resolve()
        try:
            absolute.relative_to(root)
            text = absolute.read_text(encoding='utf-8')
        except (ValueError, FileNotFoundError, OSError, UnicodeError):
            continue
        seen.add(relative)
        symbols = extract_symbols(text, function, type_name=type_name)
        has_type_definition = bool(
            type_name and _contains_type_definition(text, type_name)
        )
        if symbols or has_type_definition:
            matches.append((relative, depth))
            if symbols and (not queue or queue[0][1] > depth):
                return tuple(sorted(path for path, _ in matches))
        if depth >= _MAX_INCLUDE_DEPTH:
            continue
        for value in sorted(set(_INCLUDE.findall(text))):
            included = Path(value)
            if (root / included).is_file() and included not in seen:
                queue.append((included, depth + 1))
    return tuple(sorted(path for path, _ in matches))


def companion_paths(
    paddle_root: Path,
    paths: tuple[Path, ...],
    backend: str,
) -> tuple[Path, ...]:
    """Add source siblings and backend kernel companions in stable order."""
    result = set(paths)
    backend_name = backend.lower()
    for path in paths:
        if path.suffix not in {'.h', '.hh', '.hpp'}:
            continue
        for suffix in ('.cc', '.cpp', '.cu'):
            sibling = path.with_suffix(suffix)
            if (paddle_root / sibling).is_file():
                result.add(sibling)
            implementation = path.with_name(f'{path.stem}_impl{suffix}')
            if (paddle_root / implementation).is_file():
                result.add(implementation)
        parts = path.parts
        if parts[:3] == ('paddle', 'phi', 'kernels') and len(parts) == 4:
            for suffix in ('.cc', '.cu'):
                backend_path = (
                    Path('paddle/phi/kernels')
                    / backend_name
                    / path.with_suffix(suffix).name
                )
                if (paddle_root / backend_path).is_file():
                    result.add(backend_path)
    return tuple(sorted(result))


def extract_symbols(
    text: str,
    function: str,
    *,
    type_name: str | None = None,
) -> list[tuple[int, int, str]]:
    """Extract declaration/definition line spans for a C++ function name."""
    if type_name is not None and not _contains_type_definition(text, type_name):
        return []
    short_name = function.rsplit('::', 1)[-1]
    pattern = re.compile(
        rf'\b{re.escape(short_name)}\s*(?:<[^;{{}}()]*>)?\s*\('
    )
    records = []
    for match in pattern.finditer(text):
        start, prefix = _declaration_prefix(text, match.start())
        if not prefix:
            continue
        opening = text.find('(', match.start(), match.end())
        closing = _matching_paren(text, opening)
        if closing is None:
            continue
        tail = closing + 1
        while tail < len(text) and text[tail] not in '{;':
            if text[tail] == '\n' and text[tail : tail + 2] == '\n\n':
                break
            tail += 1
        if tail >= len(text) or text[tail] not in '{;':
            continue
        role = 'declaration'
        end = tail
        if text[tail] == '{':
            matched = _matching_brace(text, tail)
            if matched is None:
                continue
            role = 'definition'
            end = matched
        start_line = text.count('\n', 0, start) + 1
        end_line = text.count('\n', 0, end) + 1
        records.append((start_line, end_line, role))
    return records


def symbol_owner_matches(
    text: str,
    *,
    start_line: int,
    end_line: int,
    function: str,
    type_name: str | None,
) -> bool:
    """Check an out-of-line member definition against its receiver type."""
    if not type_name:
        return True
    expected = re.sub(r'\b(?:const|volatile)\b|[&*]', '', type_name)
    expected = expected.strip().rsplit('::', 1)[-1]
    if not expected:
        return True
    lines = text.splitlines()
    excerpt = '\n'.join(lines[start_line - 1 : end_line])
    short_name = function.rsplit('::', 1)[-1]
    qualified = re.findall(
        rf'((?:[A-Za-z_]\w*::)+){re.escape(short_name)}\s*\(',
        excerpt,
    )
    if not qualified:
        position = sum(len(line) + 1 for line in lines[: start_line - 1])
        enclosing = _enclosing_class_names(text, position)
        return not enclosing or expected in enclosing
    return any(
        value.rstrip(':').rsplit('::', 1)[-1] == expected for value in qualified
    )


def _enclosing_class_names(text: str, position: int) -> set[str]:
    names = set()
    for match in re.finditer(
        r'\b(?:class|struct)\s+'
        r'([A-Za-z_]\w*(?:\s+[A-Za-z_]\w*)*'
        r'(?:::[A-Za-z_]\w*)*)[^;{}]*\{',
        text,
    ):
        end = _matching_brace(text, match.end() - 1)
        if end is not None and match.start() <= position <= end:
            names.add(match.group(1).split()[-1])
    return names


def _contains_type_definition(text: str, type_name: str) -> bool:
    return (
        re.search(
            rf'\bclass\s+(?:[A-Z_][A-Z0-9_]*\s+)*'
            rf'{re.escape(type_name)}\b[^;{{]*{{',
            text,
        )
        is not None
    )


def _matching_paren(text: str, opening: int) -> int | None:
    depth = 0
    for index in range(opening, len(text)):
        if text[index] == '(':
            depth += 1
        elif text[index] == ')':
            depth -= 1
            if depth == 0:
                return index
    return None


def _matching_brace(text: str, opening: int) -> int | None:
    depth = 0
    state = 'code'
    index = opening
    while index < len(text):
        char = text[index]
        following = text[index + 1] if index + 1 < len(text) else ''
        if state == 'code':
            if char == '/' and following == '/':
                state = 'line_comment'
                index += 1
            elif char == '/' and following == '*':
                state = 'block_comment'
                index += 1
            elif char == '"':
                state = 'string'
            elif char == "'":
                state = 'character'
            elif char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if depth == 0:
                    return index
        elif state == 'line_comment' and char == '\n':
            state = 'code'
        elif state == 'block_comment' and char == '*' and following == '/':
            state = 'code'
            index += 1
        elif state in {'string', 'character'}:
            if char == '\\':
                index += 1
            elif (state == 'string' and char == '"') or (
                state == 'character' and char == "'"
            ):
                state = 'code'
        index += 1
    return None


def _declaration_prefix(text: str, name_start: int) -> tuple[int, str]:
    line_start = text.rfind('\n', 0, name_start) + 1
    prefix = text[line_start:name_start]
    if re.search(r'(?:->|\.|\breturn\s+)\s*$', prefix):
        return line_start, ''
    signature_prefix = re.sub(r'(?:[A-Za-z_][A-Za-z0-9_]*::)+$', '', prefix)
    if not re.search(r'[A-Za-z_][A-Za-z0-9_:<>*&\s]*\s+$', signature_prefix):
        return line_start, ''
    start = line_start
    previous_start = text.rfind('\n', 0, max(0, line_start - 1)) + 1
    previous = text[previous_start:line_start].strip()
    if previous.startswith('template <'):
        start = previous_start
    return start, prefix
