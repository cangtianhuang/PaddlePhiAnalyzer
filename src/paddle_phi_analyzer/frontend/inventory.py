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

import re
from dataclasses import dataclass
from pathlib import Path

from ..domain import KernelVariant

_REGISTER_PATTERN = re.compile(
    r'\b(?:PD_REGISTER_KERNEL|PD_REGISTER_GENERAL_KERNEL)\s*\('
)
_EXPANSION_REGISTER_PATTERN = re.compile(
    r'\b(?:PD_REGISTER_KERNEL_FOR_ALL_BACKEND_DTYPE|'
    r'PD_REGISTER_KERNEL_FOR_ALL_DTYPE)\s*\('
)


@dataclass(frozen=True)
class InventoryDiagnostic:
    source: Path
    line: int
    reason: str

    def to_dict(self) -> dict[str, str | int]:
        return {
            'source': self.source.as_posix(),
            'line': self.line,
            'reason': self.reason,
        }


def _mask_comments_and_literals(text: str) -> str:
    masked = list(text)
    index = 0
    state = 'code'
    quote = ''

    while index < len(text):
        char = text[index]
        next_char = text[index + 1] if index + 1 < len(text) else ''

        if state == 'code':
            if char == '/' and next_char == '/':
                masked[index] = masked[index + 1] = ' '
                state = 'line_comment'
                index += 2
                continue
            if char == '/' and next_char == '*':
                masked[index] = masked[index + 1] = ' '
                state = 'block_comment'
                index += 2
                continue
            if char in {'"', "'"}:
                quote = char
                masked[index] = ' '
                state = 'literal'
                index += 1
                continue
        elif state == 'line_comment':
            if char == '\n':
                state = 'code'
            else:
                masked[index] = ' '
            index += 1
            continue
        elif state == 'block_comment':
            if char == '*' and next_char == '/':
                masked[index] = masked[index + 1] = ' '
                state = 'code'
                index += 2
                continue
            if char != '\n':
                masked[index] = ' '
            index += 1
            continue
        else:
            if char == '\\' and next_char:
                masked[index] = ' '
                if next_char != '\n':
                    masked[index + 1] = ' '
                index += 2
                continue
            if char == quote:
                masked[index] = ' '
                state = 'code'
            elif char != '\n':
                masked[index] = ' '
            index += 1
            continue

        index += 1

    return ''.join(masked)


def _preprocessor_ranges(masked: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    offset = 0
    directive_start: int | None = None

    for line in masked.splitlines(keepends=True):
        if directive_start is None and line.lstrip().startswith('#'):
            directive_start = offset

        if directive_start is not None:
            without_newline = line.rstrip('\r\n')
            if not without_newline.rstrip().endswith('\\'):
                ranges.append((directive_start, offset + len(line)))
                directive_start = None

        offset += len(line)

    if directive_start is not None:
        ranges.append((directive_start, len(masked)))
    return ranges


def _inside_ranges(position: int, ranges: list[tuple[int, int]]) -> bool:
    return any(start <= position < end for start, end in ranges)


def _parenthesized_content(
    text: str, open_index: int
) -> tuple[str, int] | None:
    depth = 0
    for index in range(open_index, len(text)):
        char = text[index]
        if char == '(':
            depth += 1
        elif char == ')':
            depth -= 1
            if depth == 0:
                return text[open_index + 1 : index], index
    return None


def _split_top_level(content: str) -> list[str]:
    parts: list[str] = []
    start = 0
    round_depth = 0
    square_depth = 0
    brace_depth = 0
    angle_depth = 0

    for index, char in enumerate(content):
        if char == '(':
            round_depth += 1
        elif char == ')':
            round_depth -= 1
        elif char == '[':
            square_depth += 1
        elif char == ']':
            square_depth -= 1
        elif char == '{':
            brace_depth += 1
        elif char == '}':
            brace_depth -= 1
        elif char == '<':
            angle_depth += 1
        elif char == '>' and angle_depth:
            angle_depth -= 1
        elif (
            char == ','
            and round_depth == 0
            and square_depth == 0
            and brace_depth == 0
            and angle_depth == 0
        ):
            parts.append(' '.join(content[start:index].split()))
            start = index + 1

    parts.append(' '.join(content[start:].split()))
    return parts


def scan_registration_file(
    path: Path,
) -> tuple[list[KernelVariant], list[InventoryDiagnostic]]:
    text = path.read_text(encoding='utf-8')
    masked = _mask_comments_and_literals(text)
    directive_ranges = _preprocessor_ranges(masked)
    variants: list[KernelVariant] = []
    diagnostics: list[InventoryDiagnostic] = []

    matches = [
        (match, 'concrete') for match in _REGISTER_PATTERN.finditer(masked)
    ] + [
        (match, 'expansion')
        for match in _EXPANSION_REGISTER_PATTERN.finditer(masked)
    ]
    matches.sort(key=lambda item: item[0].start())
    for match, registration_kind in matches:
        line = masked.count('\n', 0, match.start()) + 1
        if _inside_ranges(match.start(), directive_ranges):
            diagnostics.append(
                InventoryDiagnostic(
                    source=path,
                    line=line,
                    reason='注册位于宏定义中，阶段 0 不展开宏生成注册',
                )
            )
            continue

        if registration_kind == 'expansion':
            parsed = _parenthesized_content(masked, match.end() - 1)
            arguments = (
                _split_top_level(parsed[0]) if parsed is not None else []
            )
            diagnostics.append(
                InventoryDiagnostic(
                    source=path,
                    line=line,
                    reason=(
                        '注册宏依赖未展开的 backend/dtype 集合，无法生成具体 variant: '
                        + ', '.join(arguments)
                    ),
                )
            )
            continue

        parsed = _parenthesized_content(masked, match.end() - 1)
        if parsed is None:
            diagnostics.append(
                InventoryDiagnostic(
                    source=path,
                    line=line,
                    reason='注册参数括号不完整',
                )
            )
            continue

        content, _ = parsed
        arguments = _split_top_level(content)
        if len(arguments) < 5 or any(not item for item in arguments[:5]):
            diagnostics.append(
                InventoryDiagnostic(
                    source=path,
                    line=line,
                    reason='注册参数不足或关键参数为空',
                )
            )
            continue

        kernel_name, backend, layout, implementation, *dtypes = arguments
        variants.extend(
            KernelVariant(
                kernel_name=kernel_name,
                backend=backend,
                layout=layout,
                dtype=dtype,
                source=path,
                line=line,
                implementation=implementation,
            )
            for dtype in dtypes
        )

    variants.sort(key=lambda item: item.inventory_id)
    diagnostics.sort(key=lambda item: (item.source.as_posix(), item.line))
    return variants, diagnostics
