"""Language adapters for generic file and directory analysis."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import tomllib

from .inventory import scan_registration_file


class LanguageFrontendError(ValueError):
    pass


@dataclass(frozen=True)
class FileAnalysis:
    path: Path
    language: str
    parse_status: str
    facts: dict[str, object]
    diagnostics: tuple[dict[str, object], ...]
    gaps: tuple[dict[str, object], ...]

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'path': self.path.relative_to(project_root.resolve()).as_posix(),
            'language': self.language,
            'parse_status': self.parse_status,
            'facts': self.facts,
            'diagnostics': list(self.diagnostics),
            'gaps': list(self.gaps),
        }


class LanguageFrontend(Protocol):
    languages: frozenset[str]
    frontend_id: str

    def analyze(self, path: Path, *, language: str) -> FileAnalysis: ...


def _json_shape(value: object) -> tuple[int, int]:
    count = 0
    max_depth = 0
    stack = [(value, 1)]
    while stack:
        current, depth = stack.pop()
        count += 1
        max_depth = max(max_depth, depth)
        if isinstance(current, dict):
            stack.extend((item, depth + 1) for item in current.values())
        elif isinstance(current, list):
            stack.extend((item, depth + 1) for item in current)
    return count, max_depth


@dataclass(frozen=True)
class PythonFrontend:
    languages: frozenset[str] = frozenset({'python'})
    frontend_id: str = 'python-ast-v1'

    def analyze(self, path: Path, *, language: str) -> FileAnalysis:
        diagnostics: list[dict[str, object]] = []
        try:
            text = path.read_text(encoding='utf-8')
            tree = ast.parse(text, filename=str(path))
        except (OSError, UnicodeError, SyntaxError) as error:
            if not isinstance(error, SyntaxError):
                return FileAnalysis(
                    path=path,
                    language=language,
                    parse_status='error',
                    facts={'frontend_id': self.frontend_id},
                    diagnostics=(
                        {
                            'code': 'python-read-error',
                            'message': str(error),
                        },
                    ),
                    gaps=(
                        {
                            'code': 'syntax-tree-unavailable',
                            'message': 'Python 源文件不能按 UTF-8 读取。',
                        },
                    ),
                )
            diagnostics.append(
                {
                    'code': 'python-syntax-error',
                    'message': error.msg,
                    'line': error.lineno,
                    'column': error.offset,
                }
            )
            return FileAnalysis(
                path=path,
                language=language,
                parse_status='error',
                facts={'frontend_id': self.frontend_id},
                diagnostics=tuple(diagnostics),
                gaps=(
                    {
                        'code': 'syntax-tree-unavailable',
                        'message': 'Python 语法错误阻止 AST 分析。',
                    },
                ),
            )
        nodes = tuple(ast.walk(tree))
        return FileAnalysis(
            path=path,
            language=language,
            parse_status='parsed',
            facts={
                'frontend_id': self.frontend_id,
                'ast_node_count': len(nodes),
                'function_count': sum(
                    isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    for node in nodes
                ),
                'class_count': sum(
                    isinstance(node, ast.ClassDef) for node in nodes
                ),
                'call_count': sum(isinstance(node, ast.Call) for node in nodes),
                'branch_count': sum(
                    isinstance(node, (ast.If, ast.Match)) for node in nodes
                ),
                'loop_count': sum(
                    isinstance(node, (ast.For, ast.AsyncFor, ast.While))
                    for node in nodes
                ),
                'import_count': sum(
                    isinstance(node, (ast.Import, ast.ImportFrom))
                    for node in nodes
                ),
            },
            diagnostics=(),
            gaps=(),
        )


@dataclass(frozen=True)
class StructuredDataFrontend:
    languages: frozenset[str] = frozenset({'json', 'toml'})
    frontend_id: str = 'structured-data-v1'

    def analyze(self, path: Path, *, language: str) -> FileAnalysis:
        try:
            raw = path.read_bytes()
            value = (
                json.loads(raw)
                if language == 'json'
                else tomllib.loads(raw.decode('utf-8'))
            )
        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            tomllib.TOMLDecodeError,
        ) as error:
            return FileAnalysis(
                path=path,
                language=language,
                parse_status='error',
                facts={'frontend_id': self.frontend_id},
                diagnostics=(
                    {
                        'code': f'{language}-parse-error',
                        'message': str(error),
                    },
                ),
                gaps=(
                    {
                        'code': 'structured-data-unavailable',
                        'message': f'{language} 解析失败。',
                    },
                ),
            )
        node_count, max_depth = _json_shape(value)
        root_kind = type(value).__name__
        return FileAnalysis(
            path=path,
            language=language,
            parse_status='parsed',
            facts={
                'frontend_id': self.frontend_id,
                'root_kind': root_kind,
                'node_count': node_count,
                'max_depth': max_depth,
            },
            diagnostics=(),
            gaps=(),
        )


_INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)
_LAUNCH = re.compile(r'\b([A-Za-z_][A-Za-z0-9_:]*)\s*<<<')
_STATIC_CAST = re.compile(r'\bstatic_cast\s*<\s*([^>]+)>')
_TENSOR_QUERY = re.compile(r'\.(numel|dims|shape|size)\s*\(')
_MEMORY_OPERATION = re.compile(
    r'\b(?:malloc|calloc|realloc|memcpy|cudaMemcpy|Alloc|Allocate)\s*\('
)


@dataclass(frozen=True)
class CFamilyFrontend:
    languages: frozenset[str] = frozenset({'c', 'cpp', 'cpp-header', 'cuda'})
    frontend_id: str = 'c-family-lexical-v1'

    def analyze(self, path: Path, *, language: str) -> FileAnalysis:
        try:
            text = path.read_text(encoding='utf-8')
        except (OSError, UnicodeError) as error:
            return FileAnalysis(
                path=path,
                language=language,
                parse_status='error',
                facts={'frontend_id': self.frontend_id},
                diagnostics=(
                    {'code': 'source-read-error', 'message': str(error)},
                ),
                gaps=(
                    {
                        'code': 'source-text-unavailable',
                        'message': '源文件不能按 UTF-8 读取。',
                    },
                ),
            )
        variants = []
        registration_diagnostics = []
        if language in {'cuda', 'cpp', 'cpp-header'}:
            try:
                found, rejected = scan_registration_file(path)
                variants = [item.to_dict() for item in found]
                registration_diagnostics = [item.to_dict() for item in rejected]
            except UnicodeError:
                pass
        return FileAnalysis(
            path=path,
            language=language,
            parse_status='lexical',
            facts={
                'frontend_id': self.frontend_id,
                'include_count': len(_INCLUDE.findall(text)),
                'includes': sorted(set(_INCLUDE.findall(text))),
                'kernel_launch_count': len(_LAUNCH.findall(text)),
                'launched_functions': sorted(set(_LAUNCH.findall(text))),
                'static_cast_count': len(_STATIC_CAST.findall(text)),
                'static_cast_targets': sorted(set(_STATIC_CAST.findall(text))),
                'tensor_query_count': len(_TENSOR_QUERY.findall(text)),
                'memory_operation_count': len(_MEMORY_OPERATION.findall(text)),
                'kernel_registration_count': len(variants),
                'kernel_registrations': variants,
            },
            diagnostics=tuple(registration_diagnostics),
            gaps=(
                {
                    'code': 'compile-command-required',
                    'message': (
                        '通用文件模式没有固定编译命令，只完成词法事实提取；'
                        '函数语义、模板和宏路径仍未确认。'
                    ),
                },
            ),
        )


@dataclass(frozen=True)
class TextFrontend:
    languages: frozenset[str] = frozenset(
        {
            'markdown',
            'restructuredtext',
            'shell',
            'text',
            'yaml',
            'protobuf',
            'cmake',
        }
    )
    frontend_id: str = 'text-facts-v1'

    def analyze(self, path: Path, *, language: str) -> FileAnalysis:
        try:
            text = path.read_text(encoding='utf-8')
        except (OSError, UnicodeError) as error:
            return FileAnalysis(
                path=path,
                language=language,
                parse_status='error',
                facts={'frontend_id': self.frontend_id},
                diagnostics=(
                    {'code': 'text-read-error', 'message': str(error)},
                ),
                gaps=(
                    {
                        'code': 'text-facts-unavailable',
                        'message': '文本内容不能按 UTF-8 读取。',
                    },
                ),
            )
        return FileAnalysis(
            path=path,
            language=language,
            parse_status='text',
            facts={
                'frontend_id': self.frontend_id,
                'character_count': len(text),
                'nonempty_line_count': sum(
                    bool(line.strip()) for line in text.splitlines()
                ),
            },
            diagnostics=(),
            gaps=(
                {
                    'code': 'semantic-frontend-unavailable',
                    'message': f'{language} 当前只有文本事实，没有语义前端。',
                },
            ),
        )


_FRONTENDS: list[LanguageFrontend] = [
    PythonFrontend(),
    StructuredDataFrontend(),
    CFamilyFrontend(),
    TextFrontend(),
]


def register_frontend(frontend: LanguageFrontend) -> None:
    """Register one deterministic frontend for uncovered languages."""
    if not frontend.frontend_id or not frontend.languages:
        raise LanguageFrontendError('语言前端必须声明编号和语言')
    if any(item.frontend_id == frontend.frontend_id for item in _FRONTENDS):
        raise LanguageFrontendError(f'语言前端编号重复：{frontend.frontend_id}')
    covered = set().union(*(item.languages for item in _FRONTENDS))
    overlap = covered.intersection(frontend.languages)
    if overlap:
        raise LanguageFrontendError(
            f'语言已经有前端：{", ".join(sorted(overlap))}'
        )
    _FRONTENDS.append(frontend)


def analyze_file(path: Path, *, language: str) -> FileAnalysis:
    for frontend in _FRONTENDS:
        if language in frontend.languages:
            return frontend.analyze(path, language=language)
    return FileAnalysis(
        path=path,
        language=language,
        parse_status='unsupported',
        facts={'frontend_id': None},
        diagnostics=(),
        gaps=(
            {
                'code': 'language-frontend-unavailable',
                'message': f'没有 {language} 语言前端。',
            },
        ),
    )


def frontend_metadata() -> tuple[dict[str, object], ...]:
    return tuple(
        {
            'frontend_id': frontend.frontend_id,
            'languages': sorted(frontend.languages),
        }
        for frontend in sorted(_FRONTENDS, key=lambda item: item.frontend_id)
    )
