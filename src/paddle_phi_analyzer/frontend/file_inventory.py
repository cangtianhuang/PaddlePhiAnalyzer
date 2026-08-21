"""Deterministic inventory for arbitrary project files and directories."""

from __future__ import annotations

import hashlib
import mimetypes
import os
from dataclasses import dataclass
from pathlib import Path

from .target import TargetDescriptor

INVENTORY_SCHEMA_VERSION = 1
DEFAULT_MAX_FILES = 10_000
DEFAULT_MAX_BYTES = 128 * 1024 * 1024

_LANGUAGES = {
    '.c': 'c',
    '.cc': 'cpp',
    '.cpp': 'cpp',
    '.cu': 'cuda',
    '.cuh': 'cuda',
    '.h': 'cpp-header',
    '.hh': 'cpp-header',
    '.hpp': 'cpp-header',
    '.py': 'python',
    '.json': 'json',
    '.md': 'markdown',
    '.proto': 'protobuf',
    '.rst': 'restructuredtext',
    '.sh': 'shell',
    '.toml': 'toml',
    '.txt': 'text',
    '.yaml': 'yaml',
    '.yml': 'yaml',
}
_SKIP_DIRECTORIES = {
    '.git',
    '.mypy_cache',
    '.pytest_cache',
    '.ruff_cache',
    '.workspace',
    '__pycache__',
}


class InventoryError(ValueError):
    pass


@dataclass(frozen=True)
class InventoryEntry:
    path: Path
    kind: str
    language: str
    size: int
    sha256: str
    line_count: int | None
    mime_type: str | None

    def to_dict(self, root: Path) -> dict[str, object]:
        return {
            'path': self.path.relative_to(root).as_posix(),
            'kind': self.kind,
            'language': self.language,
            'size': self.size,
            'sha256': self.sha256,
            'line_count': self.line_count,
            'mime_type': self.mime_type,
        }


@dataclass(frozen=True)
class FileInventory:
    target: TargetDescriptor
    entries: tuple[InventoryEntry, ...]
    total_bytes: int
    diagnostics: tuple[dict[str, object], ...]
    truncated: bool

    def to_dict(self, project_root: Path) -> dict[str, object]:
        root = project_root.resolve()
        return {
            'schema_version': INVENTORY_SCHEMA_VERSION,
            'target': self.target.to_dict(root),
            'entries': [item.to_dict(root) for item in self.entries],
            'summary': {
                'file_count': len(self.entries),
                'total_bytes': self.total_bytes,
                'truncated': self.truncated,
            },
            'diagnostics': list(self.diagnostics),
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _line_count(path: Path, language: str) -> int | None:
    if language in {'binary', 'unknown'}:
        return None
    try:
        return path.read_text(encoding='utf-8').count('\n') + 1
    except (OSError, UnicodeError):
        return None


def _language(path: Path) -> str:
    return _LANGUAGES.get(path.suffix.lower(), 'unknown')


def _files(target: TargetDescriptor) -> tuple[Path, ...]:
    if target.path.is_file():
        return (target.path,)
    if not target.path.is_dir():
        raise InventoryError(f'目标路径不是文件或目录：{target.path}')
    result: set[Path] = set()
    for root, directories, names in os.walk(target.path, followlinks=False):
        directories[:] = sorted(
            name for name in directories if name not in _SKIP_DIRECTORIES
        )
        for name in sorted(names):
            path = (Path(root) / name).resolve()
            if path.is_file():
                result.add(path)
    return tuple(sorted(result))


def build_inventory(
    target: TargetDescriptor,
    *,
    project_root: Path,
    max_files: int = DEFAULT_MAX_FILES,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> FileInventory:
    if max_files <= 0 or max_bytes <= 0:
        raise InventoryError('inventory 预算必须为正数')
    root = project_root.resolve()
    if not target.path.is_relative_to(root):
        raise InventoryError('目标路径不在项目目录内')
    paths = _files(target)
    entries: list[InventoryEntry] = []
    diagnostics: list[dict[str, object]] = []
    total_bytes = 0
    truncated = False
    for path in paths:
        if len(entries) >= max_files:
            truncated = True
            diagnostics.append(
                {
                    'code': 'file-budget-exhausted',
                    'message': f'文件数量达到上限 {max_files}',
                }
            )
            break
        try:
            size = path.stat().st_size
        except OSError as error:
            diagnostics.append(
                {
                    'code': 'file-stat-failed',
                    'path': path.relative_to(root).as_posix(),
                    'message': str(error),
                }
            )
            continue
        if not path.is_relative_to(root):
            diagnostics.append(
                {
                    'code': 'file-outside-project',
                    'message': '符号链接目标位于项目目录外，已跳过',
                }
            )
            continue
        if total_bytes + size > max_bytes:
            truncated = True
            diagnostics.append(
                {
                    'code': 'byte-budget-exhausted',
                    'message': f'文件总大小达到上限 {max_bytes}',
                }
            )
            break
        language = (
            target.language
            if target.kind != 'directory' and target.language != 'auto'
            else _language(path)
        )
        entries.append(
            InventoryEntry(
                path=path,
                kind='file',
                language=language,
                size=size,
                sha256=_sha256(path),
                line_count=_line_count(path, language),
                mime_type=mimetypes.guess_type(path.name)[0],
            )
        )
        total_bytes += size
    return FileInventory(
        target=target,
        entries=tuple(entries),
        total_bytes=total_bytes,
        diagnostics=tuple(diagnostics),
        truncated=truncated,
    )
