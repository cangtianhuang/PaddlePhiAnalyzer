"""Shared primitives for deterministic artifact bundle materialization."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class MaterializationError(ValueError):
    """Raised when a materialized artifact input cannot be verified."""


def canonical_json(value: object) -> bytes:
    """Serialize JSON in the stable form used for artifact identities."""
    return json.dumps(
        value, ensure_ascii=False, separators=(',', ':'), sort_keys=True
    ).encode('utf-8')


def sha256_file(path: Path) -> str:
    """Return the SHA256 digest of one materialized file."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise MaterializationError(f'无法读取 artifact：{path}') from error


def read_json_object(path: Path, label: str) -> dict[str, object]:
    """Read a JSON object while keeping errors at the materialization seam."""
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        OSError,
        UnicodeError,
        json.JSONDecodeError,
    ) as error:
        raise MaterializationError(f'无法读取{label}：{path}') from error
    if not isinstance(value, dict):
        raise MaterializationError(f'{label}根节点必须是对象')
    return value


def project_path(root: Path, value: object, label: str) -> Path:
    """Resolve a path and reject values outside the project root."""
    if not isinstance(value, (str, Path)) or not value:
        raise MaterializationError(f'{label}路径无效')
    candidate = Path(value)
    path = (
        (root / candidate).resolve()
        if not candidate.is_absolute()
        else candidate.resolve()
    )
    if not path.is_relative_to(root.resolve()):
        raise MaterializationError(f'{label}必须位于 project-root 内')
    return path


def write_json(path: Path, payload: object) -> None:
    """Write one JSON file atomically, creating its parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f'.{path.name}.'
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def stage_directory(directory: Path, *, prefix: str) -> Iterator[Path]:
    """Stage a bundle directory and publish it with one atomic rename."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=prefix, dir=directory.parent))
    try:
        yield temporary
        temporary.rename(directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
