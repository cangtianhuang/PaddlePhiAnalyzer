"""Canonical identity and JSON file primitives shared by all domains."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


class CanonicalIOError(ValueError):
    """Raised when canonical JSON input cannot be read or validated."""


def canonical_json(value: object) -> bytes:
    """Serialize JSON in the stable form used for content identities."""
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(',', ':'),
        sort_keys=True,
    ).encode('utf-8')


def sha256_bytes(value: bytes) -> str:
    """Return the SHA256 digest of already-canonicalized bytes."""
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the SHA256 digest of a file's bytes."""
    digest = hashlib.sha256()
    try:
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
    except OSError as error:
        raise CanonicalIOError(f'cannot read file: {path}') from error
    return digest.hexdigest()


def read_json(path: Path) -> object:
    """Read one JSON value without imposing a domain-specific root shape."""
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CanonicalIOError(f'cannot read JSON: {path}') from error


def read_json_object(path: Path, label: str) -> dict[str, Any]:
    """Read JSON and require an object root."""
    value = read_json(path)
    if not isinstance(value, dict):
        raise CanonicalIOError(f'{label} must be a JSON object: {path}')
    return value


def write_json(path: Path, payload: object) -> None:
    """Write JSON atomically using the repository's stable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f'.{path.name}.',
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
