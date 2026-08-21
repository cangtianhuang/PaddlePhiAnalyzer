"""Shared content-addressed file primitives used by persisted artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def canonical_json(value: object) -> bytes:
    """Serialize a value in the stable form used for content hashes."""
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(',', ':'),
        sort_keys=True,
    ).encode()


def sha256_file(path: Path) -> str:
    """Return the SHA256 digest of a file's bytes."""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    """Write JSON atomically, creating the parent directory as needed."""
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


def read_json_object(path: Path, label: str) -> dict[str, Any]:
    """Read a JSON object and preserve the caller's domain error boundary."""
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError as error:
        raise ValueError(f'{label}不存在：{path}') from error
    except json.JSONDecodeError as error:
        raise ValueError(f'{label}不是有效 JSON：{path}') from error
    except (OSError, UnicodeError) as error:
        raise ValueError(f'无法读取{label}：{path}') from error
    if not isinstance(payload, dict):
        raise ValueError(f'{label}根节点必须是对象：{path}')
    return payload
