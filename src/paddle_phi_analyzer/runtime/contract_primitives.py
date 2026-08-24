"""Shared validation and identity primitives for runtime contracts."""

from __future__ import annotations

import hashlib
import re

from ..canonical_io import canonical_json

CONTRACT_VERSION = 1
_SAFE_ID = re.compile(r'^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$')
_SHA256 = re.compile(r'^[0-9a-f]{64}$')


class ContractError(ValueError):
    """Raised when a persisted Explorer contract is invalid."""


def validate_id(value: object, field: str) -> str:
    if not isinstance(value, str) or _SAFE_ID.fullmatch(value) is None:
        raise ContractError(f'{field} must be a safe non-empty identifier')
    return value


def validate_sha256(value: object, field: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ContractError(f'{field} must be a lowercase SHA256 digest')
    return value


def required_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ContractError(f'{field} must be a non-empty string')
    return value


def _digest(kind: str, payload: object) -> str:
    return hashlib.sha256(
        canonical_json({'kind': kind, 'payload': payload})
    ).hexdigest()


def content_id(kind: str, payload: object) -> str:
    """Return the stable identity used by immutable graph nodes."""
    return f'{kind}-{_digest(kind, payload)[:24]}'


def _string_tuple(values: object, field: str) -> tuple[str, ...]:
    if not isinstance(values, list) or not all(
        isinstance(item, str) and item for item in values
    ):
        raise ContractError(f'{field} must be a string array')
    if len(values) != len(set(values)):
        raise ContractError(f'{field} must not contain duplicates')
    return tuple(values)


def _object(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ContractError(f'{field} must be an object')
    return dict(value)


def _object_tuple(value: object, field: str) -> tuple[dict[str, object], ...]:
    if not isinstance(value, list) or not all(
        isinstance(item, dict) for item in value
    ):
        raise ContractError(f'{field} must be an object array')
    return tuple(dict(item) for item in value)
