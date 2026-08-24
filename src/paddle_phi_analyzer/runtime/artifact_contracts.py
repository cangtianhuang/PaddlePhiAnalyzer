"""Immutable artifact references and adapter-produced artifact drafts."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from ..canonical_io import canonical_json
from .contract_primitives import (
    ContractError,
    _string_tuple,
    required_string,
    validate_id,
    validate_sha256,
)


@dataclass(frozen=True)
class ArtifactRef:
    """A content-addressed artifact reference, not an artifact payload."""

    artifact_id: str
    kind: str
    schema: str
    content_sha256: str
    tool_id: str
    tool_version: str
    environment_fingerprint: str
    inputs: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            'artifact_id': self.artifact_id,
            'kind': self.kind,
            'schema': self.schema,
            'content_sha256': self.content_sha256,
            'tool_id': self.tool_id,
            'tool_version': self.tool_version,
            'environment_fingerprint': self.environment_fingerprint,
            'inputs': list(self.inputs),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ArtifactRef:
        return cls(
            artifact_id=validate_id(payload.get('artifact_id'), 'artifact_id'),
            kind=required_string(payload.get('kind'), 'kind'),
            schema=required_string(payload.get('schema'), 'schema'),
            content_sha256=validate_sha256(
                payload.get('content_sha256'), 'content_sha256'
            ),
            tool_id=required_string(payload.get('tool_id'), 'tool_id'),
            tool_version=required_string(
                payload.get('tool_version'), 'tool_version'
            ),
            environment_fingerprint=required_string(
                payload.get('environment_fingerprint'),
                'environment_fingerprint',
            ),
            inputs=_string_tuple(payload.get('inputs', []), 'inputs'),
        )


@dataclass(frozen=True)
class ArtifactDraft:
    output_key: str
    kind: str
    schema: str
    payload: object
    inputs: tuple[str, ...] = ()
    parameters: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_id(self.output_key, 'artifact draft output_key')
        required_string(self.kind, 'artifact draft kind')
        required_string(self.schema, 'artifact draft schema')
        if len(self.inputs) != len(set(self.inputs)):
            raise ContractError('artifact draft inputs must be unique')
        for artifact_id in self.inputs:
            validate_id(artifact_id, 'artifact draft input')
        try:
            canonical_json(self.payload)
            parameters = json.loads(canonical_json(self.parameters).decode())
        except (TypeError, ValueError) as error:
            raise ContractError(
                'artifact draft payload must be JSON data'
            ) from error
        if not isinstance(parameters, dict):
            raise ContractError('artifact draft parameters must be an object')

    def to_dict(self) -> dict[str, object]:
        return {
            'output_key': self.output_key,
            'kind': self.kind,
            'schema': self.schema,
            'payload': self.payload,
            'inputs': list(self.inputs),
            'parameters': self.parameters,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ArtifactDraft:
        if not isinstance(payload, dict):
            raise ContractError('artifact draft must be an object')
        allowed = {
            'output_key',
            'kind',
            'schema',
            'payload',
            'inputs',
            'parameters',
        }
        unknown = set(payload) - allowed
        if unknown:
            raise ContractError(
                'artifact draft contains unknown fields: '
                + ', '.join(sorted(unknown))
            )
        inputs = payload.get('inputs', [])
        if not isinstance(inputs, list) or not all(
            isinstance(item, str) for item in inputs
        ):
            raise ContractError('artifact draft inputs must be a string array')
        parameters = payload.get('parameters', {})
        if not isinstance(parameters, dict):
            raise ContractError('artifact draft parameters must be an object')
        return cls(
            output_key=validate_id(
                payload.get('output_key'), 'artifact draft output_key'
            ),
            kind=required_string(payload.get('kind'), 'artifact draft kind'),
            schema=required_string(
                payload.get('schema'), 'artifact draft schema'
            ),
            payload=payload.get('payload'),
            inputs=tuple(inputs),
            parameters=dict(parameters),
        )
