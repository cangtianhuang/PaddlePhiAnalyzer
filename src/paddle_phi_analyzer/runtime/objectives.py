"""Declarative, content-addressed analysis objective contracts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..canonical_io import canonical_json, sha256_file
from .artifact_contracts import ArtifactRef
from .contract_primitives import ContractError, required_string, validate_id

OBJECTIVE_SCHEMA_VERSION = 1
_OBJECTIVE_FIELDS = {
    'schema_version',
    'objective_id',
    'version',
    'description',
    'applicability',
    'obligations',
    'allowed_results',
}
_APPLICABILITY_FIELDS = {'target_kind', 'backend', 'layout', 'dtype'}
_RESULTS = {'BUG', 'CLEAN_REJECT', 'SUPPORTED_STATIC', 'UNKNOWN'}
_SHA256 = re.compile(r'^[0-9a-f]{64}$')


class ObjectiveError(ContractError):
    """Raised when an objective contract cannot be trusted."""


@dataclass(frozen=True)
class ObjectiveObligation:
    obligation_id: str
    description: str
    rule_id: str
    required_evidence: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        validate_id(self.obligation_id, 'objective obligation id')
        required_string(self.description, 'objective obligation description')
        validate_id(self.rule_id, 'objective obligation rule id')
        if not self.required_evidence:
            raise ObjectiveError('objective obligation needs required evidence')

    def to_dict(self) -> dict[str, object]:
        return {
            'id': self.obligation_id,
            'description': self.description,
            'rule_id': self.rule_id,
            'required_evidence': [
                {'kind': kind, 'schema': schema}
                for kind, schema in self.required_evidence
            ],
        }


@dataclass(frozen=True)
class ObjectiveContract:
    objective_id: str
    version: str
    description: str
    applicability: dict[str, tuple[str, ...]]
    obligations: tuple[ObjectiveObligation, ...]
    allowed_results: tuple[str, ...]

    def __post_init__(self) -> None:
        validate_id(self.objective_id, 'objective id')
        required_string(self.version, 'objective version')
        required_string(self.description, 'objective description')
        if not self.obligations:
            raise ObjectiveError('objective must declare obligations')
        obligation_ids = tuple(item.obligation_id for item in self.obligations)
        if len(obligation_ids) != len(set(obligation_ids)):
            raise ObjectiveError('objective obligation IDs must be unique')
        if (
            not self.allowed_results
            or not set(self.allowed_results) <= _RESULTS
        ):
            raise ObjectiveError('objective allowed_results are invalid')
        if len(self.allowed_results) != len(set(self.allowed_results)):
            raise ObjectiveError('objective allowed_results must be unique')
        if 'UNKNOWN' not in self.allowed_results:
            raise ObjectiveError('objective must allow UNKNOWN')
        if set(self.applicability) - _APPLICABILITY_FIELDS:
            raise ObjectiveError('objective applicability fields are invalid')
        for field, values in self.applicability.items():
            if not values or len(values) != len(set(values)):
                raise ObjectiveError(
                    f'objective applicability values are invalid: {field}'
                )

    def to_dict(self) -> dict[str, object]:
        return {
            'schema_version': OBJECTIVE_SCHEMA_VERSION,
            'objective_id': self.objective_id,
            'version': self.version,
            'description': self.description,
            'applicability': {
                field: list(values)
                for field, values in sorted(self.applicability.items())
            },
            'obligations': [item.to_dict() for item in self.obligations],
            'allowed_results': list(self.allowed_results),
        }

    def matches_target(self, target: Any) -> bool:
        values = {
            'target_kind': 'kernel',
            'backend': target.backend,
            'layout': target.layout,
            'dtype': target.dtype,
        }
        return all(
            values[field] in allowed
            for field, allowed in self.applicability.items()
        )


@dataclass(frozen=True)
class ObjectiveBinding:
    objective_id: str
    version: str
    path: str
    sha256: str
    artifact_id: str
    artifact_sha256: str

    def __post_init__(self) -> None:
        validate_id(self.objective_id, 'objective binding id')
        required_string(self.version, 'objective binding version')
        required_string(self.path, 'objective binding path')
        if _SHA256.fullmatch(self.sha256) is None:
            raise ObjectiveError('objective binding source SHA256 is invalid')
        validate_id(self.artifact_id, 'objective binding artifact id')
        if _SHA256.fullmatch(self.artifact_sha256) is None:
            raise ObjectiveError('objective binding artifact SHA256 is invalid')

    def to_dict(self) -> dict[str, object]:
        return {
            'objective_id': self.objective_id,
            'version': self.version,
            'path': self.path,
            'sha256': self.sha256,
            'artifact_id': self.artifact_id,
            'artifact_sha256': self.artifact_sha256,
        }


def _object(value: object, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ObjectiveError(f'{field} must be an object')
    return value


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ObjectiveError(f'{field} must be a non-empty string')
    return value


def load_objective_contract(path: Path) -> ObjectiveContract:
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ObjectiveError(
            f'objective contract cannot be read: {path}'
        ) from error
    if not isinstance(payload, dict) or set(payload) != _OBJECTIVE_FIELDS:
        raise ObjectiveError('objective contract fields are invalid')
    if payload.get('schema_version') != OBJECTIVE_SCHEMA_VERSION:
        raise ObjectiveError('unsupported objective schema version')
    return parse_objective_contract(payload)


def parse_objective_contract(payload: object) -> ObjectiveContract:
    payload = _object(payload, 'objective contract')
    if set(payload) != _OBJECTIVE_FIELDS:
        raise ObjectiveError('objective contract fields are invalid')
    if payload.get('schema_version') != OBJECTIVE_SCHEMA_VERSION:
        raise ObjectiveError('unsupported objective schema version')
    applicability_payload = _object(payload['applicability'], 'applicability')
    if set(applicability_payload) - _APPLICABILITY_FIELDS:
        raise ObjectiveError('objective applicability fields are invalid')
    applicability: dict[str, tuple[str, ...]] = {}
    for field, value in applicability_payload.items():
        if not isinstance(value, list) or not all(
            isinstance(item, str) and item for item in value
        ):
            raise ObjectiveError(f'objective applicability is invalid: {field}')
        applicability[field] = tuple(value)
    obligations_payload = payload['obligations']
    if not isinstance(obligations_payload, list):
        raise ObjectiveError('objective obligations must be an array')
    obligations: list[ObjectiveObligation] = []
    for item in obligations_payload:
        value = _object(item, 'objective obligation')
        if set(value) != {
            'id',
            'description',
            'rule_id',
            'required_evidence',
        }:
            raise ObjectiveError('objective obligation fields are invalid')
        evidence_payload = value['required_evidence']
        if not isinstance(evidence_payload, list):
            raise ObjectiveError('objective required_evidence must be an array')
        evidence: list[tuple[str, str]] = []
        for item in evidence_payload:
            evidence_value = _object(item, 'required evidence')
            if set(evidence_value) != {'kind', 'schema'}:
                raise ObjectiveError('required evidence fields are invalid')
            evidence.append(
                (
                    _text(evidence_value['kind'], 'required evidence kind'),
                    _text(evidence_value['schema'], 'required evidence schema'),
                )
            )
        obligations.append(
            ObjectiveObligation(
                obligation_id=_text(value['id'], 'objective obligation id'),
                description=_text(
                    value['description'], 'objective obligation description'
                ),
                rule_id=_text(value['rule_id'], 'objective obligation rule id'),
                required_evidence=tuple(evidence),
            )
        )
    results = payload['allowed_results']
    if not isinstance(results, list) or not all(
        isinstance(item, str) for item in results
    ):
        raise ObjectiveError('objective allowed_results must be an array')
    return ObjectiveContract(
        objective_id=_text(payload['objective_id'], 'objective id'),
        version=_text(payload['version'], 'objective version'),
        description=_text(payload['description'], 'objective description'),
        applicability=applicability,
        obligations=tuple(obligations),
        allowed_results=tuple(results),
    )


def objective_binding(
    path: Path,
    contract: ObjectiveContract,
    artifact: ArtifactRef,
    *,
    project_root: Path,
) -> ObjectiveBinding:
    return ObjectiveBinding(
        objective_id=contract.objective_id,
        version=contract.version,
        path=path.resolve().relative_to(project_root.resolve()).as_posix(),
        sha256=sha256_file(path),
        artifact_id=artifact.artifact_id,
        artifact_sha256=artifact.content_sha256,
    )


def canonical_objective(contract: ObjectiveContract) -> bytes:
    return canonical_json(contract.to_dict())
