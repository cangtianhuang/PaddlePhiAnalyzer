"""Shared content-addressed file primitives used by persisted artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .artifact_contracts import ArtifactRef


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


class ArtifactError(ValueError):
    """Raised when an immutable artifact cannot be stored or verified."""


class ArtifactIntegrityError(ArtifactError):
    """Raised when a persisted artifact has been modified or conflicts."""


def _parameters(value: object) -> dict[str, object]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ArtifactError('artifact parameters must be an object')
    # A JSON round-trip also rejects non-serializable values and normalizes
    # nested values before they participate in the content identity.
    try:
        normalized = json.loads(canonical_json(value).decode('utf-8'))
    except (TypeError, ValueError) as error:
        raise ArtifactError('artifact parameters must be JSON data') from error
    if not isinstance(normalized, dict):
        raise ArtifactError('artifact parameters must be an object')
    return normalized


def _component(value: str, field: str) -> str:
    if not value or value in {'.', '..'} or '/' in value or '\\' in value:
        raise ArtifactError(f'{field} must be one path component')
    return value


def prepare_json_artifact(
    kind: str,
    schema: str,
    payload: object,
    *,
    tool_id: str,
    tool_version: str,
    environment_fingerprint: str,
    inputs: tuple[str, ...] = (),
    parameters: dict[str, object] | None = None,
) -> tuple[ArtifactRef, dict[str, object], dict[str, object]]:
    """Prepare an immutable artifact identity without writing it to disk."""
    from .artifact_contracts import ArtifactRef
    from .contract_primitives import content_id, required_string

    kind = _component(required_string(kind, 'kind'), 'kind')
    schema = required_string(schema, 'schema')
    tool_id = required_string(tool_id, 'tool_id')
    tool_version = required_string(tool_version, 'tool_version')
    environment_fingerprint = required_string(
        environment_fingerprint, 'environment_fingerprint'
    )
    if not isinstance(inputs, tuple) or not all(
        isinstance(item, str) and item for item in inputs
    ):
        raise ArtifactError('inputs must be a string tuple')
    if len(inputs) != len(set(inputs)):
        raise ArtifactError('inputs must not contain duplicates')
    normalized_parameters = _parameters(parameters)
    try:
        content_sha256 = hashlib.sha256(canonical_json(payload)).hexdigest()
    except (TypeError, ValueError) as error:
        raise ArtifactError('artifact payload must be JSON data') from error
    identity = {
        'kind': kind,
        'schema': schema,
        'content_sha256': content_sha256,
        'tool_id': tool_id,
        'tool_version': tool_version,
        'environment_fingerprint': environment_fingerprint,
        'inputs': list(inputs),
        'parameters': normalized_parameters,
    }
    ref = ArtifactRef(
        artifact_id=content_id('artifact', identity),
        kind=kind,
        schema=schema,
        content_sha256=content_sha256,
        tool_id=tool_id,
        tool_version=tool_version,
        environment_fingerprint=environment_fingerprint,
        inputs=inputs,
    )
    manifest = {
        'schema_version': 1,
        'artifact': ref.to_dict(),
        'parameters': normalized_parameters,
    }
    return ref, manifest, normalized_parameters


class ArtifactStore:
    """Global immutable JSON artifact store shared by all sessions."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.artifacts_root = self.project_root / '.workspace' / 'artifacts'

    def _directory(self, ref: ArtifactRef) -> Path:
        return self.artifacts_root / ref.kind / ref.artifact_id

    def _manifest_path(self, ref: ArtifactRef) -> Path:
        return self._directory(ref) / 'manifest.json'

    def _payload_path(self, ref: ArtifactRef) -> Path:
        return self._directory(ref) / 'payload.json'

    def put_json(
        self,
        kind: str,
        schema: str,
        payload: object,
        *,
        tool_id: str,
        tool_version: str,
        environment_fingerprint: str,
        inputs: tuple[str, ...] = (),
        parameters: dict[str, object] | None = None,
    ) -> ArtifactRef:
        """Store a JSON payload, refusing every mutation after first write."""
        for input_id in inputs:
            self.load(input_id)
        ref, manifest, _ = prepare_json_artifact(
            kind,
            schema,
            payload,
            tool_id=tool_id,
            tool_version=tool_version,
            environment_fingerprint=environment_fingerprint,
            inputs=inputs,
            parameters=parameters,
        )
        directory = self._directory(ref)
        if directory.exists():
            existing = self.load(ref.artifact_id)
            if (
                existing['manifest'] != manifest
                or existing['payload'] != payload
            ):
                raise ArtifactIntegrityError(
                    f'artifact identity conflict: {ref.artifact_id}'
                )
            return ref
        directory.mkdir(parents=True, exist_ok=False)
        try:
            write_json(self._payload_path(ref), payload)
            write_json(self._manifest_path(ref), manifest)
        except Exception:
            # A partial directory is evidence of an interrupted write. Keep it
            # visible for audit rather than silently replacing it later.
            raise
        return ref

    def load(
        self,
        artifact_id: str,
        *,
        _seen: frozenset[str] = frozenset(),
    ) -> dict[str, object]:
        """Load and verify one artifact, including canonical payload hash."""
        from .contract_primitives import validate_id

        if not isinstance(artifact_id, str) or not artifact_id:
            raise ArtifactError('artifact_id must be a non-empty string')
        if artifact_id in _seen:
            raise ArtifactIntegrityError(
                f'artifact input cycle detected: {artifact_id}'
            )
        _seen = _seen | {artifact_id}
        try:
            validate_id(artifact_id, 'artifact_id')
        except ValueError as error:
            raise ArtifactError(str(error)) from error
        matches = list(self.artifacts_root.glob(f'*/{artifact_id}'))
        if len(matches) != 1:
            raise ArtifactError(f'artifact does not exist: {artifact_id}')
        directory = matches[0]
        try:
            manifest = read_json_object(
                directory / 'manifest.json', 'artifact manifest'
            )
            payload = json.loads(
                (directory / 'payload.json').read_text(encoding='utf-8')
            )
        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            ValueError,
        ) as error:
            raise ArtifactIntegrityError(
                f'artifact cannot be read: {artifact_id}'
            ) from error
        try:
            from .artifact_contracts import ArtifactRef
            from .contract_primitives import ContractError

            ref = ArtifactRef.from_dict(manifest['artifact'])
            parameters = _parameters(manifest.get('parameters', {}))
        except (KeyError, TypeError, ContractError) as error:
            raise ArtifactIntegrityError(
                f'artifact manifest is invalid: {artifact_id}'
            ) from error
        if ref.artifact_id != artifact_id or directory.parent.name != ref.kind:
            raise ArtifactIntegrityError(
                f'artifact path does not match manifest: {artifact_id}'
            )
        actual_hash = hashlib.sha256(canonical_json(payload)).hexdigest()
        if actual_hash != ref.content_sha256:
            raise ArtifactIntegrityError(
                f'artifact payload hash mismatch: {artifact_id}'
            )
        identity = {
            'kind': ref.kind,
            'schema': ref.schema,
            'content_sha256': ref.content_sha256,
            'tool_id': ref.tool_id,
            'tool_version': ref.tool_version,
            'environment_fingerprint': ref.environment_fingerprint,
            'inputs': list(ref.inputs),
            'parameters': parameters,
        }
        from .contract_primitives import content_id

        if content_id('artifact', identity) != ref.artifact_id:
            raise ArtifactIntegrityError(
                f'artifact lineage mismatch: {artifact_id}'
            )
        for input_id in ref.inputs:
            try:
                self.load(input_id, _seen=_seen)
            except ArtifactError as error:
                raise ArtifactIntegrityError(
                    f'artifact input is invalid: {artifact_id} -> {input_id}'
                ) from error
        return {
            'manifest': {
                'schema_version': 1,
                'artifact': ref.to_dict(),
                'parameters': parameters,
            },
            'payload': payload,
        }

    def ref(self, artifact_id: str) -> ArtifactRef:
        from .artifact_contracts import ArtifactRef

        return ArtifactRef.from_dict(
            self.load(artifact_id)['manifest']['artifact']
        )

    def verify(self, ref: ArtifactRef) -> None:
        from .artifact_contracts import ArtifactRef

        loaded = self.load(ref.artifact_id)
        actual = ArtifactRef.from_dict(loaded['manifest']['artifact'])
        if actual != ref:
            raise ArtifactIntegrityError(
                f'artifact reference mismatch: {ref.artifact_id}'
            )
