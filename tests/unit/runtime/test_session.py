import json
from pathlib import Path

import pytest

from paddle_phi_analyzer.runtime.capabilities import CapabilityRegistry
from paddle_phi_analyzer.runtime.contracts import (
    ArtifactRef,
    Claim,
    ContractError,
    Gap,
    SessionPolicy,
    content_id,
)
from paddle_phi_analyzer.runtime.session import SessionStore

COMMIT = 'a' * 40


def _config(root: Path) -> tuple[Path, Path, Path]:
    configs = root / 'configs'
    configs.mkdir()
    source_lock = configs / 'source.json'
    source_lock.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'repository': 'https://example.invalid/Paddle.git',
                'branch': 'develop',
                'commit': COMMIT,
                'workspace': '.workspace/paddle',
                'shallow': True,
            }
        ),
        encoding='utf-8',
    )
    target = configs / 'target.json'
    target.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'target_id': 'fixture-target',
                'paddle_commit': COMMIT,
                'kernel_name': 'fixture',
                'backend': 'GPU',
                'layout': 'ALL_LAYOUT',
                'dtype': 'float',
                'source': 'paddle/kernel.cu',
                'entry': 'Kernel',
            }
        ),
        encoding='utf-8',
    )
    profile = configs / 'profile.json'
    profile.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'profile_id': 'fixture-profile',
                'paddle_commit': COMMIT,
                'manifest': 'environment.json',
                'fingerprint': 'b' * 64,
            }
        ),
        encoding='utf-8',
    )
    return source_lock, target, profile


def test_session_create_persists_identity_policy_and_event(tmp_path):
    source_lock, target, profile = _config(tmp_path)
    record = SessionStore(tmp_path).create(source_lock, target, profile)

    assert record.status == 'OPEN'
    assert record.identity.target_id == 'fixture-target'
    assert record.policy.allow_scope_expansion is True
    assert len(record.event_ids) == 1
    loaded = SessionStore(tmp_path).load(record.session_id)
    assert loaded == record
    snapshot = SessionStore(tmp_path).snapshot(record.session_id)
    assert snapshot['events'] == list(record.event_ids)


def test_session_create_rejects_commit_mismatch(tmp_path):
    source_lock, target, profile = _config(tmp_path)
    target_payload = json.loads(target.read_text(encoding='utf-8'))
    target_payload['paddle_commit'] = 'c' * 40
    target.write_text(json.dumps(target_payload), encoding='utf-8')

    with pytest.raises(ContractError, match='commits differ'):
        SessionStore(tmp_path).create(source_lock, target, profile)


def test_content_addressed_contracts_and_policy_are_structured():
    artifact = ArtifactRef(
        artifact_id='artifact-fixture',
        kind='ast',
        schema='ast-v1',
        content_sha256='a' * 64,
        tool_id='fixture',
        tool_version='1',
        environment_fingerprint='env',
    )
    assert ArtifactRef.from_dict(artifact.to_dict()) == artifact
    assert content_id('claim', {'statement': 'x'}).startswith('claim-')
    claim = Claim('claim-1', 'entry', 'confirmed', 'entry resolved')
    gap = Gap('gap-1', 'missing', 'blocking', 'missing model')
    assert claim.to_dict()['authority'] == 'observed'
    assert gap.to_dict()['severity'] == 'blocking'
    assert SessionPolicy(('objective',), ('target.cu',)).read_only is True


def test_empty_registry_reports_recoverable_block_without_throwing():
    result = CapabilityRegistry().invoke('semantic.lower')
    assert result.status == 'blocked'
    assert result.retryable is False
    assert result.diagnostics[0]['code'] == 'capability-not-registered'
