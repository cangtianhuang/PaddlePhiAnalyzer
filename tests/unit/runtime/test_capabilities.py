import json
from pathlib import Path

from paddle_phi_analyzer.runtime.capabilities import CapabilityRegistry
from paddle_phi_analyzer.runtime.capability_api import CapabilityContext
from paddle_phi_analyzer.runtime.session import SessionStore

COMMIT = 'a' * 40


def _session_root(root: Path) -> tuple[Path, Path, Path]:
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
    source = root / 'paddle' / 'kernel.cu'
    source.parent.mkdir()
    source.write_text('void Kernel() {}\n', encoding='utf-8')
    return source_lock, target, profile


def test_registry_exposes_frontend_adapters_and_unknown_is_blocked():
    registry = CapabilityRegistry()
    ids = {item.capability_id for item in registry.descriptors()}
    assert {
        'frontend.inventory',
        'frontend.kernel-discover',
        'frontend.ast-build',
        'frontend.semantic',
    } <= ids
    result = registry.invoke('frontend.inventory', {})
    assert result.status == 'blocked'
    assert result.diagnostics[0]['code'] == 'session-context-required'


def test_inventory_capability_writes_artifact_and_session_graph(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(source_lock, target, profile)
    context = CapabilityContext(
        project_root=tmp_path,
        session=session,
        artifacts=store.artifacts,
        input_payload={},
    )
    result = CapabilityRegistry().invoke(
        'frontend.inventory',
        {'path': 'paddle/kernel.cu'},
        context=context,
    )
    assert result.status == 'ok'
    assert len(result.artifacts) == 1
    assert result.artifacts[0].kind == 'inventory'
    updated = store.append_result(session.session_id, result)
    assert updated.artifact_heads == (result.artifacts[0].artifact_id,)
    assert updated.claim_ids
    assert store.audit(session.session_id)['status'] == 'ok'


def test_kernel_discovery_consumes_inventory_lineage(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(source_lock, target, profile)
    context = CapabilityContext(
        project_root=tmp_path,
        session=session,
        artifacts=store.artifacts,
        input_payload={},
    )
    inventory = CapabilityRegistry().invoke(
        'frontend.inventory',
        {'path': 'paddle/kernel.cu'},
        context=context,
    )
    store.append_result(session.session_id, inventory)
    session = store.load(session.session_id)
    discovery = CapabilityRegistry().invoke(
        'frontend.kernel-discover',
        {'inventory_artifact': inventory.artifacts[0].artifact_id},
        context=CapabilityContext(
            project_root=tmp_path,
            session=session,
            artifacts=store.artifacts,
            input_payload={},
        ),
    )
    assert discovery.status == 'ok'
    assert discovery.artifacts[0].inputs == (
        inventory.artifacts[0].artifact_id,
    )
    updated = store.append_result(
        session.session_id,
        discovery,
        input_artifacts=discovery.artifacts[0].inputs,
    )
    assert updated.artifact_heads == (discovery.artifacts[0].artifact_id,)
    assert store.audit(session.session_id)['status'] == 'ok'


def test_changed_inventory_source_becomes_integrity_error_and_freezes(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(source_lock, target, profile)
    inventory = CapabilityRegistry().invoke(
        'frontend.inventory',
        {'path': 'paddle/kernel.cu'},
        context=CapabilityContext(
            project_root=tmp_path,
            session=session,
            artifacts=store.artifacts,
            input_payload={},
        ),
    )
    store.append_result(session.session_id, inventory)
    (tmp_path / 'paddle' / 'kernel.cu').write_text(
        'void Kernel() { changed(); }\n', encoding='utf-8'
    )
    result = CapabilityRegistry().invoke(
        'frontend.kernel-discover',
        {'inventory_artifact': inventory.artifacts[0].artifact_id},
        context=CapabilityContext(
            project_root=tmp_path,
            session=store.load(session.session_id),
            artifacts=store.artifacts,
            input_payload={},
        ),
    )
    assert result.status == 'integrity_error'
    updated = store.append_result(
        session.session_id,
        result,
        input_artifacts=(inventory.artifacts[0].artifact_id,),
    )
    assert updated.status == 'FROZEN'


def test_inventory_capability_preserves_scope_block(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(source_lock, target, profile)
    context = CapabilityContext(
        project_root=tmp_path,
        session=session,
        artifacts=store.artifacts,
        input_payload={},
    )
    result = CapabilityRegistry().invoke(
        'frontend.inventory',
        {'path': 'other.cu'},
        context=context,
    )
    assert result.status == 'blocked'
    assert result.diagnostics[0]['code'] == 'input-invalid'
