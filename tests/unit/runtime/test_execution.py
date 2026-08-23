import json
from pathlib import Path

from paddle_phi_analyzer.runtime.capabilities import (
    CapabilityDescriptor,
    CapabilityRegistry,
)
from paddle_phi_analyzer.runtime.capability_api import CapabilityContext
from paddle_phi_analyzer.runtime.contracts import CapabilityResult
from paddle_phi_analyzer.runtime.execution import (
    ArtifactBinding,
    ExecutionRequest,
    ExplorerRuntime,
)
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


def test_execution_materializes_staged_output_and_returns_receipt(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(source_lock, target, profile)
    registry = CapabilityRegistry(register_defaults=False)

    def handler(context: CapabilityContext) -> CapabilityResult:
        ref = context.artifacts.put_json(
            'probe',
            'probe-v1',
            {'value': context.text('value')},
            tool_id='fixture.probe',
            tool_version='1',
            environment_fingerprint=context.session.identity.environment_id,
        )
        return CapabilityResult(
            capability_id='probe',
            status='ok',
            artifacts=(ref,),
        )

    registry.register(
        CapabilityDescriptor(
            capability_id='probe',
            version='1',
            description='staged fixture probe',
            produces=('probe',),
        ),
        handler,
    )
    runtime = ExplorerRuntime(
        tmp_path,
        store=store,
        registry=registry,
    )
    receipt = runtime.execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='probe',
            parameters={'value': 'observed'},
            decision={'reason': 'test staging'},
        )
    )
    assert receipt.status == 'ok'
    assert receipt.committed is True
    assert receipt.event_id == receipt.session.event_ids[-1]
    artifact_id = receipt.result.artifacts[0].artifact_id
    assert store.artifacts.load(artifact_id)['payload'] == {'value': 'observed'}
    assert store.audit(session.session_id)['status'] == 'ok'


def test_execution_uses_named_bindings_and_commits_blocked_attempts(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(source_lock, target, profile)
    source = store.artifacts.put_json(
        'source-evidence',
        'source-evidence-v1',
        {'text': 'fixture'},
        tool_id='fixture.source',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    registry = CapabilityRegistry(register_defaults=False)
    called: list[bool] = []

    def handler(context: CapabilityContext) -> CapabilityResult:
        called.append(True)
        assert context.input_artifacts == (source.artifact_id,)
        assert context.input_bindings == (('evidence', (source.artifact_id,)),)
        payload = context.artifacts.load(context.text('evidence'))['payload']
        ref = context.artifacts.put_json(
            'probe',
            'probe-v1',
            payload,
            tool_id='fixture.bound',
            tool_version='1',
            environment_fingerprint=context.session.identity.environment_id,
            inputs=(context.text('evidence'),),
        )
        return CapabilityResult(
            capability_id='probe.bound',
            status='ok',
            artifacts=(ref,),
        )

    registry.register(
        CapabilityDescriptor(
            capability_id='probe.bound',
            version='1',
            description='named binding fixture',
            consumes=('source-evidence',),
            produces=('probe',),
        ),
        handler,
    )
    runtime = ExplorerRuntime(tmp_path, store=store, registry=registry)
    receipt = runtime.execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='probe.bound',
            inputs=(ArtifactBinding('evidence', (source.artifact_id,)),),
        )
    )
    assert receipt.status == 'ok'
    assert receipt.result.artifacts[0].inputs == (source.artifact_id,)
    assert called == [True]

    unexpected = store.artifacts.put_json(
        'wrong-kind',
        'wrong-kind-v1',
        {'value': 1},
        tool_id='fixture.wrong',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    rejected = runtime.execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='probe.bound',
            inputs=(ArtifactBinding('evidence', (unexpected.artifact_id,)),),
        )
    )
    assert rejected.status == 'blocked'
    assert rejected.committed is True
    assert rejected.event_id is not None
    assert called == [True]


def test_execution_preserves_explicit_branch_parent(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(source_lock, target, profile)
    registry = CapabilityRegistry(register_defaults=False)

    def handler(context: CapabilityContext) -> CapabilityResult:
        ref = context.artifacts.put_json(
            'branch-probe',
            'branch-probe-v1',
            {'value': context.text('value')},
            tool_id='fixture.branch',
            tool_version='1',
            environment_fingerprint=context.session.identity.environment_id,
        )
        return CapabilityResult(
            capability_id='branch.probe',
            status='ok',
            artifacts=(ref,),
        )

    registry.register(
        CapabilityDescriptor(
            capability_id='branch.probe',
            version='1',
            description='branch fixture',
            produces=('branch-probe',),
        ),
        handler,
    )
    runtime = ExplorerRuntime(tmp_path, store=store, registry=registry)
    left = runtime.execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='branch.probe',
            parameters={'value': 'left'},
        )
    )
    right = runtime.execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='branch.probe',
            parameters={'value': 'right'},
            parent_events=(session.event_ids[0],),
            decision={'relation': 'branch'},
        )
    )
    snapshot = store.snapshot(session.session_id)
    assert left.event_id in snapshot['events']
    assert right.event_id in snapshot['events']
    assert len(snapshot['events']) == 3
    assert set(snapshot['artifact_heads']) == {
        left.result.artifacts[0].artifact_id,
        right.result.artifacts[0].artifact_id,
    }
    assert store.audit(session.session_id)['status'] == 'ok'
