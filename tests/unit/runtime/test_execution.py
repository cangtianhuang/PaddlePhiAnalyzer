import json
import multiprocessing
import subprocess
from pathlib import Path

import pytest

from paddle_phi_analyzer.runtime.capabilities import (
    CapabilityDescriptor,
    CapabilityInputSpec,
    CapabilityOutputSpec,
    CapabilityRegistry,
)
from paddle_phi_analyzer.runtime.capability_api import CapabilityContext
from paddle_phi_analyzer.runtime.capability_contracts import (
    AdapterResult,
    ArtifactDraft,
    CapabilityResult,
)
from paddle_phi_analyzer.runtime.execution import (
    ArtifactBinding,
    ExecutionPersistenceError,
    ExecutionRequest,
    ExplorerRuntime,
)
from paddle_phi_analyzer.runtime.session_store import SessionStore


def _run_concurrent_attempt(
    values: tuple[str, str, int, str | None],
) -> str:
    root, session_id, revision, tip = values
    runtime = ExplorerRuntime(Path(root))
    try:
        runtime.execute(
            ExecutionRequest(
                session_id=session_id,
                capability_id='frontend.inventory',
                parameters={'path': '.workspace/paddle/paddle/kernel.cu'},
                expected_revision=revision,
                expected_tip=tip,
            )
        )
    except ExecutionPersistenceError:
        return 'conflict'
    return 'ok'


def _session_root(root: Path) -> tuple[Path, Path, Path]:
    paddle = root / '.workspace' / 'paddle'
    source = paddle / 'paddle' / 'kernel.cu'
    source.parent.mkdir(parents=True)
    source.write_text(
        'PD_REGISTER_KERNEL(fixture, GPU, ALL_LAYOUT, Kernel, float) {}\n',
        encoding='utf-8',
    )
    subprocess.run(['git', '-C', str(paddle), 'init'], check=True)
    subprocess.run(['git', '-C', str(paddle), 'add', '.'], check=True)
    subprocess.run(
        [
            'git',
            '-C',
            str(paddle),
            '-c',
            'user.name=Test',
            '-c',
            'user.email=test@example.com',
            'commit',
            '-m',
            'fixture',
        ],
        check=True,
        capture_output=True,
    )
    commit = subprocess.run(
        ['git', '-C', str(paddle), 'rev-parse', 'HEAD'],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    configs = root / 'configs'
    configs.mkdir()
    source_lock = configs / 'source.json'
    source_lock.write_text(
        json.dumps(
            {
                'schema_version': 2,
                'commit': commit,
                'workspace': '.workspace/paddle',
            }
        ),
        encoding='utf-8',
    )
    target = configs / 'target.json'
    target.write_text(
        json.dumps(
            {
                'schema_version': 2,
                'target_id': 'fixture-target',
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
                'paddle_commit': commit,
                'manifest': 'environment.json',
                'fingerprint': 'b' * 64,
            }
        ),
        encoding='utf-8',
    )
    (configs / 'objective.json').write_text(
        json.dumps(
            {
                'schema_version': 1,
                'objective_id': 'boundary-safety-v1',
                'version': '1',
                'description': 'fixture objective',
                'applicability': {'target_kind': ['kernel']},
                'obligations': [
                    {
                        'id': 'semantic-complete',
                        'description': 'fixture semantic obligation',
                        'rule_id': 'semantic-complete',
                        'required_evidence': [
                            {'kind': 'semantic', 'schema': 'semantic-v1'}
                        ],
                    },
                    {
                        'id': 'boundary-contracts-observed',
                        'description': 'fixture contract obligation',
                        'rule_id': 'boundary-contracts-observed',
                        'required_evidence': [
                            {
                                'kind': 'contracts',
                                'schema': 'boundary-contracts-v1',
                            }
                        ],
                    },
                    {
                        'id': 'symbolic-paths-covered',
                        'description': 'fixture paths obligation',
                        'rule_id': 'symbolic-paths-covered',
                        'required_evidence': [
                            {'kind': 'paths', 'schema': 'symbolic-paths-v1'}
                        ],
                    },
                ],
                'allowed_results': [
                    'BUG',
                    'CLEAN_REJECT',
                    'SUPPORTED_STATIC',
                    'UNKNOWN',
                ],
            }
        ),
        encoding='utf-8',
    )
    return source_lock, target, profile


def test_execution_materializes_staged_output_and_returns_receipt(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    registry = CapabilityRegistry(register_builtins=False)

    def handler(context: CapabilityContext) -> AdapterResult:
        context.draft_json(
            'probe',
            'probe-v1',
            {'value': context.text('value')},
            tool_id='fixture.probe',
            tool_version='1',
            environment_fingerprint=context.session.identity.environment_id,
        )
        return AdapterResult(
            capability_id='probe',
            status='ok',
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
    artifact = store.artifacts.load(artifact_id)
    assert artifact['payload'] == {'value': 'observed'}
    assert artifact['manifest']['parameters']['effective_parameters'] == {
        'value': 'observed'
    }
    assert store.audit(session.session_id)['status'] == 'ok'


def test_execution_materializes_untrusted_draft_with_runtime_identity(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    registry = CapabilityRegistry(register_builtins=False)

    def handler(_: CapabilityContext) -> AdapterResult:
        return AdapterResult(
            capability_id='probe.draft',
            status='ok',
            drafts=(
                ArtifactDraft(
                    output_key='evidence',
                    kind='draft-evidence',
                    schema='draft-evidence-v1',
                    payload={'observed': True},
                    inputs=(session.policy.objective_bindings[0].artifact_id,),
                ),
            ),
        )

    registry.register(
        CapabilityDescriptor(
            capability_id='probe.draft',
            version='7',
            description='draft fixture',
            produces=('draft-evidence',),
            outputs=(
                CapabilityOutputSpec('draft-evidence', ('draft-evidence-v1',)),
            ),
        ),
        handler,
    )
    runtime = ExplorerRuntime(tmp_path, store=store, registry=registry)
    receipt = runtime.execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='probe.draft',
        )
    )

    assert receipt.status == 'ok'
    ref = receipt.result.artifacts[0]
    assert ref.tool_id == 'probe.draft'
    assert ref.tool_version == '7'
    assert ref.environment_fingerprint == session.identity.environment_id
    assert store.artifacts.load(ref.artifact_id)['payload'] == {
        'observed': True
    }
    assert ref.inputs == (session.policy.objective_bindings[0].artifact_id,)


def test_execution_rejects_draft_fabricated_input_and_path(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    registry = CapabilityRegistry(register_builtins=False)

    def handler(context: CapabilityContext) -> AdapterResult:
        return AdapterResult(
            capability_id='probe.draft-invalid',
            status='ok',
            drafts=(
                ArtifactDraft(
                    output_key='evidence',
                    kind='draft-evidence',
                    schema='draft-evidence-v1',
                    payload={'path': '/tmp/child-only'},
                    inputs=('artifact-not-bound',),
                ),
            ),
        )

    registry.register(
        CapabilityDescriptor(
            capability_id='probe.draft-invalid',
            version='1',
            description='invalid draft fixture',
            produces=('draft-evidence',),
            outputs=(
                CapabilityOutputSpec('draft-evidence', ('draft-evidence-v1',)),
            ),
        ),
        handler,
    )
    receipt = ExplorerRuntime(tmp_path, store=store, registry=registry).execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='probe.draft-invalid',
        )
    )

    assert receipt.status == 'blocked'
    assert receipt.diagnostics[0]['code'] == 'artifact-draft-invalid'
    assert receipt.result.artifacts == ()


def test_execution_rejects_draft_path_leak(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    registry = CapabilityRegistry(register_builtins=False)

    def handler(_: CapabilityContext) -> AdapterResult:
        return AdapterResult(
            capability_id='probe.draft-path',
            status='ok',
            drafts=(
                ArtifactDraft(
                    output_key='evidence',
                    kind='draft-evidence',
                    schema='draft-evidence-v1',
                    payload={'path': '/tmp/child-only'},
                ),
            ),
        )

    registry.register(
        CapabilityDescriptor(
            capability_id='probe.draft-path',
            version='1',
            description='path leak fixture',
            produces=('draft-evidence',),
            outputs=(
                CapabilityOutputSpec('draft-evidence', ('draft-evidence-v1',)),
            ),
        ),
        handler,
    )
    receipt = ExplorerRuntime(tmp_path, store=store, registry=registry).execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='probe.draft-path',
        )
    )

    assert receipt.status == 'blocked'
    assert receipt.diagnostics[0]['code'] == 'artifact-draft-invalid'


def test_execution_accepts_operator_slash_in_ast_payload(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    registry = CapabilityRegistry(register_builtins=False)

    def handler(_: CapabilityContext) -> AdapterResult:
        return AdapterResult(
            capability_id='probe.operator',
            status='ok',
            drafts=(
                ArtifactDraft(
                    output_key='ast',
                    kind='ast',
                    schema='generic-ast-manifest-v1',
                    payload={'ast': {'kind': 'BinaryOperator', 'opcode': '/'}},
                ),
            ),
        )

    registry.register(
        CapabilityDescriptor(
            capability_id='probe.operator',
            version='1',
            description='operator payload fixture',
            produces=('ast',),
            outputs=(
                CapabilityOutputSpec('ast', ('generic-ast-manifest-v1',)),
            ),
        ),
        handler,
    )
    receipt = ExplorerRuntime(tmp_path, store=store, registry=registry).execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='probe.operator',
        )
    )

    assert receipt.status == 'ok'
    assert receipt.result.artifacts


def test_execution_uses_named_bindings_and_commits_blocked_attempts(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    source = store.artifacts.put_json(
        'source-evidence',
        'source-evidence-v1',
        {'text': 'fixture'},
        tool_id='fixture.source',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    registry = CapabilityRegistry(register_builtins=False)
    called: list[bool] = []

    def handler(context: CapabilityContext) -> AdapterResult:
        called.append(True)
        assert context.input_artifacts == (source.artifact_id,)
        assert context.artifact_bindings == (
            ('evidence', (source.artifact_id,)),
        )
        payload = context.artifacts.load(context.text('evidence'))['payload']
        context.draft_json(
            'probe',
            'probe-v1',
            payload,
            tool_id='fixture.bound',
            tool_version='1',
            environment_fingerprint=context.session.identity.environment_id,
            inputs=(context.text('evidence'),),
        )
        return AdapterResult(
            capability_id='probe.bound',
            status='ok',
        )

    registry.register(
        CapabilityDescriptor(
            capability_id='probe.bound',
            version='1',
            description='named binding fixture',
            inputs=(CapabilityInputSpec('evidence', ('source-evidence',)),),
            outputs=(CapabilityOutputSpec('probe', ('probe-v1',)),),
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
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    registry = CapabilityRegistry(register_builtins=False)

    def handler(context: CapabilityContext) -> AdapterResult:
        context.draft_json(
            'branch-probe',
            'branch-probe-v1',
            {'value': context.text('value')},
            tool_id='fixture.branch',
            tool_version='1',
            environment_fingerprint=context.session.identity.environment_id,
        )
        return AdapterResult(
            capability_id='branch.probe',
            status='ok',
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


def test_execution_rejects_stale_revision_without_appending_event(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    registry = CapabilityRegistry(register_builtins=False)

    def handler(context: CapabilityContext) -> CapabilityResult:
        return CapabilityResult(capability_id='probe.stale', status='ok')

    registry.register(
        CapabilityDescriptor(
            capability_id='probe.stale',
            version='1',
            description='stale revision fixture',
        ),
        handler,
    )
    runtime = ExplorerRuntime(tmp_path, store=store, registry=registry)
    request = ExecutionRequest(
        session_id=session.session_id,
        capability_id='probe.stale',
        expected_revision=session.revision,
        expected_tip=session.tip_event_id,
    )
    first = runtime.execute(request)
    assert first.committed is True
    with pytest.raises(ExecutionPersistenceError, match='conflict'):
        runtime.execute(request)
    assert len(store.load(session.session_id).event_ids) == 2


def test_execution_graph_commit_failure_does_not_append_partial_event(
    tmp_path, monkeypatch
):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    registry = CapabilityRegistry(register_builtins=False)

    def handler(context: CapabilityContext) -> AdapterResult:
        context.draft_json(
            'probe.atomic',
            'probe-atomic-v1',
            {'value': 'staged'},
            tool_id='fixture.atomic',
            tool_version='1',
            environment_fingerprint=context.session.identity.environment_id,
        )
        return AdapterResult(capability_id='probe.atomic', status='ok')

    registry.register(
        CapabilityDescriptor(
            capability_id='probe.atomic',
            version='1',
            description='atomic graph fixture',
            produces=('probe.atomic',),
        ),
        handler,
    )
    runtime = ExplorerRuntime(tmp_path, store=store, registry=registry)
    monkeypatch.setattr(
        store,
        '_write_graph',
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError('disk full')),
    )
    with pytest.raises(ExecutionPersistenceError, match='disk full'):
        runtime.execute(
            ExecutionRequest(
                session_id=session.session_id,
                capability_id='probe.atomic',
            )
        )
    assert store.load(session.session_id).event_ids == session.event_ids


def test_concurrent_processes_serialize_session_commit(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    values = (
        str(tmp_path),
        session.session_id,
        session.revision,
        session.tip_event_id,
    )
    context = multiprocessing.get_context('fork')
    with context.Pool(2) as pool:
        results = pool.map(_run_concurrent_attempt, (values, values))
    assert sorted(results) == ['conflict', 'ok']
    assert len(store.load(session.session_id).event_ids) == 2
