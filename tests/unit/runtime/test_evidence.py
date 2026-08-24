import json
import subprocess

from paddle_phi_analyzer.runtime.capabilities import (
    CapabilityDescriptor,
    CapabilityRegistry,
)
from paddle_phi_analyzer.runtime.capability_contracts import CapabilityResult
from paddle_phi_analyzer.runtime.evidence_contracts import Claim, Gap
from paddle_phi_analyzer.runtime.execution import (
    ExecutionRequest,
    ExplorerRuntime,
)
from paddle_phi_analyzer.runtime.session_store import SessionStore


def _session(tmp_path):
    paddle = tmp_path / '.workspace' / 'paddle'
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
    configs = tmp_path / 'configs'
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
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    artifact = store.artifacts.put_json(
        'semantic',
        'semantic-v1',
        {
            'function': 'Kernel',
            'location': {'path': 'paddle/kernel.cu', 'line': 7, 'column': 3},
        },
        tool_id='fixture.semantic',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    committed = store.append_result(
        session.session_id,
        CapabilityResult(
            capability_id='fixture.observe',
            status='incomplete',
            artifacts=(artifact,),
            claims=(
                Claim(
                    claim_id='claim-kernel-location',
                    claim_type='kernel',
                    disposition='observed',
                    statement='Kernel location is known',
                    evidence=(artifact.artifact_id,),
                    locations=(
                        {'path': 'paddle/kernel.cu', 'line': 7, 'column': 3},
                    ),
                ),
            ),
            gaps=(
                Gap(
                    gap_id='gap-dynamic-range',
                    code='dynamic-range',
                    severity='blocking',
                    statement='The loop range is dynamic',
                    evidence=(artifact.artifact_id,),
                ),
            ),
        ),
    )
    return store, committed, artifact


def _execute(store, session_id, parameters=None, inputs=()):
    return ExplorerRuntime(store.project_root, store=store).execute(
        ExecutionRequest(
            session_id=session_id,
            capability_id='evidence.inspect',
            parameters=parameters or {},
            inputs=inputs,
        )
    )


def test_inspection_filters_committed_evidence_without_persisting(tmp_path):
    store, session, artifact = _session(tmp_path)
    before = store.snapshot(session.session_id)

    receipt = _execute(
        store,
        session.session_id,
        {
            'artifact_kind': 'semantic',
            'location': {'path': 'paddle/kernel.cu', 'line': 7},
        },
    )

    assert receipt.status == 'ok'
    assert receipt.committed is False
    assert receipt.event_id is None
    assert [item['artifact_id'] for item in receipt.result.observations] == [
        artifact.artifact_id
    ]
    assert store.snapshot(session.session_id) == before


def test_inspection_returns_gap_and_event_queries(tmp_path):
    store, session, _ = _session(tmp_path)

    gap = _execute(store, session.session_id, {'gap_code': 'dynamic-range'})
    event = _execute(
        store,
        session.session_id,
        {'event_id': session.event_ids[-1]},
    )

    assert [item['gap_id'] for item in gap.result.observations] == [
        'gap-dynamic-range'
    ]
    assert [item['event_id'] for item in event.result.observations] == [
        session.event_ids[-1]
    ]
    assert store.load(session.session_id).event_ids == session.event_ids


def test_inspection_supports_transitive_lineage_and_explains_empty(tmp_path):
    store, session, artifact = _session(tmp_path)
    derived = store.artifacts.put_json(
        'proof',
        'proof-v1',
        {'location': {'path': 'paddle/kernel.cu', 'line': 7}},
        tool_id='fixture.proof',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
        inputs=(artifact.artifact_id,),
    )
    store.append_result(
        session.session_id,
        CapabilityResult(
            capability_id='fixture.proof', status='ok', artifacts=(derived,)
        ),
    )

    result = _execute(
        store,
        session.session_id,
        {'lineage_input': artifact.artifact_id},
    )
    empty = _execute(
        store,
        session.session_id,
        {'artifact_kind': 'does-not-exist'},
    )

    assert {item['artifact_id'] for item in result.result.observations} == {
        artifact.artifact_id,
        derived.artifact_id,
    }
    assert empty.status == 'ok'
    assert empty.result.observations == ()
    assert empty.result.diagnostics[0]['code'] == 'evidence-query-empty'


def test_inspection_blocks_artifacts_not_committed_to_session(tmp_path):
    store, session, _ = _session(tmp_path)
    external = store.artifacts.put_json(
        'external',
        'external-v1',
        {'value': 1},
        tool_id='fixture.external',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )

    receipt = _execute(
        store,
        session.session_id,
        {'artifact_id': external.artifact_id},
    )

    assert receipt.status == 'blocked'
    assert receipt.committed is False
    assert (
        receipt.result.diagnostics[0]['code']
        == 'evidence-artifact-unauthorized'
    )
    assert store.load(session.session_id).event_ids == session.event_ids


def test_receipt_only_contract_rejects_persisted_outputs(tmp_path):
    store, session, artifact = _session(tmp_path)
    registry = CapabilityRegistry(register_builtins=False)
    registry.register(
        CapabilityDescriptor(
            capability_id='probe.inspect',
            version='1',
            description='invalid receipt-only fixture',
            failure_modes=('blocked',),
            persistence='receipt',
        ),
        lambda _: CapabilityResult(
            capability_id='probe.inspect',
            status='ok',
            artifacts=(artifact,),
        ),
    )

    receipt = ExplorerRuntime(tmp_path, store=store, registry=registry).execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='probe.inspect',
        )
    )

    assert receipt.status == 'blocked'
    assert receipt.committed is False
    assert (
        receipt.result.diagnostics[0]['code'] == 'capability-receipt-mutation'
    )
    assert store.load(session.session_id).event_ids == session.event_ids
