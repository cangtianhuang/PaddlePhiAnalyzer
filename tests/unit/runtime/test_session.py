import json
import subprocess
from pathlib import Path

import pytest

from paddle_phi_analyzer.runtime.artifact_contracts import ArtifactRef
from paddle_phi_analyzer.runtime.artifacts import (
    ArtifactIntegrityError,
    ArtifactStore,
)
from paddle_phi_analyzer.runtime.capabilities import CapabilityRegistry
from paddle_phi_analyzer.runtime.capability_contracts import CapabilityResult
from paddle_phi_analyzer.runtime.contract_primitives import (
    ContractError,
    content_id,
)
from paddle_phi_analyzer.runtime.evidence_contracts import (
    Claim,
    Gap,
    RecoveryCapability,
    RecoveryObligation,
)
from paddle_phi_analyzer.runtime.execution import (
    ExecutionRequest,
    ExplorerRuntime,
)
from paddle_phi_analyzer.runtime.objectives import ObjectiveBinding
from paddle_phi_analyzer.runtime.session_contracts import SessionPolicy
from paddle_phi_analyzer.runtime.session_store import SessionStore


def _config(
    root: Path, *, source_relative: Path = Path('paddle/kernel.cu')
) -> tuple[Path, Path, Path]:
    paddle = root / '.workspace' / 'paddle'
    source = paddle / source_relative
    source.parent.mkdir(parents=True)
    source.write_text(
        'PD_REGISTER_KERNEL(fixture, GPU, ALL_LAYOUT, Kernel, float) {}\n',
        encoding='utf-8',
    )
    (source.parent / 'shared.cuh').write_text('shared\n', encoding='utf-8')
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
                'workspace': '.workspace/paddle',
                'commit': commit,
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
                'source': source_relative.as_posix(),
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
    objective = configs / 'objective.json'
    objective.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'objective_id': 'boundary-safety-v1',
                'version': '1',
                'description': 'fixture objective',
                'applicability': {
                    'target_kind': ['kernel'],
                    'backend': ['GPU'],
                    'layout': ['ALL_LAYOUT'],
                    'dtype': ['float'],
                },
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


def test_session_create_persists_identity_policy_and_event(tmp_path):
    source_lock, target, profile = _config(tmp_path)
    record = SessionStore(tmp_path).create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )

    assert record.status == 'OPEN'
    assert record.identity.target_id == 'fixture-target'
    assert record.policy.allow_scope_expansion is True
    assert len(record.event_ids) == 1
    loaded = SessionStore(tmp_path).load(record.session_id)
    assert loaded == record
    snapshot = SessionStore(tmp_path).snapshot(record.session_id)
    assert snapshot['events'] == list(record.event_ids)


def test_phi_session_scope_covers_shared_phi_implementation_tree(tmp_path):
    source_lock, target, profile = _config(
        tmp_path, source_relative=Path('paddle/phi/kernels/gpu/kernel.cu')
    )
    store = SessionStore(tmp_path)
    record = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )

    assert record.policy.scope_roots == ('.workspace/paddle/paddle/phi',)

    shared = (
        tmp_path
        / '.workspace'
        / 'paddle'
        / 'paddle'
        / 'phi'
        / 'core'
        / 'shared.h'
    )
    shared.parent.mkdir(parents=True)
    shared.write_text('shared\n', encoding='utf-8')
    expanded = (
        ExplorerRuntime(tmp_path, store=store)
        .execute(
            ExecutionRequest(
                session_id=record.session_id,
                capability_id='scope.expand',
                parameters={
                    'path': '.workspace/paddle/paddle/phi/core/shared.h',
                    'reason': 'follow shared PHI implementation',
                    'source_event': record.event_ids[0],
                },
            )
        )
        .session
    )

    assert expanded is not None
    assert '.workspace/paddle/paddle/phi/core/shared.h' in expanded.scope_paths


def test_session_create_rejects_commit_mismatch(tmp_path):
    source_lock, target, profile = _config(tmp_path)
    profile_payload = json.loads(profile.read_text(encoding='utf-8'))
    profile_payload['paddle_commit'] = 'c' * 40
    profile.write_text(json.dumps(profile_payload), encoding='utf-8')

    with pytest.raises(
        ContractError, match='profile and source lock commits differ'
    ):
        SessionStore(tmp_path).create(
            source_lock,
            target,
            profile,
            objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
        )


def test_session_create_requires_explicit_objective_lock(tmp_path):
    source_lock, target, profile = _config(tmp_path)

    with pytest.raises(TypeError, match='objective_lock_paths'):
        SessionStore(tmp_path).create(source_lock, target, profile)


def test_session_create_persists_objective_binding_and_artifact(tmp_path):
    source_lock, target, profile = _config(tmp_path)
    store = SessionStore(tmp_path)
    record = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )

    binding = record.policy.objective_bindings[0]
    assert binding.objective_id == 'boundary-safety-v1'
    assert binding.path == 'configs/objective.json'
    payload = store.artifacts.load(binding.artifact_id)
    assert payload['payload']['objective_id'] == binding.objective_id
    assert payload['manifest']['artifact']['schema'] == 'objective-v1'


def test_session_create_rejects_inapplicable_objective(tmp_path):
    source_lock, target, profile = _config(tmp_path)
    objective = tmp_path / 'configs' / 'objective.json'
    payload = json.loads(objective.read_text(encoding='utf-8'))
    payload['applicability'] = {'backend': ['CPU']}
    objective.write_text(json.dumps(payload), encoding='utf-8')

    with pytest.raises(ContractError, match='does not apply to target'):
        SessionStore(tmp_path).create(
            source_lock,
            target,
            profile,
            objective_lock_paths=(objective,),
        )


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
    recovery = RecoveryObligation(
        obligation_id='recover-model',
        reason='a model is required',
        required_evidence=('model-v1',),
        capability_contracts=(
            RecoveryCapability(
                capability_id='model.build',
                input_evidence=('ast-v1',),
                output_evidence=('model-v1',),
            ),
        ),
        prohibited_assumptions=('do not infer the model from a symbol name',),
    )
    gap = Gap(
        'gap-1',
        'missing',
        'blocking',
        'missing model',
        recovery_obligations=(recovery,),
    )
    assert claim.to_dict()['authority'] == 'observed'
    assert gap.to_dict()['severity'] == 'blocking'
    assert Gap.from_dict(gap.to_dict()) == gap
    assert 'recovery_capabilities' not in gap.to_dict()
    with pytest.raises(ContractError, match='required_evidence'):
        RecoveryObligation(
            obligation_id='invalid-recovery',
            reason='missing evidence shape',
            required_evidence=(),
            prohibited_assumptions=('do not guess',),
        )
    binding = ObjectiveBinding(
        objective_id='objective',
        version='1',
        path='objective.json',
        sha256='a' * 64,
        artifact_id='artifact-objective',
        artifact_sha256='b' * 64,
    )
    policy = SessionPolicy((binding,), ('target.cu',))
    assert policy.read_only is True


def test_empty_registry_reports_recoverable_block_without_throwing():
    result = CapabilityRegistry().invoke('semantic.lower')
    assert result.status == 'blocked'
    assert result.retryable is False
    assert result.diagnostics[0]['code'] == 'capability-not-registered'


def test_artifact_store_is_content_addressed_and_immutable(tmp_path):
    store = ArtifactStore(tmp_path)
    ref = store.put_json(
        'ast',
        'ast-v1',
        {'nodes': [1, 2]},
        tool_id='fixture',
        tool_version='1',
        environment_fingerprint='env',
        parameters={'entry': 'Kernel', 'flags': ['-x', 'cuda']},
    )
    assert store.ref(ref.artifact_id) == ref
    assert store.load(ref.artifact_id)['payload'] == {'nodes': [1, 2]}
    payload = (
        tmp_path
        / '.workspace'
        / 'artifacts'
        / 'ast'
        / ref.artifact_id
        / 'payload.json'
    )
    payload.write_text('{"nodes": [9]}\n', encoding='utf-8')
    with pytest.raises(ArtifactIntegrityError, match='hash mismatch'):
        store.load(ref.artifact_id)


def test_session_append_updates_graph_and_audit(tmp_path):
    source_lock, target, profile = _config(tmp_path)
    source = tmp_path / '.workspace' / 'paddle' / 'paddle' / 'kernel.cu'
    source.write_text(
        'PD_REGISTER_KERNEL(fixture, GPU, ALL_LAYOUT, Kernel, float) {}\n',
        encoding='utf-8',
    )
    record = SessionStore(tmp_path).create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    artifacts = ArtifactStore(tmp_path)
    ref = artifacts.put_json(
        'ast',
        'ast-v1',
        {'source': 'paddle/kernel.cu'},
        tool_id='fixture',
        tool_version='1',
        environment_fingerprint='env',
    )
    result = CapabilityResult(
        capability_id='ast.build',
        status='incomplete',
        artifacts=(ref,),
        claims=(
            Claim(
                'claim-entry',
                'entry',
                'observed',
                'entry found',
                evidence=(ref.artifact_id,),
            ),
        ),
        gaps=(Gap('gap-parser', 'parser', 'blocking', 'parser incomplete'),),
    )
    store = SessionStore(tmp_path)
    updated = store.append_result(record.session_id, result)
    assert updated.artifact_heads == (ref.artifact_id,)
    assert updated.claim_ids == ('claim-entry',)
    assert updated.gap_ids == ('gap-parser',)
    audit = store.audit(record.session_id)
    assert audit['status'] == 'ok'
    assert store.snapshot(record.session_id)['audit']['status'] == 'ok'


def test_scope_expansion_requires_source_and_stays_inside_root(tmp_path):
    source_lock, target, profile = _config(tmp_path)
    source = tmp_path / '.workspace' / 'paddle' / 'paddle' / 'kernel.cu'
    shared = tmp_path / '.workspace' / 'paddle' / 'paddle' / 'shared.cuh'
    source.write_text(
        'PD_REGISTER_KERNEL(fixture, GPU, ALL_LAYOUT, Kernel, float) {}\n',
        encoding='utf-8',
    )
    shared.write_text('shared\n', encoding='utf-8')
    store = SessionStore(tmp_path)
    record = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    runtime = ExplorerRuntime(tmp_path, store=store)
    blocked = runtime.execute(
        ExecutionRequest(
            session_id=record.session_id,
            capability_id='scope.expand',
            parameters={
                'path': '.workspace/paddle/paddle/shared.cuh',
                'reason': 'need helper',
            },
        )
    )
    assert blocked.status == 'blocked'
    expanded = runtime.execute(
        ExecutionRequest(
            session_id=record.session_id,
            capability_id='scope.expand',
            parameters={
                'path': '.workspace/paddle/paddle/shared.cuh',
                'reason': 'need shared helper',
                'source_event': record.event_ids[0],
            },
        )
    ).session
    assert expanded is not None
    assert '.workspace/paddle/paddle/shared.cuh' in expanded.scope_paths
    outside = tmp_path / 'other.cuh'
    outside.write_text('outside\n', encoding='utf-8')
    rejected = runtime.execute(
        ExecutionRequest(
            session_id=record.session_id,
            capability_id='scope.expand',
            parameters={
                'path': 'other.cuh',
                'reason': 'invalid boundary',
                'source_event': record.event_ids[0],
            },
        )
    )
    assert rejected.status == 'blocked'


def test_audit_freezes_session_when_claim_is_tampered(tmp_path):
    source_lock, target, profile = _config(tmp_path)
    source = tmp_path / '.workspace' / 'paddle' / 'paddle' / 'kernel.cu'
    source.write_text(
        'PD_REGISTER_KERNEL(fixture, GPU, ALL_LAYOUT, Kernel, float) {}\n',
        encoding='utf-8',
    )
    store = SessionStore(tmp_path)
    record = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    result = CapabilityResult(
        capability_id='probe',
        status='ok',
        claims=(Claim('claim-1', 'entry', 'observed', 'valid'),),
    )
    store.append_result(record.session_id, result)
    graph_path = (
        tmp_path / '.workspace' / 'sessions' / record.session_id / 'graph.json'
    )
    graph = json.loads(graph_path.read_text(encoding='utf-8'))
    graph['session']['event_ids'] = []
    graph_path.write_text(json.dumps(graph), encoding='utf-8')
    audit = store.audit(record.session_id)
    assert audit['status'] == 'integrity_error'
    assert store.load(record.session_id).status == 'FROZEN'


def test_session_finalize_accepts_unknown_acceptance_result(tmp_path):
    source_lock, target, profile = _config(tmp_path)
    store = SessionStore(tmp_path)
    record = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    acceptance = store.artifacts.put_json(
        'acceptance',
        'acceptance-gate-v1',
        {
            'result': 'UNKNOWN',
            'objective_ids': ['boundary-safety-v1'],
            'blockers': [{'code': 'missing', 'message': 'evidence missing'}],
        },
        tool_id='fixture.acceptance',
        tool_version='1',
        environment_fingerprint=record.identity.environment_id,
    )
    result = CapabilityResult(
        capability_id='analysis.acceptance',
        status='incomplete',
        artifacts=(acceptance,),
        claims=(
            Claim('acceptance-claim', 'acceptance', 'observed', 'unknown'),
        ),
        gaps=(
            Gap('acceptance-gap', 'missing', 'blocking', 'evidence missing'),
        ),
    )
    store.append_result(record.session_id, result)
    finalized = store.finalize(record.session_id, acceptance.artifact_id)
    assert finalized.status == 'FINALIZED'
    assert store.audit(record.session_id)['status'] == 'ok'


@pytest.mark.parametrize('result_value', ['BUG', 'CLEAN_REJECT'])
def test_session_finalize_accepts_deterministic_acceptance_results(
    tmp_path, result_value
):
    source_lock, target, profile = _config(tmp_path)
    store = SessionStore(tmp_path)
    record = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    acceptance = store.artifacts.put_json(
        'acceptance',
        'acceptance-gate-v1',
        {
            'result': result_value,
            'objective_ids': ['boundary-safety-v1'],
            'blockers': [],
        },
        tool_id='fixture.acceptance',
        tool_version='1',
        environment_fingerprint=record.identity.environment_id,
    )
    result = CapabilityResult(
        capability_id='analysis.acceptance',
        status='ok',
        artifacts=(acceptance,),
    )
    store.append_result(record.session_id, result)
    finalized = store.finalize(record.session_id, acceptance.artifact_id)
    assert finalized.status == 'FINALIZED'
    assert store.audit(record.session_id)['status'] == 'ok'
