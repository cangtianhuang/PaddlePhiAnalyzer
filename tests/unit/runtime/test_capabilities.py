import json
import subprocess
from pathlib import Path

from jsonschema import Draft202012Validator

from paddle_phi_analyzer.runtime.adapter_support import gap
from paddle_phi_analyzer.runtime.capabilities import (
    CapabilityDescriptor,
    CapabilityInputSpec,
    CapabilityOutputSpec,
    CapabilityParameterSpec,
    CapabilityRegistry,
)
from paddle_phi_analyzer.runtime.capability_api import CapabilityContext
from paddle_phi_analyzer.runtime.capability_contracts import (
    AdapterResult,
    CapabilityResult,
)
from paddle_phi_analyzer.runtime.execution import (
    ArtifactBinding,
    ExecutionRequest,
    ExplorerRuntime,
)
from paddle_phi_analyzer.runtime.frontend_adapters import _normalize_ast_paths
from paddle_phi_analyzer.runtime.session_store import SessionStore


def test_ast_draft_paths_are_portable_without_rewriting_literals(tmp_path):
    source = tmp_path / '.workspace/paddle/paddle/kernel.cu'
    payload = {
        'source': str(source),
        'command': ['/opt/llvm/bin/clang++', str(source)],
        'root': {
            'value': '/tmp/user-source-literal',
            'location': {'file': str(source), 'line': 7},
        },
    }

    normalized = _normalize_ast_paths(payload, tmp_path)

    assert normalized['source'] == '.workspace/paddle/paddle/kernel.cu'
    assert normalized['command'][0].startswith('external/')
    assert normalized['command'][1] == '.workspace/paddle/paddle/kernel.cu'
    assert normalized['root']['location']['file'] == (
        '.workspace/paddle/paddle/kernel.cu'
    )
    assert normalized['root']['value'] == '/tmp/user-source-literal'


def test_gap_identity_keeps_same_message_sources_distinct():
    first = gap(
        capability_id='analysis.boundary-contracts',
        code='dependency-node-unknown',
        statement='依赖节点仍包含未决契约。',
        identity='source-gap-a',
        evidence=('contracts-artifact', 'semantic-artifact'),
    )
    second = gap(
        capability_id='analysis.boundary-contracts',
        code='dependency-node-unknown',
        statement='依赖节点仍包含未决契约。',
        identity='source-gap-b',
        evidence=('contracts-artifact', 'semantic-artifact'),
    )

    assert first.gap_id != second.gap_id
    assert 'upstream_identity' not in first.to_dict()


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


def _bindings(payload):
    inputs = []
    parameters = dict(payload)
    for name in list(parameters):
        value = parameters[name]
        if name.endswith('_artifact') or name.endswith('_artifacts'):
            if isinstance(value, str) and value:
                inputs.append(ArtifactBinding(name, (value,)))
                parameters.pop(name)
            elif (
                isinstance(value, list)
                and value
                and all(isinstance(item, str) and item for item in value)
            ):
                inputs.append(ArtifactBinding(name, tuple(value)))
                parameters.pop(name)
    return tuple(inputs), parameters


def _execute(
    store,
    session_id,
    capability_id,
    payload=None,
    *,
    registry=None,
    **kwargs,
):
    payload = {} if payload is None else dict(payload)
    inputs, parameters = _bindings(payload)
    return ExplorerRuntime(
        store.project_root,
        store=store,
        registry=registry,
    ).execute(
        ExecutionRequest(
            session_id=session_id,
            capability_id=capability_id,
            inputs=inputs,
            parameters=parameters,
            **kwargs,
        )
    )


def test_runtime_catalog_blocks_unregistered_capability(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    runtime = ExplorerRuntime(tmp_path, store=store)
    ids = {item.capability_id for item in runtime.catalog()}
    assert {
        'frontend.inventory',
        'frontend.kernel-discover',
        'frontend.ast-build',
        'analysis.boundary-contracts',
        'analysis.symbolic-paths',
        'analysis.proof',
        'report.analysis',
        'analysis.acceptance',
        'modeling.semantic-lower',
        'modeling.function-model',
        'evidence.inspect',
        'evidence.external-contract',
        'evidence.external-contract-review',
    } <= ids
    receipt = runtime.execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='semantic.lower',
        )
    )
    assert receipt.status == 'blocked'
    assert receipt.retryable is False
    assert receipt.diagnostics[0]['code'] == 'capability-not-registered'


def test_function_model_runtime_builds_generic_model_and_closure(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    ast_ref = store.artifacts.put_json(
        'ast',
        'generic-ast-manifest-v1',
        {
            'ast': {
                'source': 'ordinary.cc',
                'command': ['clang++', '-std=c++17', 'ordinary.cc'],
                'root': {
                    'kind': 'TranslationUnitDecl',
                    'children': [
                        {
                            'kind': 'FunctionDecl',
                            'name': 'entry',
                            'type_name': 'float (float)',
                            'location': {
                                'file': 'ordinary.cc',
                                'line': 1,
                                'column': 1,
                            },
                            'children': [
                                {
                                    'kind': 'ParmVarDecl',
                                    'name': 'value',
                                    'type_name': 'float',
                                    'location': {
                                        'file': 'ordinary.cc',
                                        'line': 1,
                                        'column': 15,
                                    },
                                },
                                {
                                    'kind': 'CompoundStmt',
                                    'children': [],
                                },
                            ],
                        }
                    ],
                },
            }
        },
        tool_id='fixture.ast',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    receipt = ExplorerRuntime(tmp_path, store=store).execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='modeling.function-model',
            inputs=(ArtifactBinding('ast_artifact', (ast_ref.artifact_id,)),),
            parameters={
                'entry': 'entry',
                'entry_type': 'float (float)',
                'target_dtype': 'float',
                'backend': 'cpu',
            },
        )
    )

    assert receipt.status == 'ok', receipt.result.diagnostics
    assert receipt.result.status == 'ok'
    assert [item.kind for item in receipt.result.artifacts] == [
        'function-model',
        'dependency-closure',
    ]
    model_ref, closure_ref = receipt.result.artifacts
    assert model_ref.inputs == (ast_ref.artifact_id,)
    assert closure_ref.inputs == (model_ref.artifact_id,)
    model = store.artifacts.load(model_ref.artifact_id)['payload']
    closure = store.artifacts.load(closure_ref.artifact_id)['payload']
    assert model['target']['qualified_name'] == 'entry'
    assert model['status'] == 'observed'
    assert closure['root_target'] == 'entry'
    assert closure['status'] == 'observed'
    assert closure['completeness']['complete'] is True
    assert store.audit(session.session_id)['status'] == 'ok'


def test_descriptor_exposes_versioned_contract_projection():
    descriptor = CapabilityDescriptor(
        capability_id='probe.contract',
        version='2',
        description='contract fixture',
        inputs=(CapabilityInputSpec('source', ('source',), ('source-v1',)),),
        outputs=(CapabilityOutputSpec('derived', ('derived-v1',)),),
        acceptance_obligations=('objective-v1',),
    )
    projected = descriptor.to_dict()
    assert projected['contract_version'] == 1
    assert projected['inputs'][0]['name'] == 'source'
    assert projected['outputs'][0]['schemas'] == ['derived-v1']
    assert projected['acceptance_obligations'] == ['objective-v1']


def test_descriptor_declares_typed_parameter_defaults_and_bounds():
    descriptor = CapabilityDescriptor(
        capability_id='probe.parameters',
        version='1',
        description='parameter contract fixture',
        parameter_specs=(
            CapabilityParameterSpec('path', 'string'),
            CapabilityParameterSpec(
                'max_bytes', 'integer', required=False, default=1024, minimum=1
            ),
        ),
    )

    assert descriptor.to_dict()['parameters'][1] == {
        'name': 'max_bytes',
        'type': 'integer',
        'required': False,
        'default': 1024,
        'minimum': 1,
    }
    normalized, result = CapabilityRegistry._normalize_parameters(
        descriptor, {'path': 'fixture.cu', 'max_bytes': 0}
    )
    assert result.status == 'blocked'
    assert result.diagnostics[0]['code'] == 'capability-parameter-range'


def test_external_contract_is_explicit_and_preserves_unknown_effects(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    runtime = ExplorerRuntime(tmp_path, store=store)
    parameters = {
        'contract_kind': 'public-api',
        'subject': 'library::lookup',
        'version': 'paddle-7b507744',
        'source': {'type': 'public-api', 'reference': 'docs/api/lookup.md'},
        'applicability': {'target': 'load-gpu-float', 'dtype': 'float'},
        'facts': {'return_type': 'DenseTensor *', 'throws': False},
        'effects': {'memory': 'read-only', 'synchronization': 'unknown'},
        'missing_effects': ['synchronization-order'],
    }
    receipt = runtime.execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='evidence.external-contract',
            parameters=parameters,
        )
    )

    assert receipt.status == 'incomplete'
    ref = receipt.result.artifacts[0]
    assert ref.kind == 'external-contract'
    assert ref.inputs == ()
    payload = store.artifacts.load(ref.artifact_id)['payload']
    assert payload['provenance'] == 'external'
    assert payload['status'] == 'unknown'
    assert receipt.result.claims[0].authority == 'agent_assertion'
    assert receipt.result.gaps[0].code == 'external-contract-effects-missing'
    assert store.audit(session.session_id)['status'] == 'ok'


def test_external_contract_without_missing_effects_remains_untrusted(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    runtime = ExplorerRuntime(tmp_path, store=store)
    receipt = runtime.execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='evidence.external-contract',
            parameters={
                'contract_kind': 'header-summary',
                'subject': 'library::lookup',
                'version': 'v1',
                'source': {'type': 'header', 'reference': 'include/api.h'},
                'applicability': {'target': 'load-gpu-float'},
                'facts': {'return_type': 'void'},
                'effects': {'memory': 'read-only'},
                'missing_effects': [],
            },
        )
    )

    assert receipt.status == 'incomplete'
    assert (
        receipt.result.gaps[0].code == 'external-contract-authority-untrusted'
    )
    assert receipt.result.artifacts


def test_external_contract_review_promotes_complete_evidence(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    contract_ref = store.artifacts.put_json(
        'external-contract',
        'external-contract-v1',
        {
            'schema_version': 1,
            'kind': 'external-contract',
            'provenance': 'external',
            'status': 'unknown',
            'contract_kind': 'header-summary',
            'subject': 'library::lookup',
            'version': 'v1',
            'source': {'type': 'header', 'reference': 'include/api.h'},
            'applicability': {'target': 'load-gpu-float', 'dtype': 'float'},
            'facts': {'return_type': 'void'},
            'effects': {'memory': 'read-only'},
            'missing_effects': [],
        },
        tool_id='fixture.contract',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    receipt = ExplorerRuntime(tmp_path, store=store).execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='evidence.external-contract-review',
            inputs=(
                ArtifactBinding(
                    'contract_artifact', (contract_ref.artifact_id,)
                ),
            ),
        )
    )

    assert receipt.status == 'incomplete'
    review_ref = receipt.result.artifacts[0]
    review = store.artifacts.load(review_ref.artifact_id)['payload']
    assert review['status'] == 'unknown'
    assert receipt.result.claims[0].authority == 'derived'
    assert any(
        item.code == 'external-contract-review-incomplete'
        for item in receipt.result.gaps
    )


def test_external_contract_review_does_not_promote_missing_effects(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    missing_effects = [
        'memory-effects',
        'synchronization-effects',
        'exception-effects',
    ]
    contract_ref = store.artifacts.put_json(
        'external-contract',
        'external-contract-v1',
        {
            'schema_version': 1,
            'kind': 'external-contract',
            'provenance': 'external',
            'status': 'observed',
            'extraction_mode': 'deterministic',
            'contract_kind': 'header-summary',
            'subject': 'library::lookup',
            'version': 'v1',
            'source': {'type': 'header', 'reference': 'include/api.h'},
            'applicability': {'target': 'load-gpu-float', 'dtype': 'float'},
            'facts': {'signature': 'void (int)', 'return_type': 'void'},
            'effects': {'body_present': True, 'direct_calls': []},
            'missing_effects': missing_effects,
        },
        tool_id='fixture.contract',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    receipt = ExplorerRuntime(tmp_path, store=store).execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='evidence.external-contract-review',
            inputs=(
                ArtifactBinding(
                    'contract_artifact', (contract_ref.artifact_id,)
                ),
            ),
        )
    )

    assert receipt.status == 'incomplete'
    review = store.artifacts.load(receipt.result.artifacts[0].artifact_id)[
        'payload'
    ]
    assert review['status'] != 'derived'
    assert review['missing_effects'] == missing_effects
    assert not (
        review['authority'] == 'derived'
        and review['status'] == 'derived'
        and not review['missing_effects']
    )
    assert any(
        item.code == 'external-contract-review-incomplete'
        for item in receipt.result.gaps
    )


def test_external_contract_deterministic_mode_extracts_ast_facts(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    ast_ref = store.artifacts.put_json(
        'ast',
        'generic-ast-manifest-v1',
        {
            'ast': {
                'source': str(tmp_path / 'api.h'),
                'command': ['clang++', '-x', 'c++', 'api.h'],
                'root': {
                    'kind': 'TranslationUnitDecl',
                    'children': [
                        {
                            'kind': 'FunctionDecl',
                            'name': 'lookup',
                            'type_name': 'void (int)',
                            'children': [
                                {
                                    'kind': 'ParmVarDecl',
                                    'name': 'value',
                                    'type_name': 'int',
                                }
                            ],
                        }
                    ],
                },
            }
        },
        tool_id='fixture.ast',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    receipt = ExplorerRuntime(tmp_path, store=store).execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='evidence.external-contract',
            inputs=(
                ArtifactBinding('source_artifact', (ast_ref.artifact_id,)),
            ),
            parameters={
                'extraction_mode': 'deterministic',
                'contract_kind': 'header-summary',
                'subject': 'lookup',
                'version': 'v1',
                'source': {'type': 'header', 'reference': 'api.h'},
                'applicability': {'target': 'load-gpu-float'},
            },
        )
    )

    assert receipt.status == 'incomplete'
    payload = store.artifacts.load(receipt.result.artifacts[0].artifact_id)[
        'payload'
    ]
    assert payload['facts']['signature'] == 'void (int)'
    assert payload['source']['artifact_id'] == ast_ref.artifact_id
    assert payload['status'] == 'unknown'
    assert payload['missing_effects'] == [
        'memory-effects',
        'synchronization-effects',
        'exception-effects',
    ]
    assert receipt.result.claims[0].authority == 'observed'
    assert any(
        item.code == 'external-contract-effects-missing'
        for item in receipt.result.gaps
    )
    assert not any(
        item.code == 'external-contract-authority-untrusted'
        for item in receipt.result.gaps
    )


def test_registry_rejects_declared_output_schema_mismatch(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    wrong = store.artifacts.put_json(
        'derived',
        'wrong-v1',
        {'value': 1},
        tool_id='fixture.wrong',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    registry = CapabilityRegistry(register_builtins=False)
    registry.register(
        CapabilityDescriptor(
            capability_id='probe.schema',
            version='1',
            description='schema fixture',
            outputs=(CapabilityOutputSpec('derived', ('derived-v1',)),),
        ),
        lambda _: CapabilityResult(
            capability_id='probe.schema', status='ok', artifacts=(wrong,)
        ),
    )
    result = _execute(
        store,
        session.session_id,
        'probe.schema',
        registry=registry,
    )
    assert result.status == 'blocked'
    assert result.diagnostics[0]['code'] == 'capability-output-schema'


def test_registry_enforces_session_effect_policy_before_handler(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    registry = CapabilityRegistry(register_builtins=False)
    called = []

    def forbidden_handler(_: CapabilityContext) -> CapabilityResult:
        called.append(True)
        return CapabilityResult(capability_id='probe.compile', status='ok')

    registry.register(
        CapabilityDescriptor(
            capability_id='probe.compile',
            version='1',
            description='fixture capability with forbidden compile effect',
            effects=('compile',),
        ),
        forbidden_handler,
    )
    result = _execute(
        store,
        session.session_id,
        'probe.compile',
        registry=registry,
    )
    assert result.status == 'blocked'
    assert result.diagnostics[0]['code'] == 'policy-effect-forbidden'
    assert called == []


def test_registry_rejects_invocation_after_session_finalization(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    acceptance = store.artifacts.put_json(
        'acceptance',
        'acceptance-gate-v1',
        {'result': 'UNKNOWN'},
        tool_id='fixture.acceptance',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    store.append_result(
        session.session_id,
        CapabilityResult(
            capability_id='analysis.acceptance',
            status='incomplete',
            artifacts=(acceptance,),
        ),
    )
    finalized = store.finalize(session.session_id, acceptance.artifact_id)
    registry = CapabilityRegistry(register_builtins=False)
    called = []

    def handler(_: CapabilityContext) -> CapabilityResult:
        called.append(True)
        return CapabilityResult(capability_id='probe.closed', status='ok')

    registry.register(
        CapabilityDescriptor(
            capability_id='probe.closed',
            version='1',
            description='fixture capability that must not run after finalize',
        ),
        handler,
    )
    result = _execute(
        store,
        finalized.session_id,
        'probe.closed',
        registry=registry,
    )
    assert result.status == 'blocked'
    assert result.diagnostics[0]['code'] == 'session-not-open'
    assert called == []


def test_registry_rejects_undeclared_output_artifact_kind(tmp_path):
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
            'unexpected',
            'unexpected-v1',
            {'value': True},
            tool_id='probe.output',
            tool_version='1',
            environment_fingerprint=context.session.identity.environment_id,
        )
        return AdapterResult(capability_id='probe.output', status='ok')

    registry.register(
        CapabilityDescriptor(
            capability_id='probe.output',
            version='1',
            description='fixture capability with an undeclared output',
            produces=('declared',),
        ),
        handler,
    )
    result = _execute(
        store,
        session.session_id,
        'probe.output',
        registry=registry,
    )
    assert result.status == 'recoverable'
    assert result.retryable is False
    assert result.diagnostics[0]['code'] == 'capability-contract-invalid'


def test_registry_rejects_undeclared_input_artifact_kind(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    input_ref = store.artifacts.put_json(
        'unexpected',
        'unexpected-v1',
        {'value': True},
        tool_id='probe.input',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    registry = CapabilityRegistry(register_builtins=False)
    called = []

    def handler(_: CapabilityContext) -> CapabilityResult:
        called.append(True)
        return CapabilityResult(capability_id='probe.input-check', status='ok')

    registry.register(
        CapabilityDescriptor(
            capability_id='probe.input-check',
            version='1',
            description='fixture capability with a narrow input contract',
            inputs=(CapabilityInputSpec('input_artifact', ('declared',)),),
        ),
        handler,
    )
    result = _execute(
        store,
        session.session_id,
        'probe.input-check',
        {'input_artifact': input_ref.artifact_id},
        registry=registry,
    )
    assert result.status == 'blocked'
    assert result.diagnostics[0]['code'] == 'capability-input-kind'
    assert called == []


def test_inventory_capability_writes_artifact_and_session_graph(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    result = _execute(
        store,
        session.session_id,
        'frontend.inventory',
        {'path': '.workspace/paddle/paddle/kernel.cu'},
    )
    assert result.status == 'ok'
    assert result.committed is True
    assert len(result.result.artifacts) == 1
    assert result.result.artifacts[0].kind == 'inventory'
    updated = store.load(session.session_id)
    assert updated.artifact_heads == (result.result.artifacts[0].artifact_id,)
    assert updated.claim_ids
    assert store.audit(session.session_id)['status'] == 'ok'


def test_inventory_requires_explicit_path_instead_of_using_scope_head(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )

    receipt = ExplorerRuntime(tmp_path, store=store).execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='frontend.inventory',
        )
    )

    assert receipt.status == 'blocked'
    assert receipt.diagnostics[0]['code'] == 'capability-parameter-required'


def test_kernel_discovery_consumes_inventory_lineage(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    inventory = _execute(
        store,
        session.session_id,
        'frontend.inventory',
        {'path': '.workspace/paddle/paddle/kernel.cu'},
    )
    discovery = _execute(
        store,
        session.session_id,
        'frontend.kernel-discover',
        {'inventory_artifact': inventory.result.artifacts[0].artifact_id},
    )
    assert discovery.status == 'ok'
    assert discovery.result.artifacts[0].inputs == (
        inventory.result.artifacts[0].artifact_id,
    )
    updated = store.load(session.session_id)
    assert updated.artifact_heads == (
        discovery.result.artifacts[0].artifact_id,
    )
    assert store.audit(session.session_id)['status'] == 'ok'


def test_changed_inventory_source_becomes_integrity_error_and_freezes(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    inventory = _execute(
        store,
        session.session_id,
        'frontend.inventory',
        {'path': '.workspace/paddle/paddle/kernel.cu'},
    )
    (tmp_path / '.workspace' / 'paddle' / 'paddle' / 'kernel.cu').write_text(
        'void Kernel() { changed(); }\n', encoding='utf-8'
    )
    result = _execute(
        store,
        session.session_id,
        'frontend.kernel-discover',
        {'inventory_artifact': inventory.result.artifacts[0].artifact_id},
    )
    assert result.status == 'integrity_error'
    updated = store.load(session.session_id)
    assert updated.status == 'FROZEN'


def test_semantic_lower_consumes_ast_artifact_and_keeps_gaps(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    ast_payload = {
        'ast': {
            'source': str(
                tmp_path / '.workspace' / 'paddle' / 'paddle' / 'kernel.cu'
            ),
            'command': ['clang++', '-x', 'cuda', 'kernel.cu'],
            'root': {
                'kind': 'TranslationUnitDecl',
                'children': [
                    {
                        'kind': 'FunctionDecl',
                        'name': 'Kernel',
                        'type_name': 'void ()',
                        'children': [{'kind': 'CompoundStmt', 'children': []}],
                    }
                ],
            },
        }
    }
    ast_ref = store.artifacts.put_json(
        'ast',
        'generic-ast-manifest-v1',
        ast_payload,
        tool_id='fixture.ast',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    result = _execute(
        store,
        session.session_id,
        'modeling.semantic-lower',
        {'ast_artifact': ast_ref.artifact_id, 'entry': 'Kernel'},
    )
    assert result.capability_id == 'modeling.semantic-lower'
    assert result.result.artifacts[0].kind == 'semantic-model'
    assert result.result.artifacts[0].inputs == (ast_ref.artifact_id,)
    assert result.status in {'ok', 'incomplete'}
    assert store.audit(session.session_id)['status'] == 'ok'


def test_semantic_lower_binds_contract_artifacts_without_promoting_manual_facts(
    tmp_path,
):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    ast_ref = store.artifacts.put_json(
        'ast',
        'generic-ast-manifest-v1',
        {
            'ast': {
                'source': str(tmp_path / 'kernel.cu'),
                'command': ['clang++', '-x', 'cuda', 'kernel.cu'],
                'root': {
                    'kind': 'TranslationUnitDecl',
                    'children': [
                        {
                            'kind': 'FunctionDecl',
                            'name': 'Kernel',
                            'type_name': 'void ()',
                            'children': [
                                {
                                    'kind': 'CompoundStmt',
                                    'children': [
                                        {
                                            'kind': 'CallExpr',
                                            'children': [
                                                {
                                                    'kind': 'DeclRefExpr',
                                                    'referenced_name': 'library::lookup',
                                                }
                                            ],
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                },
            }
        },
        tool_id='fixture.ast',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    contract_ref = store.artifacts.put_json(
        'external-contract',
        'external-contract-v1',
        {
            'schema_version': 1,
            'kind': 'external-contract',
            'provenance': 'external',
            'status': 'unknown',
            'contract_kind': 'manual-fact',
            'subject': 'library::lookup',
            'version': 'v1',
            'source': {'type': 'manual', 'reference': 'fixture'},
            'applicability': {'target': 'Kernel'},
            'facts': {'return_type': 'void'},
            'effects': {'memory': 'unknown'},
            'missing_effects': [],
        },
        tool_id='fixture.contract',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    result = _execute(
        store,
        session.session_id,
        'modeling.semantic-lower',
        {
            'entry': 'Kernel',
            'ast_artifact': ast_ref.artifact_id,
            'contract_artifacts': [contract_ref.artifact_id],
        },
    )

    assert result.status == 'incomplete'
    semantic = store.artifacts.load(result.result.artifacts[0].artifact_id)[
        'payload'
    ]
    dependency = semantic['kernel_model']['dependencies'][0]
    assert dependency['target'] == 'library::lookup'
    assert dependency['contract_status'] == 'unknown'
    assert dependency['contract_evidence_ids'] == [contract_ref.artifact_id]


def test_boundary_contracts_consumes_semantic_artifact_and_preserves_gaps(
    tmp_path,
):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    semantic = store.artifacts.put_json(
        'semantic-model',
        'generic-kernel-semantic-model-v1',
        {
            'analysis_format': 'generic-kernel-semantic-model-v1',
            'kernel_model': {
                'coverage': {'complete': True},
                'gaps': [],
                'inputs': [
                    {
                        'name': 'tensor',
                        'type': 'tensor',
                        'role': 'tensor',
                        'location': None,
                    }
                ],
                'observations': {
                    'shape_queries': [],
                    'byte_offset_calls': [],
                    'dtype': {'status': 'unknown', 'reason': 'not bound'},
                },
                'dependencies': [],
                'conditions': [],
                'memory_operations': [],
                'launches': [],
            },
        },
        tool_id='fixture.semantic-model',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    result = _execute(
        store,
        session.session_id,
        'analysis.boundary-contracts',
        {'semantic_artifact': semantic.artifact_id},
    )
    assert result.status == 'incomplete'
    output = store.artifacts.load(result.result.artifacts[0].artifact_id)[
        'payload'
    ]
    assert output['semantic']['artifact_id'] == semantic.artifact_id
    assert output['semantic']['sha256'] == semantic.content_sha256
    assert any(
        item['code'] == 'dtype-observation-unknown' for item in output['gaps']
    )
    assert store.audit(session.session_id)['status'] == 'ok'


def test_boundary_contracts_keep_same_class_unknown_sites_distinct(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    unknown_cast = {
        'kind': 'ImplicitCastExpr',
        'cast_kind': 'IntegralCast',
        'source_type': 'int',
        'target_type': 'unsigned long long',
        'location': {'path': 'kernel.cu', 'line': 10, 'column': 1},
    }
    unknown_call = {
        'target': 'helper',
        'resolved': False,
        'contract_status': 'unknown',
        'location': {'path': 'kernel.cu', 'line': 12, 'column': 3},
    }
    semantic = store.artifacts.put_json(
        'semantic-model',
        'generic-kernel-semantic-model-v1',
        {
            'analysis_format': 'generic-kernel-semantic-model-v1',
            'facts': {'cast_count': 2, 'casts': [unknown_cast, unknown_cast]},
            'kernel_model': {
                'coverage': {'complete': True},
                'gaps': [],
                'inputs': [
                    {
                        'name': 'tensor',
                        'type': 'tensor',
                        'role': 'tensor',
                        'location': None,
                    }
                ],
                'observations': {
                    'shape_queries': [],
                    'byte_offset_calls': [],
                    'dtype': {'status': 'observed', 'value': 'float'},
                },
                'dependencies': [unknown_call, unknown_call],
                'conditions': [],
                'memory_operations': [],
                'launches': [],
            },
        },
        tool_id='fixture.semantic-model',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    result = _execute(
        store,
        session.session_id,
        'analysis.boundary-contracts',
        {'semantic_artifact': semantic.artifact_id},
    )

    assert result.status == 'incomplete'
    assert result.committed is True
    assert result.result is not None
    graph_ids = [item.gap_id for item in result.result.gaps]
    output = store.artifacts.load(result.result.artifacts[0].artifact_id)[
        'payload'
    ]
    payload_ids = [item['gap_id'] for item in output['gaps']]
    assert graph_ids
    assert len(graph_ids) == len(set(graph_ids))
    assert payload_ids
    assert len(payload_ids) == len(set(payload_ids))
    assert store.audit(session.session_id)['status'] == 'ok'


def test_symbolic_paths_bind_semantic_and_contract_artifacts(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    semantic = store.artifacts.put_json(
        'semantic-model',
        'generic-kernel-semantic-model-v1',
        {
            'analysis_format': 'generic-kernel-semantic-model-v1',
            'kernel_model': {
                'coverage': {'complete': True},
                'gaps': [],
                'inputs': [],
                'observations': {
                    'shape_queries': [],
                    'byte_offset_calls': [],
                    'dtype': {'status': 'observed', 'value': 'float'},
                },
                'dependencies': [],
                'conditions': [
                    {
                        'condition_id': 'constant-branch',
                        'kind': 'if',
                        'expression': {
                            'kind': 'binary',
                            'operator': '>',
                            'left': {'kind': 'integer', 'value': 1},
                            'right': {'kind': 'integer', 'value': 0},
                        },
                        'location': {
                            'path': '.workspace/paddle/paddle/kernel.cu',
                            'line': 1,
                            'column': 1,
                        },
                    }
                ],
                'memory_operations': [],
                'launches': [],
            },
        },
        tool_id='fixture.semantic-model',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    contracts = _execute(
        store,
        session.session_id,
        'analysis.boundary-contracts',
        {'semantic_artifact': semantic.artifact_id},
    )
    assert contracts.status == 'ok'
    paths = _execute(
        store,
        session.session_id,
        'analysis.symbolic-paths',
        {
            'semantic_artifact': semantic.artifact_id,
            'contracts_artifact': contracts.result.artifacts[0].artifact_id,
        },
    )
    assert paths.status == 'ok'
    payload = store.artifacts.load(paths.result.artifacts[0].artifact_id)[
        'payload'
    ]
    assert {item['solver_result'] for item in payload['paths']} == {
        'sat',
        'unsat',
    }
    assert any(
        item['solver_result'] == 'sat' and item['safety'] == 'unknown'
        for item in payload['paths']
    )
    assert payload['semantic']['artifact_id'] == semantic.artifact_id
    assert (
        payload['contracts']['artifact_id']
        == contracts.result.artifacts[0].artifact_id
    )
    assert store.audit(session.session_id)['status'] == 'ok'


def test_proof_consumes_evidence_artifacts_and_preserves_unknown(
    tmp_path,
):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    semantic = store.artifacts.put_json(
        'semantic-model',
        'generic-kernel-semantic-model-v1',
        {
            'analysis_format': 'generic-kernel-semantic-model-v1',
            'coverage': {'complete': True},
            'gaps': [],
            'kernel_model': {
                'coverage': {'complete': True},
                'gaps': [],
                'inputs': [],
                'observations': {
                    'shape_queries': [],
                    'byte_offset_calls': [],
                    'dtype': {'status': 'observed', 'value': 'float'},
                },
                'dependencies': [],
                'conditions': [],
                'memory_operations': [],
                'launches': [],
            },
        },
        tool_id='fixture.semantic-model',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    contracts = _execute(
        store,
        session.session_id,
        'analysis.boundary-contracts',
        {'semantic_artifact': semantic.artifact_id},
    )
    paths = _execute(
        store,
        session.session_id,
        'analysis.symbolic-paths',
        {
            'semantic_artifact': semantic.artifact_id,
            'contracts_artifact': contracts.result.artifacts[0].artifact_id,
        },
    )
    proof = _execute(
        store,
        session.session_id,
        'analysis.proof',
        {
            'semantic_artifact': semantic.artifact_id,
            'contracts_artifact': contracts.result.artifacts[0].artifact_id,
            'paths_artifact': paths.result.artifacts[0].artifact_id,
        },
    )
    assert proof.status == 'ok'
    proof_payload = store.artifacts.load(proof.result.artifacts[0].artifact_id)[
        'payload'
    ]
    assert proof_payload['result'] == 'supported_static'
    assert proof_payload['blockers'] == []
    assert '.proof-inputs.' not in str(proof_payload)
    assert store.audit(session.session_id)['status'] == 'ok'


def test_report_consumes_proof_lineage_without_temp_paths(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    semantic = store.artifacts.put_json(
        'semantic-model',
        'generic-kernel-semantic-model-v1',
        {
            'analysis_format': 'generic-kernel-semantic-model-v1',
            'coverage': {'complete': True},
            'gaps': [],
            'kernel_model': {
                'coverage': {'complete': True},
                'gaps': [],
                'inputs': [],
                'observations': {
                    'shape_queries': [],
                    'byte_offset_calls': [],
                    'dtype': {'status': 'observed', 'value': 'float'},
                },
                'dependencies': [],
                'conditions': [],
                'memory_operations': [],
                'launches': [],
            },
        },
        tool_id='fixture.semantic-model',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    registry = CapabilityRegistry()
    contracts = _execute(
        store,
        session.session_id,
        'analysis.boundary-contracts',
        {'semantic_artifact': semantic.artifact_id},
        registry=registry,
    )
    paths = _execute(
        store,
        session.session_id,
        'analysis.symbolic-paths',
        {
            'semantic_artifact': semantic.artifact_id,
            'contracts_artifact': contracts.result.artifacts[0].artifact_id,
        },
        registry=registry,
    )
    proof = _execute(
        store,
        session.session_id,
        'analysis.proof',
        {
            'semantic_artifact': semantic.artifact_id,
            'contracts_artifact': contracts.result.artifacts[0].artifact_id,
            'paths_artifact': paths.result.artifacts[0].artifact_id,
        },
        registry=registry,
    )
    function_model = store.artifacts.put_json(
        'function-model',
        'function-model-v1',
        {
            'kind': 'function-model',
            'target': {'qualified_name': 'fixture::entry'},
            'status': 'observed',
            'gaps': [],
        },
        tool_id='fixture.function-model',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    dependency_closure = store.artifacts.put_json(
        'dependency-closure',
        'dependency-closure-v1',
        {
            'kind': 'dependency-closure',
            'root_target': 'fixture::entry',
            'status': 'observed',
            'completeness': {'node_count': 1, 'edge_count': 0},
            'gaps': [],
        },
        tool_id='fixture.dependency-closure',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    contract_evidence = store.artifacts.put_json(
        'external-contract-review',
        'external-contract-review-v1',
        {
            'kind': 'external-contract-review',
            'authority': 'derived',
            'status': 'derived',
            'subject': 'fixture::dependency',
            'version': '1',
            'source': {'type': 'review'},
            'applicability': {'target': 'fixture::dependency'},
            'facts': {'signature': 'void()'},
            'effects': {'pure': True},
            'missing_effects': [],
            'contract_artifact': 'fixture-contract',
        },
        tool_id='fixture.contract-review',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    report = _execute(
        store,
        session.session_id,
        'report.analysis',
        {
            'contracts_artifact': contracts.result.artifacts[0].artifact_id,
            'paths_artifact': paths.result.artifacts[0].artifact_id,
            'proof_artifact': proof.result.artifacts[0].artifact_id,
            'function_model_artifacts': [function_model.artifact_id],
            'dependency_closure_artifacts': [dependency_closure.artifact_id],
            'contract_artifacts': [contract_evidence.artifact_id],
        },
        registry=registry,
    )
    assert report.status == 'ok'
    payload = store.artifacts.load(report.result.artifacts[0].artifact_id)[
        'payload'
    ]
    assert payload['report']['result'] == 'supported_static'
    assert payload['report']['summary']['function_model_count'] == 1
    assert payload['report']['summary']['dependency_closure_count'] == 1
    assert payload['report']['summary']['contract_evidence_count'] == 1
    assert payload['report']['obligation_coverage']['total'] == 3
    assert payload['report']['unknown_classification']['status'] == (
        'not_applicable'
    )
    assert payload['report']['evidence_provenance'][0]['artifact_id']
    assert payload['report']['gap_ids'] == []
    assert set(payload['inputs']['function_models'][0]) == {
        'artifact_id',
        'sha256',
    }
    report_ref = store.artifacts.ref(report.result.artifacts[0].artifact_id)
    assert set(
        (
            contracts.result.artifacts[0].artifact_id,
            paths.result.artifacts[0].artifact_id,
            proof.result.artifacts[0].artifact_id,
            function_model.artifact_id,
            dependency_closure.artifact_id,
            contract_evidence.artifact_id,
        )
    ) <= set(report_ref.inputs)
    assert 'supported_static' in payload['markdown']
    assert '.report-inputs.' not in str(payload)
    acceptance = _execute(
        store,
        session.session_id,
        'analysis.acceptance',
        {
            'proof_artifact': proof.result.artifacts[0].artifact_id,
            'report_artifact': report.result.artifacts[0].artifact_id,
        },
        registry=registry,
    )
    assert acceptance.status == 'ok'
    acceptance_payload = store.artifacts.load(
        acceptance.result.artifacts[0].artifact_id
    )['payload']
    assert acceptance_payload['result'] == 'SUPPORTED_STATIC'
    assert acceptance_payload['obligation_coverage']['satisfied'] == 3
    assert acceptance_payload['unknown_classification']['status'] == (
        'not_applicable'
    )
    assert {
        item['artifact_id']
        for item in acceptance_payload['evidence_provenance']
    } >= {
        proof.result.artifacts[0].artifact_id,
        semantic.artifact_id,
        contracts.result.artifacts[0].artifact_id,
        paths.result.artifacts[0].artifact_id,
        report.result.artifacts[0].artifact_id,
    }
    assert acceptance_payload['recovery_recommendations'] == []
    acceptance_schema = json.loads(
        (
            Path(__file__).parents[3]
            / 'schemas/phi-boundary/runtime/acceptance-gate-v1.schema.json'
        ).read_text(encoding='utf-8')
    )
    Draft202012Validator(acceptance_schema).validate(acceptance_payload)
    assert store.audit(session.session_id)['status'] == 'ok'


def test_acceptance_evaluates_proof_and_allows_unknown_result(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    proof = _minimal_proof(store, session, 'unknown')
    result = _execute(
        store,
        session.session_id,
        'analysis.acceptance',
        {'proof_artifact': proof.artifact_id},
    )
    assert result.status == 'incomplete'
    payload = store.artifacts.load(result.result.artifacts[0].artifact_id)[
        'payload'
    ]
    assert payload['result'] == 'UNKNOWN'
    assert payload['objective_ids'] == ['boundary-safety-v1']
    assert payload['blockers'][0]['code'] == 'proof-semantic-incomplete'
    assert payload['unknown_classification']['status'] == 'classified'
    assert 'missing-evidence' in payload['unknown_classification']['categories']
    assert payload['obligation_coverage']['blocked'] == 3
    assert payload['recovery_recommendations'][0]['blocker_code'] == (
        'proof-semantic-incomplete'
    )
    assert store.audit(session.session_id)['status'] == 'ok'

    tampered_payload = store.artifacts.load(proof.artifact_id)['payload']
    semantic_binding = dict(tampered_payload['semantic'])
    semantic_binding['sha256'] = '0' * 64
    tampered_payload['semantic'] = semantic_binding
    tampered_proof = store.artifacts.put_json(
        'proof',
        'proof-v1',
        tampered_payload,
        tool_id='fixture.proof-tampered-binding',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
        inputs=proof.inputs,
    )
    tampered_result = _execute(
        store,
        store.load(session.session_id).session_id,
        'analysis.acceptance',
        {'proof_artifact': tampered_proof.artifact_id},
    )
    assert tampered_result.status == 'integrity_error'
    assert tampered_result.diagnostics[0]['code'] == 'artifact-integrity-error'


def _minimal_proof(store, session, result: str):
    from paddle_phi_analyzer.analysis.evidence_coverage import (
        project_evidence_provenance,
        project_proof_evidence,
    )

    inputs = []
    references = {}
    for kind, schema, field in (
        ('semantic-model', 'generic-kernel-semantic-model-v1', 'semantic'),
        ('boundary-contracts', 'boundary-contracts-v1', 'contracts'),
        ('symbolic-paths', 'symbolic-paths-v1', 'paths'),
    ):
        artifact = store.artifacts.put_json(
            kind,
            schema,
            {'analysis_format': schema},
            tool_id=f'fixture.{field}',
            tool_version='1',
            environment_fingerprint=session.identity.environment_id,
        )
        inputs.append(artifact.artifact_id)
        references[field] = {
            'kind': 'artifact',
            'artifact_id': artifact.artifact_id,
            'sha256': artifact.content_sha256,
        }
    bindings = [item.to_dict() for item in session.policy.objective_bindings]
    objective_ids = [
        item.objective_id for item in session.policy.objective_bindings
    ]
    obligations = [
        {
            'id': f'{binding.objective_id}:{obligation_id}',
            'objective_id': binding.objective_id,
            'obligation_id': obligation_id,
            'rule_id': obligation_id,
            'required_evidence': [],
            'status': 'satisfied' if result != 'unknown' else 'blocked',
            'reason': 'fixture',
            'evidence': [],
        }
        for binding in session.policy.objective_bindings
        for obligation_id in (
            'semantic-complete',
            'boundary-contracts-observed',
            'symbolic-paths-covered',
        )
    ]
    blockers = (
        []
        if result != 'unknown'
        else [
            {
                'code': 'proof-semantic-incomplete',
                'message': 'fixture blocker',
            }
        ]
    )
    projection = project_proof_evidence(
        result=result,
        obligations=obligations,
        blockers=blockers,
        gap_ids=(),
    )
    provenance = project_evidence_provenance(
        (
            ('semantic', references['semantic'], None),
            ('contracts', references['contracts'], None),
            ('paths', references['paths'], None),
        )
    )
    payload = {
        'format': 'proof-v1',
        'eligible': result != 'unknown',
        'result': result,
        'scope': 'objective-contracts',
        'objective_bindings': bindings,
        'objective_ids': objective_ids,
        'obligations': obligations,
        'blockers': blockers,
        **projection,
        'evidence_provenance': provenance,
        'reason': 'fixture',
        'evidence': references,
        **references,
    }
    return store.artifacts.put_json(
        'proof',
        'proof-v1',
        payload,
        tool_id=f'fixture.proof.{result}',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
        inputs=tuple(
            [
                *inputs,
                *(
                    item.artifact_id
                    for item in session.policy.objective_bindings
                ),
            ]
        ),
    )


def test_evidence_conflict_reconciliation_and_acceptance(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    left = store.artifacts.put_json(
        'evidence-left',
        'evidence-v1',
        {'value': 'left'},
        tool_id='fixture.left',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    right = store.artifacts.put_json(
        'evidence-right',
        'evidence-v1',
        {'value': 'right'},
        tool_id='fixture.right',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    runtime = ExplorerRuntime(tmp_path, store=store)
    conflict_receipt = runtime.execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='evidence.conflict',
            inputs=(
                ArtifactBinding(
                    'source_artifacts', (left.artifact_id, right.artifact_id)
                ),
            ),
            parameters={
                'conflict_type': 'value-mismatch',
                'domain': 'memory',
                'statement': 'two adapters observed different values',
                'locations': [
                    {
                        'path': '.workspace/paddle/paddle/kernel.cu',
                        'line': 12,
                        'column': 4,
                    }
                ],
                'observations': [
                    {'source': 'left', 'value': 'left'},
                    {'source': 'right', 'value': 'right'},
                ],
            },
        )
    )
    assert conflict_receipt.status == 'incomplete'
    conflict = conflict_receipt.result.artifacts[0]
    conflict_gap = conflict_receipt.result.gaps[0]
    assert conflict_gap.recovery_obligations[0].capability_contracts[
        0
    ].capability_id == ('evidence.reconcile')
    assert conflict_gap.recovery_obligations[0].required_evidence == (
        'evidence-reconciliation',
    )
    conflict_payload = store.artifacts.load(conflict.artifact_id)['payload']
    assert conflict_payload['resolution_state'] == 'unresolved'
    assert conflict_payload['domain'] == 'memory'
    assert conflict_payload['locations'][0]['line'] == 12
    assert store.audit(session.session_id)['status'] == 'ok'

    reconciliation_receipt = runtime.execute(
        ExecutionRequest(
            session_id=session.session_id,
            capability_id='evidence.reconcile',
            inputs=(
                ArtifactBinding('conflict_artifact', (conflict.artifact_id,)),
                ArtifactBinding('evidence_artifacts', (left.artifact_id,)),
            ),
            parameters={
                'resolution_state': 'resolved',
                'statement': 'left value is confirmed by the source contract',
            },
        )
    )
    assert reconciliation_receipt.status == 'ok'
    reconciliation = reconciliation_receipt.result.artifacts[0]
    assert (
        store.artifacts.load(reconciliation.artifact_id)['payload']['domain']
        == 'memory'
    )

    proof = _minimal_proof(store, session, 'supported_static')
    acceptance = _execute(
        store,
        session.session_id,
        'analysis.acceptance',
        {
            'proof_artifact': proof.artifact_id,
            'conflict_artifacts': [conflict.artifact_id],
            'reconciliation_artifacts': [reconciliation.artifact_id],
        },
    )
    assert acceptance.status == 'ok'
    payload = store.artifacts.load(acceptance.result.artifacts[0].artifact_id)[
        'payload'
    ]
    assert payload['result'] == 'SUPPORTED_STATIC'
    assert payload['conflicts'][0]['artifact_id'] == conflict.artifact_id


def test_unresolved_conflict_downgrades_acceptance_to_unknown(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    left = store.artifacts.put_json(
        'evidence-left',
        'evidence-v1',
        {'value': 'left'},
        tool_id='fixture.left',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    right = store.artifacts.put_json(
        'evidence-right',
        'evidence-v1',
        {'value': 'right'},
        tool_id='fixture.right',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    conflict = _execute(
        store,
        session.session_id,
        'evidence.conflict',
        {
            'source_artifacts': [left.artifact_id, right.artifact_id],
            'conflict_type': 'value-mismatch',
            'statement': 'unresolved values differ',
        },
    )
    assert conflict.status == 'incomplete'
    proof = _minimal_proof(store, session, 'supported_static')
    acceptance = _execute(
        store,
        session.session_id,
        'analysis.acceptance',
        {
            'proof_artifact': proof.artifact_id,
            'conflict_artifacts': [conflict.result.artifacts[0].artifact_id],
        },
    )
    assert acceptance.status == 'incomplete'
    payload = store.artifacts.load(acceptance.result.artifacts[0].artifact_id)[
        'payload'
    ]
    assert payload['result'] == 'UNKNOWN'
    assert 'conflict' in payload['unknown_classification']['categories']
    assert payload['recovery_recommendations'][0]['blocker_code'] == (
        'evidence-conflict-unresolved'
    )
    assert any(
        gap.code == 'evidence-conflict-unresolved'
        for gap in acceptance.result.gaps
    )


def test_acceptance_preserves_bug_and_clean_reject_outcomes(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    registry = CapabilityRegistry()
    for result in ('bug', 'clean_reject'):
        proof = _minimal_proof(store, session, result)
        acceptance = _execute(
            store,
            session.session_id,
            'analysis.acceptance',
            {'proof_artifact': proof.artifact_id},
            registry=registry,
        )
        assert acceptance.status == 'ok'
        payload = store.artifacts.load(
            acceptance.result.artifacts[0].artifact_id
        )['payload']
        assert payload['result'] == result.upper()
        assert payload['unknown_classification']['status'] == 'not_applicable'
        assert payload['obligation_coverage']['total'] == 3
        assert payload['recovery_recommendations'] == []


def test_optional_evidence_review_is_append_only(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    evidence = store.artifacts.put_json(
        'evidence',
        'evidence-v1',
        {'observed': True},
        tool_id='fixture.evidence',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    review = _execute(
        store,
        session.session_id,
        'evidence.review',
        {
            'reviewed_artifacts': [evidence.artifact_id],
            'reviewer_id': 'optional-reviewer',
            'statement': 'evidence is internally consistent',
            'disposition': 'affirmed',
        },
    )
    assert review.status == 'ok'
    payload = store.artifacts.load(review.result.artifacts[0].artifact_id)[
        'payload'
    ]
    assert payload['reviewed'][0]['artifact_id'] == evidence.artifact_id


def test_explorer_can_choose_capabilities_in_reverse_order_and_branch(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    registry = CapabilityRegistry(register_builtins=False)

    def register_probe(capability_id: str) -> None:
        def handler(context: CapabilityContext) -> AdapterResult:
            name = context.text('name')
            context.draft_json(
                'probe',
                'probe-v1',
                {'name': name},
                tool_id=capability_id,
                tool_version='1',
                environment_fingerprint=context.session.identity.environment_id,
                parameters={'name': name},
            )
            return AdapterResult(capability_id=capability_id, status='ok')

        registry.register(
            CapabilityDescriptor(
                capability_id=capability_id,
                version='1',
                description='independent fixture evidence probe',
                produces=('probe',),
            ),
            handler,
        )

    register_probe('probe.left')
    register_probe('probe.right')
    root_event = session.event_ids[0]
    right = _execute(
        store,
        session.session_id,
        'probe.right',
        {'name': 'right'},
        registry=registry,
        parent_events=(root_event,),
        decision={'reason': 'explorer selected available right-hand probe'},
    )
    assert right.status == 'ok'
    left = _execute(
        store,
        session.session_id,
        'probe.left',
        {'name': 'left'},
        registry=registry,
        parent_events=(root_event,),
        decision={'reason': 'explorer selected an independent alternative'},
    )
    assert left.status == 'ok'
    updated = store.load(session.session_id)
    assert len(updated.event_ids) == 3
    assert set(updated.artifact_heads) == {
        right.result.artifacts[0].artifact_id,
        left.result.artifacts[0].artifact_id,
    }
    assert store.audit(session.session_id)['status'] == 'ok'


def test_explorer_can_record_recoverable_failure_then_switch_capability(
    tmp_path,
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

    def failing_handler(_: CapabilityContext) -> CapabilityResult:
        raise RuntimeError('fixture backend unavailable')

    registry.register(
        CapabilityDescriptor(
            capability_id='probe.primary',
            version='1',
            description='fixture capability that can be retried or replaced',
            failure_modes=('recoverable',),
        ),
        failing_handler,
    )

    def fallback_handler(context: CapabilityContext) -> AdapterResult:
        context.draft_json(
            'probe',
            'probe-v1',
            {'name': 'fallback'},
            tool_id='probe.fallback',
            tool_version='1',
            environment_fingerprint=context.session.identity.environment_id,
        )
        return AdapterResult(capability_id='probe.fallback', status='ok')

    registry.register(
        CapabilityDescriptor(
            capability_id='probe.fallback',
            version='1',
            description='fallback capability for fixture evidence',
            produces=('probe',),
        ),
        fallback_handler,
    )
    failed = _execute(
        store,
        session.session_id,
        'probe.primary',
        registry=registry,
        decision={'reason': 'primary tool failed; select fallback'},
    )
    assert failed.status == 'recoverable'
    assert failed.retryable is True
    fallback = _execute(
        store,
        session.session_id,
        'probe.fallback',
        registry=registry,
        parent_events=(failed.event_id,),
        decision={'reason': 'fallback completed evidence production'},
    )
    assert fallback.status == 'ok'
    final = store.load(session.session_id)
    assert final.status == 'OPEN'
    assert final.artifact_heads == (fallback.result.artifacts[0].artifact_id,)
    assert store.audit(session.session_id)['status'] == 'ok'


def test_lineage_mismatch_blocks_without_freezing_session(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    semantic_a = store.artifacts.put_json(
        'semantic-model',
        'generic-kernel-semantic-model-v1',
        {'analysis_format': 'generic-kernel-semantic-model-v1'},
        tool_id='fixture.semantic-a',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    semantic_b = store.artifacts.put_json(
        'semantic-model',
        'generic-kernel-semantic-model-v1',
        {'analysis_format': 'generic-kernel-semantic-model-v1', 'variant': 'b'},
        tool_id='fixture.semantic-b',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
    )
    contracts = store.artifacts.put_json(
        'boundary-contracts',
        'boundary-contracts-v1',
        {
            'semantic': {
                'kind': 'artifact',
                'artifact_id': semantic_b.artifact_id,
                'sha256': semantic_b.content_sha256,
            },
            'contracts': [],
            'gaps': [],
        },
        tool_id='fixture.contracts',
        tool_version='1',
        environment_fingerprint=session.identity.environment_id,
        inputs=(semantic_b.artifact_id,),
    )
    result = _execute(
        store,
        session.session_id,
        'analysis.symbolic-paths',
        {
            'semantic_artifact': semantic_a.artifact_id,
            'contracts_artifact': contracts.artifact_id,
        },
    )
    assert result.status == 'blocked'
    assert result.committed is True
    assert result.diagnostics[0]['code'] == 'input-invalid'
    updated = store.load(session.session_id)
    assert updated.status == 'OPEN'
    assert store.audit(session.session_id)['status'] == 'ok'


def test_inventory_capability_preserves_scope_block(tmp_path):
    source_lock, target, profile = _session_root(tmp_path)
    store = SessionStore(tmp_path)
    session = store.create(
        source_lock,
        target,
        profile,
        objective_lock_paths=(tmp_path / 'configs' / 'objective.json',),
    )
    result = _execute(
        store,
        session.session_id,
        'frontend.inventory',
        {'path': 'other.cu'},
    )
    assert result.status == 'blocked'
    assert result.diagnostics[0]['code'] == 'input-invalid'
