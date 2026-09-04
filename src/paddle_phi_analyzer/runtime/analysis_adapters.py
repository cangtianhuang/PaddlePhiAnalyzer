"""Semantic, boundary, proof, and report capability adapters."""

from __future__ import annotations

from typing import Any

from z3 import get_version_string

from .. import __version__
from ..analysis.boundary_contracts import extract_contracts
from ..analysis.symbolic_paths import build_symbolic_path_records
from ..frontend.clang_ast import AstUnit
from ..modeling.contracts import build_contract_index
from ..modeling.dependency_closure import build_dependency_closure
from ..modeling.function_model import build_function_model
from ..modeling.semantic_analysis import analyze_semantic_ast
from ..reporting.analysis_report import (
    build_report_record,
    render_markdown,
)
from .adapter_support import (
    claim,
    dependency_recovery,
    gap,
    load_payload,
    proof_recovery,
    require_artifact_binding,
)
from .capability_api import CapabilityContext, CapabilityInputError
from .capability_contracts import AdapterResult
from .contract_primitives import content_id
from .objective_evaluator import (
    ObjectiveEvaluationContext,
    evaluate_objectives,
)
from .objectives import (
    ObjectiveBinding,
    ObjectiveError,
    parse_objective_contract,
)

_TOOL_VERSION = __version__


def _function_model(context: CapabilityContext) -> AdapterResult:
    capability_id = 'modeling.function-model'
    ast_id = context.artifact_id('ast_artifact')
    ast_payload = load_payload(context, ast_id)
    ast_value = ast_payload.get('ast')
    if not isinstance(ast_value, dict):
        raise CapabilityInputError('AST artifact payload is missing ast')
    ast_ref = context.artifacts.ref(ast_id)
    unit = AstUnit.from_dict(ast_value, project_root=context.project_root)
    model = build_function_model(
        unit,
        target=context.text('entry'),
        project_root=context.project_root,
        expected_type=context.parameters.get('entry_type'),
        target_dtype=context.parameters.get('target_dtype'),
        backend=context.parameters.get('backend'),
        ast_artifact_id=ast_id,
        ast_artifact_sha256=ast_ref.content_sha256,
    )
    model_ref = context.draft_json(
        'function-model',
        'function-model-v1',
        model,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=(ast_id,),
        parameters={
            'entry': context.parameters.get('entry'),
            'entry_type': context.parameters.get('entry_type'),
            'target_dtype': context.parameters.get('target_dtype'),
            'backend': context.parameters.get('backend'),
        },
    )
    model_records: list[tuple[str, dict[str, object]]] = [
        (model_ref.artifact_id, model)
    ]
    existing_ids = context.artifact_ids(
        'function_model_artifacts', required=False
    )
    for artifact_id in existing_ids:
        payload = load_payload(context, artifact_id)
        if payload.get('kind') != 'function-model':
            raise CapabilityInputError(
                'function_model_artifacts must contain function-model payloads'
            )
        model_records.append((artifact_id, payload))
    contract_ids = context.artifact_ids('contract_artifacts', required=False)
    contract_records: list[tuple[str, dict[str, object]]] = []
    for artifact_id in contract_ids:
        payload = load_payload(context, artifact_id)
        if payload.get('kind') not in {
            'external-contract',
            'external-contract-review',
        }:
            raise CapabilityInputError(
                'contract_artifacts must contain external-contract payloads'
            )
        contract_records.append((artifact_id, payload))
    closure = build_dependency_closure(
        (model_ref.artifact_id, model), model_records, contract_records
    )
    closure_inputs = tuple(
        dict.fromkeys((model_ref.artifact_id, *existing_ids, *contract_ids))
    )
    closure_ref = context.draft_json(
        'dependency-closure',
        'dependency-closure-v1',
        closure,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=closure_inputs,
        parameters={'root_function_model': model_ref.artifact_id},
    )
    model_gaps = model.get('gaps')
    closure_gaps = closure.get('gaps')
    gap_records = [
        item
        for values in (model_gaps, closure_gaps)
        if isinstance(values, list)
        for item in values
        if isinstance(item, dict)
    ]
    result_gaps = tuple(
        gap(
            capability_id=capability_id,
            code=str(item.get('code') or 'function-model-gap'),
            statement=str(
                item.get('message') or 'function model remains incomplete'
            ),
            identity=item,
            evidence=(model_ref.artifact_id, closure_ref.artifact_id, ast_id),
            required_for=context.session.policy.objective_ids,
            recovery_obligations=(
                dependency_recovery(
                    str(item.get('target') or context.text('entry'))
                ),
            ),
        )
        for item in gap_records
    )
    status = 'incomplete' if result_gaps else 'ok'
    return AdapterResult(
        capability_id=capability_id,
        status=status,
        artifacts=(model_ref, closure_ref),
        claims=(
            claim(
                capability_id=capability_id,
                statement='generic function model and dependency closure were derived from AST evidence',
                evidence=(
                    model_ref.artifact_id,
                    closure_ref.artifact_id,
                    ast_id,
                ),
            ),
        ),
        gaps=result_gaps,
    )


def _semantic_lower(context: CapabilityContext) -> AdapterResult:
    capability_id = 'modeling.semantic-lower'
    ast_id = context.artifact_id('ast_artifact')
    payload = load_payload(context, ast_id)
    ast_payload = payload.get('ast')
    if not isinstance(ast_payload, dict):
        raise ValueError('AST artifact payload is missing ast')
    entry = context.text('entry')
    entry_type = context.parameters.get('entry_type')
    target_dtype = context.parameters.get('target_dtype')
    if entry_type is not None and not isinstance(entry_type, str):
        raise ValueError('entry_type must be a string when provided')
    if target_dtype is not None and not isinstance(target_dtype, str):
        raise ValueError('target_dtype must be a string when provided')
    contract_ids = context.artifact_ids('contract_artifacts', required=False)
    contract_records: list[tuple[None, dict[str, object]]] = []
    for contract_id in contract_ids:
        contract_payload = load_payload(context, contract_id)
        if contract_payload.get('kind') not in {
            'function-model',
            'external-contract',
            'external-contract-review',
        }:
            raise CapabilityInputError(
                'contract_artifacts must contain function-model or external-contract payloads'
            )
        record = dict(contract_payload)
        record['__artifact_id'] = contract_id
        contract_records.append((None, record))
    contracts = (
        build_contract_index(contract_records) if contract_records else None
    )
    unit = AstUnit.from_dict(ast_payload, project_root=context.project_root)
    semantic = analyze_semantic_ast(
        unit,
        project_root=context.project_root,
        entry=entry,
        entry_type=entry_type,
        target_dtype=target_dtype,
        contracts=contracts,
    )
    gaps = []
    persisted_gaps = semantic.get('gaps', [])
    if isinstance(persisted_gaps, list):
        for item in persisted_gaps:
            if not isinstance(item, dict):
                continue
            code = str(item.get('code') or 'semantic-lowering-gap')
            statement = str(
                item.get('message') or 'semantic lowering remains incomplete'
            )
            item['gap_id'] = content_id(
                'gap',
                {
                    'capability_id': capability_id,
                    'code': code,
                    'statement': statement,
                    'upstream_identity': item.get('gap_id') or item,
                },
            )
    ref = context.draft_json(
        'semantic-model',
        'generic-kernel-semantic-model-v1',
        semantic,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=(ast_id, *contract_ids),
        parameters={
            'ast_artifact': ast_id,
            'entry': entry,
            'entry_type': entry_type,
            'target_dtype': target_dtype,
            'contract_artifacts': list(contract_ids),
        },
    )
    if isinstance(persisted_gaps, list):
        for item in persisted_gaps:
            if not isinstance(item, dict):
                continue
            event_gap = gap(
                capability_id=capability_id,
                code=str(item.get('code') or 'semantic-lowering-gap'),
                statement=str(
                    item.get('message')
                    or 'semantic lowering remains incomplete'
                ),
                identity=item.get('gap_id') or item,
                evidence=(ref.artifact_id, ast_id, *contract_ids),
            )
            gaps.append(event_gap)
    gaps = tuple(gaps)
    return AdapterResult(
        capability_id=capability_id,
        status='incomplete' if gaps else 'ok',
        artifacts=(ref,),
        claims=(
            claim(
                capability_id=capability_id,
                statement='IR lowering and kernel semantic modeling completed',
                evidence=(ref.artifact_id, ast_id),
            ),
        ),
        gaps=gaps,
        diagnostics=tuple(
            item
            for item in semantic.get('diagnostics', [])
            if isinstance(item, dict)
        ),
    )


def _boundary_contracts(context: CapabilityContext) -> AdapterResult:
    capability_id = 'analysis.boundary-contracts'
    semantic_id = context.artifact_id('semantic_artifact')
    semantic_payload = load_payload(context, semantic_id)
    if not isinstance(
        semantic_payload.get('analysis_format'), str
    ) and not isinstance(semantic_payload.get('kernel_model'), dict):
        raise CapabilityInputError(
            'semantic artifact must contain a kernel model or analysis format'
        )
    contracts, graph_gaps = extract_contracts(semantic_payload)
    semantic_ref = context.artifacts.ref(semantic_id)
    payload = {
        'schema_version': 1,
        'semantic': {
            'kind': 'artifact',
            'artifact_id': semantic_id,
            'sha256': semantic_ref.content_sha256,
        },
        'contracts': contracts,
        'gaps': graph_gaps,
        'readiness': 'with_gaps' if graph_gaps else 'complete',
    }
    ref = context.draft_json(
        'boundary-contracts',
        'boundary-contracts-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=(semantic_id,),
        parameters={'semantic_artifact': semantic_id},
    )
    gaps = tuple(
        gap(
            capability_id=capability_id,
            code=str(item.get('code') or 'boundary-contract-gap'),
            statement=str(
                item.get('message')
                or 'boundary contract extraction is incomplete'
            ),
            identity=item.get('gap_id') or item,
            evidence=(ref.artifact_id, semantic_id),
        )
        for item in graph_gaps
        if isinstance(item, dict)
    )
    return AdapterResult(
        capability_id=capability_id,
        status='incomplete' if gaps else 'ok',
        artifacts=(ref,),
        claims=(
            claim(
                capability_id=capability_id,
                statement='boundary contracts were derived from semantic evidence',
                evidence=(ref.artifact_id, semantic_id),
            ),
        ),
        gaps=gaps,
    )


def _symbolic_paths(context: CapabilityContext) -> AdapterResult:
    capability_id = 'analysis.symbolic-paths'
    semantic_id = context.artifact_id('semantic_artifact')
    contract_id = context.artifact_id('contracts_artifact')
    semantic_payload = load_payload(context, semantic_id)
    contract_payload = load_payload(context, contract_id)
    require_artifact_binding(contract_payload, 'semantic', semantic_id)
    model = semantic_payload.get('kernel_model')
    if not isinstance(model, dict):
        if (
            semantic_payload.get('analysis_format')
            == 'generic-kernel-semantic-model-v1'
        ):
            model = semantic_payload
        else:
            raise CapabilityInputError(
                'semantic artifact must contain a generic Kernel model'
            )
    contract_values = contract_payload.get('contracts')
    upstream_gaps = contract_payload.get('gaps')
    if not isinstance(contract_values, list) or not all(
        isinstance(item, dict) for item in contract_values
    ):
        raise CapabilityInputError(
            'boundary contracts artifact must contain contracts'
        )
    if not isinstance(upstream_gaps, list) or not all(
        isinstance(item, dict) for item in upstream_gaps
    ):
        raise CapabilityInputError(
            'boundary contracts artifact must contain gaps'
        )
    paths, gaps, branch_count, explored_branch_count = (
        build_symbolic_path_records(
            model=model,
            contracts=contract_values,
            upstream_gaps=upstream_gaps,
        )
    )
    semantic_ref = context.artifacts.ref(semantic_id)
    contracts_ref = context.artifacts.ref(contract_id)
    coverage = {
        'branch_count': branch_count,
        'explored_branch_count': explored_branch_count,
        'path_count': len(paths),
        'complete': explored_branch_count == branch_count and not gaps,
    }
    payload = {
        'schema_version': 1,
        'semantic': {
            'kind': 'artifact',
            'artifact_id': semantic_id,
            'sha256': semantic_ref.content_sha256,
        },
        'contracts': {
            'kind': 'artifact',
            'artifact_id': contract_id,
            'sha256': contracts_ref.content_sha256,
        },
        'solver': {
            'engine': 'z3',
            'version': get_version_string(),
            'timeout_ms': 1000,
            'sat_means': 'path_constraints_satisfiable_only',
        },
        'paths': paths,
        'gaps': gaps,
        'coverage': coverage,
        'readiness': 'complete' if not gaps else 'with_gaps',
    }
    ref = context.draft_json(
        'symbolic-paths',
        'symbolic-paths-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=(semantic_id, contract_id),
        parameters={
            'semantic_artifact': semantic_id,
            'contracts_artifact': contract_id,
        },
    )
    result_gaps = tuple(
        gap(
            capability_id=capability_id,
            code=str(item.get('code') or 'symbolic-path-gap'),
            statement=str(
                item.get('message') or 'symbolic path exploration is incomplete'
            ),
            identity=item.get('gap_id') or item,
            evidence=(ref.artifact_id, semantic_id, contract_id),
        )
        for item in gaps
        if isinstance(item, dict)
    )
    return AdapterResult(
        capability_id=capability_id,
        status='incomplete' if result_gaps else 'ok',
        artifacts=(ref,),
        claims=(
            claim(
                capability_id=capability_id,
                statement='symbolic paths were derived from semantic and boundary artifacts',
                evidence=(ref.artifact_id, semantic_id, contract_id),
            ),
        ),
        gaps=result_gaps,
    )


def register_analysis_capabilities(registry: Any) -> None:
    """Register semantic, analysis, and reporting capabilities."""
    from .capabilities import (
        CapabilityDescriptor,
        CapabilityInputSpec,
        CapabilityOutputSpec,
        CapabilityParameterSpec,
    )

    registry.register(
        CapabilityDescriptor(
            capability_id='modeling.function-model',
            version='1',
            description='Build a generic precise function model and dependency closure from AST evidence',
            consumes=('ast', 'function-model'),
            produces=('function-model', 'dependency-closure'),
            inputs=(
                CapabilityInputSpec(
                    'ast_artifact', ('ast',), ('generic-ast-manifest-v1',)
                ),
                CapabilityInputSpec(
                    'function_model_artifacts',
                    ('function-model',),
                    ('function-model-v1',),
                    cardinality='many',
                    required=False,
                ),
                CapabilityInputSpec(
                    'contract_artifacts',
                    ('external-contract', 'external-contract-review'),
                    ('external-contract-v1', 'external-contract-review-v1'),
                    cardinality='many',
                    required=False,
                ),
            ),
            outputs=(
                CapabilityOutputSpec('function-model', ('function-model-v1',)),
                CapabilityOutputSpec(
                    'dependency-closure', ('dependency-closure-v1',)
                ),
            ),
            parameter_specs=(
                CapabilityParameterSpec('entry', 'string'),
                CapabilityParameterSpec(
                    'entry_type', 'string_or_null', required=False, default=None
                ),
                CapabilityParameterSpec(
                    'target_dtype',
                    'string_or_null',
                    required=False,
                    default=None,
                ),
                CapabilityParameterSpec(
                    'backend', 'string_or_null', required=False, default=None
                ),
            ),
            failure_modes=('blocked', 'incomplete', 'recoverable'),
        ),
        _function_model,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='modeling.semantic-lower',
            version='1',
            description='Lower a normalized AST into conservative kernel semantics',
            consumes=(
                'ast',
                'function-model',
                'external-contract',
                'external-contract-review',
            ),
            produces=('semantic-model',),
            inputs=(
                CapabilityInputSpec(
                    'ast_artifact', ('ast',), ('generic-ast-manifest-v1',)
                ),
                CapabilityInputSpec(
                    'contract_artifacts',
                    (
                        'function-model',
                        'external-contract',
                        'external-contract-review',
                    ),
                    (
                        'function-model-v1',
                        'external-contract-v1',
                        'external-contract-review-v1',
                    ),
                    cardinality='many',
                    required=False,
                ),
            ),
            outputs=(
                CapabilityOutputSpec(
                    'semantic-model', ('generic-kernel-semantic-model-v1',)
                ),
            ),
            failure_modes=('blocked', 'incomplete', 'recoverable'),
        ),
        _semantic_lower,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='analysis.boundary-contracts',
            version='1',
            description='Derive boundary contracts from semantic evidence',
            consumes=('semantic-model',),
            produces=('boundary-contracts',),
            inputs=(
                CapabilityInputSpec(
                    'semantic_artifact',
                    ('semantic-model',),
                    ('generic-kernel-semantic-model-v1',),
                ),
            ),
            outputs=(
                CapabilityOutputSpec(
                    'boundary-contracts', ('boundary-contracts-v1',)
                ),
            ),
            failure_modes=('blocked', 'incomplete', 'recoverable'),
        ),
        _boundary_contracts,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='analysis.symbolic-paths',
            version='1',
            description='Enumerate bounded symbolic paths from semantic contracts',
            consumes=('semantic-model', 'boundary-contracts'),
            produces=('symbolic-paths',),
            inputs=(
                CapabilityInputSpec(
                    'semantic_artifact',
                    ('semantic-model',),
                    ('generic-kernel-semantic-model-v1',),
                ),
                CapabilityInputSpec(
                    'contracts_artifact',
                    ('boundary-contracts',),
                    ('boundary-contracts-v1',),
                ),
            ),
            outputs=(
                CapabilityOutputSpec('symbolic-paths', ('symbolic-paths-v1',)),
            ),
            requires=('solver:z3',),
            effects=('read-solver',),
            failure_modes=('blocked', 'incomplete', 'recoverable'),
        ),
        _symbolic_paths,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='analysis.proof',
            version='1',
            description='Assess generic static proof obligations from evidence artifacts',
            consumes=('semantic-model', 'boundary-contracts', 'symbolic-paths'),
            produces=('proof',),
            inputs=(
                CapabilityInputSpec(
                    'semantic_artifact',
                    ('semantic-model',),
                    ('generic-kernel-semantic-model-v1',),
                ),
                CapabilityInputSpec(
                    'contracts_artifact',
                    ('boundary-contracts',),
                    ('boundary-contracts-v1',),
                ),
                CapabilityInputSpec(
                    'paths_artifact',
                    ('symbolic-paths',),
                    ('symbolic-paths-v1',),
                ),
            ),
            outputs=(CapabilityOutputSpec('proof', ('proof-v1',)),),
            failure_modes=('blocked', 'incomplete', 'recoverable'),
        ),
        _generic_proof,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='report.analysis',
            version='1',
            description='Render deterministic JSON and Markdown evidence report',
            consumes=(
                'boundary-contracts',
                'symbolic-paths',
                'proof',
                'function-model',
                'dependency-closure',
                'external-contract',
                'external-contract-review',
            ),
            produces=('analysis-report',),
            inputs=(
                CapabilityInputSpec(
                    'contracts_artifact',
                    ('boundary-contracts',),
                    ('boundary-contracts-v1',),
                ),
                CapabilityInputSpec(
                    'paths_artifact',
                    ('symbolic-paths',),
                    ('symbolic-paths-v1',),
                ),
                CapabilityInputSpec(
                    'proof_artifact',
                    ('proof',),
                    ('proof-v1',),
                ),
                CapabilityInputSpec(
                    'function_model_artifacts',
                    ('function-model',),
                    ('function-model-v1',),
                    cardinality='many',
                    required=False,
                ),
                CapabilityInputSpec(
                    'dependency_closure_artifacts',
                    ('dependency-closure',),
                    ('dependency-closure-v1',),
                    cardinality='many',
                    required=False,
                ),
                CapabilityInputSpec(
                    'contract_artifacts',
                    ('external-contract', 'external-contract-review'),
                    ('external-contract-v1', 'external-contract-review-v1'),
                    cardinality='many',
                    required=False,
                ),
            ),
            outputs=(
                CapabilityOutputSpec(
                    'analysis-report', ('analysis-report-v1',)
                ),
            ),
            failure_modes=('blocked', 'incomplete', 'recoverable'),
        ),
        _generic_report,
    )


def _generic_proof(context: CapabilityContext) -> AdapterResult:
    capability_id = 'analysis.proof'
    semantic_id = context.artifact_id('semantic_artifact')
    contract_id = context.artifact_id('contracts_artifact')
    paths_id = context.artifact_id('paths_artifact')
    semantic_payload = load_payload(context, semantic_id)
    contract_payload = load_payload(context, contract_id)
    paths_payload = load_payload(context, paths_id)
    require_artifact_binding(contract_payload, 'semantic', semantic_id)
    require_artifact_binding(paths_payload, 'semantic', semantic_id)
    require_artifact_binding(paths_payload, 'contracts', contract_id)
    if not isinstance(
        contract_payload.get('contracts'), list
    ) or not isinstance(contract_payload.get('gaps'), list):
        raise CapabilityInputError(
            'boundary contracts artifact must contain contracts and gaps'
        )
    if not isinstance(paths_payload.get('paths'), list) or not isinstance(
        paths_payload.get('gaps'), list
    ):
        raise CapabilityInputError(
            'symbolic paths artifact must contain paths and gaps'
        )
    semantic_ref = context.artifacts.ref(semantic_id)
    contract_ref = context.artifacts.ref(contract_id)
    paths_ref = context.artifacts.ref(paths_id)
    objectives: list[tuple[object, ObjectiveBinding]] = []
    objective_ids: list[str] = []
    objective_artifacts: list[str] = []
    for binding in context.session.policy.objective_bindings:
        try:
            loaded = context.artifacts.load(binding.artifact_id)
            ref = context.artifacts.ref(binding.artifact_id)
            payload = loaded['payload']
            if (
                ref.content_sha256 != binding.artifact_sha256
                or not isinstance(payload, dict)
                or payload.get('objective_id') != binding.objective_id
                or payload.get('version') != binding.version
            ):
                raise ObjectiveError(
                    f'objective artifact does not match binding: {binding.objective_id}'
                )
            objectives.append((parse_objective_contract(payload), binding))
            objective_ids.append(binding.objective_id)
            objective_artifacts.append(binding.artifact_id)
        except (ObjectiveError, ValueError, KeyError) as error:
            raise CapabilityInputError(str(error)) from error
    path_coverage = paths_payload.get('coverage')
    if not isinstance(path_coverage, dict):
        raise CapabilityInputError(
            'symbolic paths artifact must contain coverage metadata'
        )
    semantic_ref_payload = {
        'kind': 'artifact',
        'artifact_id': semantic_id,
        'sha256': semantic_ref.content_sha256,
    }
    contract_reference = {
        'contract_id': contract_id,
        'manifest_sha256': contract_ref.content_sha256,
        'record_sha256': contract_ref.content_sha256,
    }
    path_reference = {
        'path_id': paths_id,
        'manifest_sha256': paths_ref.content_sha256,
        'record_sha256': paths_ref.content_sha256,
    }
    proof = evaluate_objectives(
        tuple(objectives),
        ObjectiveEvaluationContext(
            semantic=semantic_payload,
            contracts=contract_payload,
            paths=paths_payload,
            semantic_ref=semantic_ref_payload,
            contracts_ref=contract_reference,
            paths_ref=path_reference,
        ),
    )
    proof['evidence'] = {
        'semantic': semantic_ref_payload,
        'contracts': contract_reference,
        'paths': path_reference,
    }
    payload = {
        'schema_version': 1,
        'semantic': semantic_ref_payload,
        'contracts': {
            'kind': 'artifact',
            'artifact_id': contract_id,
            'sha256': contract_ref.content_sha256,
        },
        'paths': {
            'kind': 'artifact',
            'artifact_id': paths_id,
            'sha256': paths_ref.content_sha256,
        },
        **proof,
    }
    ref = context.draft_json(
        'proof',
        'proof-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=(semantic_id, contract_id, paths_id, *objective_artifacts),
        parameters={
            'semantic_artifact': semantic_id,
            'contracts_artifact': contract_id,
            'paths_artifact': paths_id,
            'objective_ids': objective_ids,
        },
    )
    result_gaps = tuple(
        gap(
            capability_id=capability_id,
            code=str(item.get('code') or 'proof-obligation-blocked'),
            statement=str(
                item.get('message') or 'generic proof obligation is unresolved'
            ),
            identity=item.get('gap_ids') or item,
            evidence=(ref.artifact_id, semantic_id, contract_id, paths_id),
            recovery_obligations=(
                proof_recovery(
                    str(item.get('code') or 'proof-obligation-blocked')
                ),
            ),
        )
        for item in proof.get('blockers', [])
        if isinstance(item, dict)
    )
    return AdapterResult(
        capability_id=capability_id,
        status='incomplete' if result_gaps else 'ok',
        artifacts=(ref,),
        claims=(
            claim(
                capability_id=capability_id,
                statement=f'generic proof result is {proof["result"]}',
                evidence=(ref.artifact_id, semantic_id, contract_id, paths_id),
            ),
        ),
        gaps=result_gaps,
    )


def _generic_report(context: CapabilityContext) -> AdapterResult:
    capability_id = 'report.analysis'
    contract_id = context.artifact_id('contracts_artifact')
    paths_id = context.artifact_id('paths_artifact')
    proof_id = context.artifact_id('proof_artifact')
    function_model_ids = context.artifact_ids(
        'function_model_artifacts', required=False
    )
    dependency_closure_ids = context.artifact_ids(
        'dependency_closure_artifacts', required=False
    )
    contract_evidence_ids = context.artifact_ids(
        'contract_artifacts', required=False
    )
    contract_payload = load_payload(context, contract_id)
    paths_payload = load_payload(context, paths_id)
    proof_payload = load_payload(context, proof_id)
    require_artifact_binding(proof_payload, 'contracts', contract_id)
    require_artifact_binding(proof_payload, 'paths', paths_id)
    semantic_reference = proof_payload.get('semantic')
    if not isinstance(semantic_reference, dict):
        evidence = proof_payload.get('evidence')
        semantic_reference = (
            evidence.get('semantic') if isinstance(evidence, dict) else None
        )
    if not isinstance(semantic_reference, dict):
        raise CapabilityInputError(
            'generic proof artifact lacks semantic binding'
        )
    semantic_id = semantic_reference.get('artifact_id')
    if not isinstance(semantic_id, str) or not semantic_id:
        raise CapabilityInputError('generic proof semantic binding is invalid')
    require_artifact_binding(contract_payload, 'semantic', semantic_id)
    require_artifact_binding(paths_payload, 'semantic', semantic_id)
    require_artifact_binding(paths_payload, 'contracts', contract_id)
    if not isinstance(
        contract_payload.get('contracts'), list
    ) or not isinstance(contract_payload.get('gaps'), list):
        raise CapabilityInputError(
            'boundary contracts artifact must contain contracts and gaps'
        )
    if not isinstance(paths_payload.get('paths'), list) or not isinstance(
        paths_payload.get('gaps'), list
    ):
        raise CapabilityInputError(
            'symbolic paths artifact must contain paths and gaps'
        )
    if not isinstance(proof_payload.get('obligations'), list) or not isinstance(
        proof_payload.get('blockers'), list
    ):
        raise CapabilityInputError(
            'generic proof artifact must contain obligations and blockers'
        )
    contract_ref = context.artifacts.ref(contract_id)
    paths_ref = context.artifacts.ref(paths_id)
    proof_ref = context.artifacts.ref(proof_id)
    function_models = tuple(
        _report_payloads(context, function_model_ids, 'function-model')
    )
    dependency_closures = tuple(
        _report_payloads(context, dependency_closure_ids, 'dependency-closure')
    )
    contract_evidence = tuple(
        _report_payloads(
            context,
            contract_evidence_ids,
            'external-contract',
            'external-contract-review',
        )
    )
    function_model_references = tuple(
        _report_reference(context, artifact_id)
        for artifact_id in function_model_ids
    )
    dependency_closure_references = tuple(
        _report_reference(context, artifact_id)
        for artifact_id in dependency_closure_ids
    )
    contract_evidence_references = tuple(
        _report_reference(context, artifact_id)
        for artifact_id in contract_evidence_ids
    )
    report_inputs = tuple(
        dict.fromkeys(
            (
                contract_id,
                paths_id,
                proof_id,
                *function_model_ids,
                *dependency_closure_ids,
                *contract_evidence_ids,
            )
        )
    )
    path_coverage = paths_payload.get('coverage')
    if not isinstance(path_coverage, dict):
        raise CapabilityInputError(
            'symbolic paths artifact must contain coverage metadata'
        )
    report = build_report_record(
        contract_record=contract_payload,
        path_record=paths_payload,
        proof_record=proof_payload,
        contract_reference={
            'contract_id': contract_id,
            'manifest_sha256': contract_ref.content_sha256,
            'record_sha256': contract_ref.content_sha256,
        },
        path_reference={
            'path_id': paths_id,
            'manifest_sha256': paths_ref.content_sha256,
            'record_sha256': paths_ref.content_sha256,
        },
        proof_reference={
            'proof_id': proof_id,
            'manifest_sha256': proof_ref.content_sha256,
            'record_sha256': proof_ref.content_sha256,
        },
        function_models=function_models,
        dependency_closures=dependency_closures,
        contract_evidence=contract_evidence,
        function_model_references=function_model_references,
        dependency_closure_references=dependency_closure_references,
        contract_evidence_references=contract_evidence_references,
    )
    markdown = render_markdown(report)
    payload = {
        'schema_version': 1,
        'format': 'analysis-report-v1',
        'report': report,
        'markdown': markdown,
        'inputs': {
            'contracts': {
                'kind': 'artifact',
                'artifact_id': contract_id,
                'sha256': contract_ref.content_sha256,
            },
            'paths': {
                'kind': 'artifact',
                'artifact_id': paths_id,
                'sha256': paths_ref.content_sha256,
            },
            'proof': {
                'kind': 'artifact',
                'artifact_id': proof_id,
                'sha256': proof_ref.content_sha256,
            },
            'function_models': list(function_model_references),
            'dependency_closures': list(dependency_closure_references),
            'contract_evidence': list(contract_evidence_references),
        },
    }
    ref = context.draft_json(
        'analysis-report',
        'analysis-report-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=report_inputs,
        parameters={
            'contracts_artifact': contract_id,
            'paths_artifact': paths_id,
            'proof_artifact': proof_id,
        },
    )
    blockers = report.get('blockers', [])
    result_gaps = tuple(
        gap(
            capability_id=capability_id,
            code=str(item.get('code') or 'report-blocker'),
            statement=str(item.get('message') or 'report contains a blocker'),
            identity=item.get('gap_ids') or item,
            evidence=(ref.artifact_id, *report_inputs),
        )
        for item in blockers
        if isinstance(item, dict)
    )
    return AdapterResult(
        capability_id=capability_id,
        status='incomplete' if result_gaps else 'ok',
        artifacts=(ref,),
        claims=(
            claim(
                capability_id=capability_id,
                statement=f'generic report result is {report["result"]}',
                evidence=(ref.artifact_id, *report_inputs),
            ),
        ),
        gaps=result_gaps,
    )


def _report_payloads(
    context: CapabilityContext,
    artifact_ids: tuple[str, ...],
    *allowed_kinds: str,
) -> list[dict[str, object]]:
    payloads: list[dict[str, object]] = []
    for artifact_id in artifact_ids:
        payload = load_payload(context, artifact_id)
        if payload.get('kind') not in allowed_kinds:
            expected = ', '.join(allowed_kinds)
            raise CapabilityInputError(
                f'{artifact_id} must contain one of: {expected}'
            )
        payloads.append(payload)
    return payloads


def _report_reference(
    context: CapabilityContext, artifact_id: str
) -> dict[str, object]:
    ref = context.artifacts.ref(artifact_id)
    return {'artifact_id': artifact_id, 'sha256': ref.content_sha256}
