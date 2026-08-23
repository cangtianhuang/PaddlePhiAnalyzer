"""Deterministic frontend adapters exposed through the Explorer registry."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

from z3 import get_version_string

from .. import __version__
from ..analysis.boundary_contracts import (
    BoundaryContractBundle,
    _extract_contracts,
)
from ..analysis.evidence_coverage import (
    classify_unknown_blockers,
    gap_ids_from_records,
    obligation_coverage,
    provenance_reference,
    recovery_recommendations,
)
from ..analysis.proof_bundle import GenericProofBundle, _build_proof
from ..analysis.symbolic_paths import SymbolicPathBundle, _build_paths
from ..frontend.ast_artifact import prepare_ast_artifact
from ..frontend.clang_ast import AstUnit
from ..frontend.file_inventory import (
    FileInventory,
    InventoryEntry,
    build_inventory,
)
from ..frontend.kernel_discovery import discover_kernels
from ..frontend.profile import load_locked_header_profile
from ..frontend.semantic_analysis import analyze_ast_unit
from ..frontend.target import TargetDescriptor, descriptor_from_path
from ..modeling.dependency_graph import _graph_payload
from ..modeling.semantic_analysis import analyze_semantic_ast
from ..reporting.generic_artifact_report import _markdown, _report_record
from .artifacts import ArtifactIntegrityError
from .capabilities import (
    CapabilityDescriptor,
    CapabilityInputSpec,
    CapabilityOutputSpec,
)
from .capability_api import CapabilityContext, CapabilityInputError
from .contracts import (
    CapabilityResult,
    Claim,
    ContractError,
    EvidenceConflict,
    EvidenceReconciliation,
    Gap,
    RecoveryCapability,
    RecoveryObligation,
    content_id,
)

_TOOL_VERSION = __version__


def _payload(context: CapabilityContext, artifact_id: str) -> dict[str, object]:
    loaded = context.artifacts.load(artifact_id)
    value = loaded['payload']
    if not isinstance(value, dict):
        raise ValueError(f'artifact payload must be an object: {artifact_id}')
    return value


def _require_artifact_binding(
    payload: dict[str, object], field: str, artifact_id: str
) -> None:
    reference = payload.get(field)
    if (
        not isinstance(reference, dict)
        or reference.get('artifact_id') != artifact_id
    ):
        raise CapabilityInputError(
            f'{field} artifact binding does not match {artifact_id}'
        )


def _target_from_dict(value: object, *, project_root: Path) -> TargetDescriptor:
    if not isinstance(value, dict):
        raise ValueError('inventory target must be an object')
    path = value.get('path')
    target_id = value.get('target_id')
    kind = value.get('kind')
    language = value.get('language')
    if not all(
        isinstance(item, str) and item
        for item in (path, target_id, kind, language)
    ):
        raise ValueError('inventory target fields are invalid')
    return TargetDescriptor(
        target_id=target_id,
        kind=kind,
        path=(project_root / path).resolve(),
        language=language,
        kernel_name=value.get('kernel_name'),
        entry=value.get('entry'),
        backend=value.get('backend'),
        layout=value.get('layout'),
        dtype=value.get('dtype'),
        paddle_commit=value.get('paddle_commit'),
        rule_set=value.get('rule_set') or 'generic-file-v1',
    )


def _inventory_from_payload(
    value: object, *, project_root: Path
) -> FileInventory:
    if not isinstance(value, dict):
        raise ValueError('inventory artifact must be an object')
    target = _target_from_dict(value.get('target'), project_root=project_root)
    entries_value = value.get('entries')
    summary = value.get('summary')
    diagnostics = value.get('diagnostics')
    if not isinstance(entries_value, list) or not isinstance(summary, dict):
        raise ValueError('inventory artifact fields are invalid')
    entries: list[InventoryEntry] = []
    for item in entries_value:
        if not isinstance(item, dict):
            raise ValueError('inventory entry must be an object')
        path = item.get('path')
        if not isinstance(path, str) or not path:
            raise ValueError('inventory entry path is invalid')
        entry_path = (project_root / path).resolve()
        if not entry_path.is_file() or not entry_path.is_relative_to(
            project_root.resolve()
        ):
            raise ArtifactIntegrityError(
                f'inventory source is no longer available: {path}'
            )
        recorded_hash = item.get('sha256')
        actual_hash = hashlib.sha256(entry_path.read_bytes()).hexdigest()
        if recorded_hash != actual_hash:
            raise ArtifactIntegrityError(
                f'inventory source changed after capture: {path}'
            )
        entries.append(
            InventoryEntry(
                path=entry_path,
                kind=str(item.get('kind') or 'file'),
                language=str(item.get('language') or 'unknown'),
                size=int(item.get('size', 0)),
                sha256=str(item.get('sha256') or ''),
                line_count=(
                    int(item['line_count'])
                    if item.get('line_count') is not None
                    else None
                ),
                mime_type=item.get('mime_type'),
            )
        )
    if not isinstance(diagnostics, list):
        diagnostics = []
    return FileInventory(
        target=target,
        entries=tuple(entries),
        total_bytes=int(summary.get('total_bytes', 0)),
        diagnostics=tuple(
            item for item in diagnostics if isinstance(item, dict)
        ),
        truncated=bool(summary.get('truncated', False)),
    )


def _gap(
    *,
    capability_id: str,
    code: str,
    statement: str,
    evidence: tuple[str, ...] = (),
    severity: str = 'blocking',
    required_for: tuple[str, ...] = (),
    recovery_obligations: tuple[RecoveryObligation, ...] = (),
) -> Gap:
    return Gap(
        gap_id=content_id(
            'gap',
            {
                'capability_id': capability_id,
                'code': code,
                'statement': statement,
                'evidence': list(evidence),
                'required_for': list(required_for),
                'recovery_obligations': [
                    item.to_dict() for item in recovery_obligations
                ],
            },
        ),
        code=code,
        severity=severity,
        statement=statement,
        required_for=required_for,
        evidence=evidence,
        recovery_obligations=recovery_obligations,
    )


def _conflict_recovery() -> RecoveryObligation:
    return RecoveryObligation(
        obligation_id='reconcile-evidence-conflict',
        reason='Reconcile both conflicting observations before selecting a result.',
        required_evidence=('evidence-reconciliation',),
        capability_contracts=(
            RecoveryCapability(
                capability_id='evidence.reconcile',
                input_evidence=('evidence-conflict',),
                output_evidence=('evidence-reconciliation',),
            ),
        ),
        prohibited_assumptions=(
            'Do not select either conflict source without an immutable reconciliation.',
        ),
    )


def _proof_recovery(code: str) -> RecoveryObligation:
    """Return a candidate evidence contract for one proof blocker."""
    capability = {
        'proof-semantic-incomplete': (
            'frontend.semantic',
            ('ast-artifact',),
            ('semantic-model',),
        ),
        'proof-artifact-binding-incomplete': (
            'frontend.semantic',
            ('ast-artifact',),
            ('semantic-model',),
        ),
        'proof-boundary-contracts-incomplete': (
            'analysis.boundary-contracts',
            ('semantic-model',),
            ('boundary-contracts',),
        ),
        'proof-path-coverage-incomplete': (
            'analysis.symbolic-paths',
            ('boundary-contracts',),
            ('symbolic-paths',),
        ),
        'proof-dependency-unmodeled': (
            'modeling.dependency-graph',
            ('semantic-model',),
            ('dependency-graph',),
        ),
        'proof-control-flow-uncovered': (
            'analysis.symbolic-paths',
            ('boundary-contracts',),
            ('symbolic-paths',),
        ),
    }.get(code)
    capability_contracts = ()
    required_evidence = ('additional-evidence',)
    if capability is not None:
        capability_id, input_evidence, output_evidence = capability
        capability_contracts = (
            RecoveryCapability(
                capability_id=capability_id,
                input_evidence=input_evidence,
                output_evidence=output_evidence,
            ),
        )
        required_evidence = output_evidence
    return RecoveryObligation(
        obligation_id=content_id('recovery', {'blocker_code': code}),
        reason=f'Provide evidence that closes proof blocker {code}.',
        required_evidence=required_evidence,
        capability_contracts=capability_contracts,
        prohibited_assumptions=(
            'Do not infer the missing proof fact from the blocker message alone.',
        ),
    )


def _claim(
    *,
    capability_id: str,
    statement: str,
    evidence: tuple[str, ...],
    authority: str = 'observed',
) -> Claim:
    return Claim(
        claim_id=content_id(
            'claim',
            {
                'capability_id': capability_id,
                'statement': statement,
                'evidence': list(evidence),
            },
        ),
        claim_type='observed-artifact',
        disposition='observed',
        statement=statement,
        evidence=evidence,
        authority=authority,
    )


def _bound_ids(context: CapabilityContext, name: str) -> tuple[str, ...]:
    bindings = dict(context.input_bindings)
    ids = bindings.get(name)
    if ids is not None:
        return ids
    value = context.input_payload.get(name)
    if isinstance(value, str) and value:
        return (value,)
    if isinstance(value, list) and all(
        isinstance(item, str) and item for item in value
    ):
        return tuple(value)
    return ()


def _artifact_reference(
    context: CapabilityContext, artifact_id: str
) -> dict[str, str]:
    ref = context.artifacts.ref(artifact_id)
    return {
        'kind': 'artifact',
        'artifact_id': artifact_id,
        'sha256': ref.content_sha256,
    }


def _string_list(
    value: object, field: str, *, required: bool = True
) -> tuple[str, ...]:
    if value is None and not required:
        return ()
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise CapabilityInputError(f'{field} must be a string array')
    if required and not value:
        raise CapabilityInputError(f'{field} must be a non-empty string array')
    if len(value) != len(set(value)):
        raise CapabilityInputError(f'{field} must not contain duplicates')
    return tuple(value)


def _required_object(
    context: CapabilityContext, field: str
) -> dict[str, object]:
    value = context.input_payload.get(field)
    if not isinstance(value, dict) or not value:
        raise CapabilityInputError(f'{field} must be a non-empty object')
    return dict(value)


def _external_contract(context: CapabilityContext) -> CapabilityResult:
    capability_id = 'evidence.external-contract'
    allowed = {
        'contract_kind',
        'subject',
        'version',
        'source',
        'applicability',
        'facts',
        'effects',
        'missing_effects',
    }
    unknown = sorted(set(context.input_payload) - allowed)
    if unknown:
        raise CapabilityInputError(
            'external contract contains unknown fields: ' + ', '.join(unknown)
        )
    contract_kind = context.text('contract_kind')
    if contract_kind not in {'public-api', 'header-summary', 'manual-fact'}:
        raise CapabilityInputError(
            'contract_kind must be public-api, header-summary or manual-fact'
        )
    subject = context.text('subject')
    version = context.text('version')
    source = _required_object(context, 'source')
    source_type = source.get('type')
    source_reference = source.get('reference')
    if source_type not in {'public-api', 'header', 'manual'}:
        raise CapabilityInputError(
            'external source type must be public-api, header or manual'
        )
    if not isinstance(source_reference, str) or not source_reference:
        raise CapabilityInputError('external source reference is required')
    applicability = _required_object(context, 'applicability')
    target = applicability.get('target')
    if not isinstance(target, str) or not target:
        raise CapabilityInputError('external applicability target is required')
    facts = _required_object(context, 'facts')
    effects = _required_object(context, 'effects')
    raw_missing = context.input_payload.get('missing_effects')
    if raw_missing is None:
        raise CapabilityInputError(
            'missing_effects must be explicitly provided, including when empty'
        )
    missing_effects = _string_list(
        raw_missing, 'missing_effects', required=False
    )
    payload = {
        'schema_version': 1,
        'kind': 'external-contract',
        'provenance': 'external',
        'status': 'observed' if not missing_effects else 'unknown',
        'contract_kind': contract_kind,
        'subject': subject,
        'version': version,
        'source': {
            'type': source_type,
            'reference': source_reference,
        },
        'applicability': applicability,
        'facts': facts,
        'effects': effects,
        'missing_effects': list(missing_effects),
    }
    ref = context.artifacts.put_json(
        'external-contract',
        'external-contract-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        parameters={
            'contract_kind': contract_kind,
            'subject': subject,
            'version': version,
            'applicability_target': target,
        },
    )
    gaps = ()
    if missing_effects:
        gaps = (
            _gap(
                capability_id=capability_id,
                code='external-contract-effects-missing',
                statement=(
                    'External contract does not declare all effects: '
                    + ', '.join(missing_effects)
                ),
                evidence=(ref.artifact_id,),
                required_for=context.session.policy.objective_ids,
            ),
        )
    return CapabilityResult(
        capability_id=capability_id,
        status='incomplete' if gaps else 'ok',
        artifacts=(ref,),
        claims=(
            _claim(
                capability_id=capability_id,
                statement=f'external contract supplied for {subject}@{version}',
                evidence=(ref.artifact_id,),
                authority='agent_assertion',
            ),
        ),
        gaps=gaps,
    )


def _inventory(context: CapabilityContext) -> CapabilityResult:
    capability_id = 'frontend.inventory'
    raw_path = context.input_payload.get('path')
    if raw_path is None:
        raw_path = context.session.scope_paths[0]
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError('path must be a non-empty string')
    path = context.path(raw_path, allow_directory=True, require_scope=True)
    target = descriptor_from_path(
        path,
        project_root=context.project_root,
        target_id=context.input_payload.get('target_id'),
        language=str(context.input_payload.get('language') or 'auto'),
    )
    inventory = build_inventory(
        target,
        project_root=context.project_root,
        max_files=context.integer('max_files', default=10_000),
        max_bytes=context.integer('max_bytes', default=128 * 1024 * 1024),
    )
    payload = inventory.to_dict(context.project_root)
    ref = context.artifacts.put_json(
        'inventory',
        'inventory-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        parameters={
            'path': path.relative_to(context.project_root).as_posix(),
            'max_files': context.integer('max_files', default=10_000),
            'max_bytes': context.integer(
                'max_bytes', default=128 * 1024 * 1024
            ),
        },
    )
    gaps = ()
    if inventory.truncated:
        gaps = (
            _gap(
                capability_id=capability_id,
                code='inventory-truncated',
                statement='inventory budget prevented complete source coverage',
                evidence=(ref.artifact_id,),
            ),
        )
    return CapabilityResult(
        capability_id=capability_id,
        status='incomplete' if gaps else 'ok',
        artifacts=(ref,),
        claims=(
            _claim(
                capability_id=capability_id,
                statement=f'inventory observed {len(inventory.entries)} files',
                evidence=(ref.artifact_id,),
            ),
        ),
        gaps=gaps,
        diagnostics=inventory.diagnostics,
    )


def _kernel_discover(context: CapabilityContext) -> CapabilityResult:
    capability_id = 'frontend.kernel-discover'
    inventory_id = context.text('inventory_artifact')
    inventory = _inventory_from_payload(
        _payload(context, inventory_id), project_root=context.project_root
    )
    discovery = discover_kernels(inventory, project_root=context.project_root)
    payload = discovery.to_dict(context.project_root)
    ref = context.artifacts.put_json(
        'kernel-discovery',
        'kernel-discovery-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=(inventory_id,),
        parameters={'inventory_artifact': inventory_id},
    )
    gaps = tuple(
        _gap(
            capability_id=capability_id,
            code='kernel-discovery-diagnostic',
            statement=str(item.get('reason') or 'kernel discovery diagnostic'),
            evidence=(ref.artifact_id, inventory_id),
            severity='warning',
        )
        for item in payload['diagnostics']
        if isinstance(item, dict)
    )
    return CapabilityResult(
        capability_id=capability_id,
        status='incomplete' if gaps else 'ok',
        artifacts=(ref,),
        claims=(
            _claim(
                capability_id=capability_id,
                statement=f'observed {len(discovery.variants)} kernel variants',
                evidence=(ref.artifact_id, inventory_id),
            ),
        ),
        gaps=gaps,
        diagnostics=tuple(payload['diagnostics']),
    )


def _ast_build(context: CapabilityContext) -> CapabilityResult:
    capability_id = 'frontend.ast-build'
    raw_source = context.input_payload.get('source')
    if raw_source is None:
        raw_source = context.session.scope_paths[0]
    if not isinstance(raw_source, str) or not raw_source:
        raise ValueError('source must be a non-empty string')
    source = context.path(raw_source, allow_directory=False, require_scope=True)
    profile = load_locked_header_profile(
        context.project_root / context.session.identity.profile_path
    )
    compile_database = context.input_payload.get('compile_database')
    normalized_command = context.input_payload.get('normalized_command')
    compile_path = (
        context.path(compile_database, require_scope=False)
        if isinstance(compile_database, str)
        else None
    )
    command_path = (
        context.path(normalized_command, require_scope=False)
        if isinstance(normalized_command, str)
        else None
    )
    entry = context.input_payload.get('entry')
    if entry is not None and not isinstance(entry, str):
        raise ValueError('entry must be a string when provided')
    bundle = prepare_ast_artifact(
        project_root=context.project_root,
        source=source,
        profile=profile,
        entry=entry,
        compile_database=compile_path,
        normalized_command=command_path,
    )
    manifest = json.loads(bundle.manifest.read_text(encoding='utf-8'))
    ast_payload = json.loads(bundle.ast.read_text(encoding='utf-8'))
    command_payload = json.loads(
        (bundle.directory / 'normalized-command.json').read_text(
            encoding='utf-8'
        )
    )
    diagnostics = bundle.directory.joinpath('clang-diagnostics.txt').read_text(
        encoding='utf-8'
    )
    payload = {
        'manifest': manifest,
        'ast': ast_payload,
        'normalized_command': command_payload,
        'diagnostics': diagnostics,
    }
    ref = context.artifacts.put_json(
        'ast',
        'generic-ast-manifest-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        parameters={
            'source': source.relative_to(context.project_root).as_posix(),
            'entry': entry,
        },
    )
    gaps = ()
    if diagnostics.strip():
        gaps = (
            _gap(
                capability_id=capability_id,
                code='clang-diagnostics',
                statement='Clang emitted diagnostics while producing the AST',
                evidence=(ref.artifact_id,),
                severity='warning',
            ),
        )
    return CapabilityResult(
        capability_id=capability_id,
        status='incomplete' if gaps else 'ok',
        artifacts=(ref,),
        claims=(
            _claim(
                capability_id=capability_id,
                statement='normalized Clang AST artifact was produced',
                evidence=(ref.artifact_id,),
            ),
        ),
        gaps=gaps,
    )


def _semantic(context: CapabilityContext) -> CapabilityResult:
    capability_id = 'frontend.semantic'
    ast_id = context.text('ast_artifact')
    payload = _payload(context, ast_id)
    ast_payload = payload.get('ast')
    if not isinstance(ast_payload, dict):
        raise ValueError('AST artifact payload is missing ast')
    unit = AstUnit.from_dict(ast_payload)
    entry = context.input_payload.get('entry')
    if entry is not None and not isinstance(entry, str):
        raise ValueError('entry must be a string when provided')
    semantic = analyze_ast_unit(
        unit,
        project_root=context.project_root,
        entry=entry,
    )
    ref = context.artifacts.put_json(
        'semantic',
        'clang-semantic-facts-v1',
        semantic,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=(ast_id,),
        parameters={'ast_artifact': ast_id, 'entry': entry},
    )
    gaps = tuple(
        _gap(
            capability_id=capability_id,
            code=str(item.get('code') or 'semantic-gap'),
            statement=str(
                item.get('message') or 'semantic analysis is incomplete'
            ),
            evidence=(ref.artifact_id, ast_id),
        )
        for item in semantic.get('gaps', [])
        if isinstance(item, dict)
    )
    return CapabilityResult(
        capability_id=capability_id,
        status='incomplete' if gaps else 'ok',
        artifacts=(ref,),
        claims=(
            _claim(
                capability_id=capability_id,
                statement='semantic facts were derived from normalized AST',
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


def _semantic_lower(context: CapabilityContext) -> CapabilityResult:
    capability_id = 'modeling.semantic-lower'
    ast_id = context.text('ast_artifact')
    payload = _payload(context, ast_id)
    ast_payload = payload.get('ast')
    if not isinstance(ast_payload, dict):
        raise ValueError('AST artifact payload is missing ast')
    entry = context.text('entry')
    entry_type = context.input_payload.get('entry_type')
    target_dtype = context.input_payload.get('target_dtype')
    if entry_type is not None and not isinstance(entry_type, str):
        raise ValueError('entry_type must be a string when provided')
    if target_dtype is not None and not isinstance(target_dtype, str):
        raise ValueError('target_dtype must be a string when provided')
    unit = AstUnit.from_dict(ast_payload)
    semantic = analyze_semantic_ast(
        unit,
        project_root=context.project_root,
        entry=entry,
        entry_type=entry_type,
        target_dtype=target_dtype,
    )
    ref = context.artifacts.put_json(
        'semantic-model',
        'generic-kernel-semantic-model-v1',
        semantic,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=(ast_id,),
        parameters={
            'ast_artifact': ast_id,
            'entry': entry,
            'entry_type': entry_type,
            'target_dtype': target_dtype,
        },
    )
    gaps = tuple(
        _gap(
            capability_id=capability_id,
            code=str(item.get('code') or 'semantic-lowering-gap'),
            statement=str(
                item.get('message') or 'semantic lowering remains incomplete'
            ),
            evidence=(ref.artifact_id, ast_id),
        )
        for item in semantic.get('gaps', [])
        if isinstance(item, dict)
    )
    return CapabilityResult(
        capability_id=capability_id,
        status='incomplete' if gaps else 'ok',
        artifacts=(ref,),
        claims=(
            _claim(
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


def _dependency_graph(context: CapabilityContext) -> CapabilityResult:
    capability_id = 'modeling.dependency-graph'
    candidate_id = context.text('candidate_artifact')
    model_ids = context.input_payload.get('model_artifacts', [])
    selection_ids = context.input_payload.get('selection_artifacts', [])
    if not isinstance(model_ids, list) or not all(
        isinstance(item, str) and item for item in model_ids
    ):
        raise CapabilityInputError('model_artifacts must be a string array')
    if not isinstance(selection_ids, list) or not all(
        isinstance(item, str) and item for item in selection_ids
    ):
        raise CapabilityInputError('selection_artifacts must be a string array')
    candidate_payload = _payload(context, candidate_id)
    if not isinstance(candidate_payload.get('candidates'), list):
        raise CapabilityInputError(
            'candidate artifact must contain a candidates array'
        )
    model_payloads = [_payload(context, item) for item in model_ids]
    selection_payloads = [_payload(context, item) for item in selection_ids]
    input_ids = (candidate_id, *model_ids, *selection_ids)
    with tempfile.TemporaryDirectory(
        prefix='.dependency-inputs.',
        dir=context.project_root / '.workspace',
    ) as temporary:
        temporary_root = Path(temporary)

        def materialize(index: int, value: dict[str, object]) -> Path:
            path = temporary_root / f'{index}.json'
            path.write_text(
                json.dumps(value, ensure_ascii=False, sort_keys=True),
                encoding='utf-8',
            )
            return path

        candidate_path = materialize(0, candidate_payload)
        model_paths = tuple(
            materialize(index + 1, value)
            for index, value in enumerate(model_payloads)
        )
        selection_paths = tuple(
            materialize(index + 1 + len(model_payloads), value)
            for index, value in enumerate(selection_payloads)
        )
        graph = _graph_payload(
            root_path=candidate_path,
            model_paths=model_paths,
            selection_paths=selection_paths,
            project_root=context.project_root,
        )
    artifact_refs = {
        artifact_id: {
            'kind': 'artifact',
            'artifact_id': artifact_id,
            'sha256': context.artifacts.ref(artifact_id).content_sha256,
        }
        for artifact_id in input_ids
    }
    graph['input_refs'] = list(artifact_refs.values())
    model_path_to_artifact = {
        path.resolve()
        .relative_to(context.project_root.resolve())
        .as_posix(): artifact_id
        for path, artifact_id in zip(model_paths, model_ids, strict=True)
    }
    for node in graph.get('nodes', []):
        if not isinstance(node, dict):
            continue
        model_refs = node.get('model_refs')
        if not isinstance(model_refs, list):
            continue
        rewritten: list[dict[str, object]] = []
        for model_ref in model_refs:
            if not isinstance(model_ref, dict):
                continue
            artifact_id = model_path_to_artifact.get(str(model_ref.get('path')))
            if artifact_id is None:
                rewritten.append(model_ref)
                continue
            rewritten_ref = {
                key: value
                for key, value in model_ref.items()
                if key not in {'path', 'sha256'}
            }
            rewritten_ref.update(artifact_refs[artifact_id])
            rewritten.append(rewritten_ref)
        node['model_refs'] = rewritten
    ref = context.artifacts.put_json(
        'dependency-graph',
        'dependency-graph-manifest-v1',
        graph,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=input_ids,
        parameters={
            'candidate_artifact': candidate_id,
            'model_artifacts': model_ids,
            'selection_artifacts': selection_ids,
        },
    )
    gaps = tuple(
        _gap(
            capability_id=capability_id,
            code=str(item.get('code') or 'dependency-gap'),
            statement=str(
                item.get('message') or 'dependency graph is incomplete'
            ),
            evidence=(ref.artifact_id, *input_ids),
        )
        for item in graph.get('gaps', [])
        if isinstance(item, dict)
    )
    return CapabilityResult(
        capability_id=capability_id,
        status='incomplete' if gaps else 'ok',
        artifacts=(ref,),
        claims=(
            _claim(
                capability_id=capability_id,
                statement='dependency graph was materialized from explicit artifacts',
                evidence=(ref.artifact_id, *input_ids),
            ),
        ),
        gaps=gaps,
    )


def _boundary_contracts(context: CapabilityContext) -> CapabilityResult:
    capability_id = 'analysis.boundary-contracts'
    semantic_id = context.text('semantic_artifact')
    semantic_payload = _payload(context, semantic_id)
    if not isinstance(
        semantic_payload.get('analysis_format'), str
    ) and not isinstance(semantic_payload.get('kernel_model'), dict):
        raise CapabilityInputError(
            'semantic artifact must contain a kernel model or analysis format'
        )
    contracts, graph_gaps = _extract_contracts(
        semantic_payload, semantic_path=context.project_root
    )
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
    ref = context.artifacts.put_json(
        'boundary-contracts',
        'boundary-contracts-manifest-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=(semantic_id,),
        parameters={'semantic_artifact': semantic_id},
    )
    gaps = tuple(
        _gap(
            capability_id=capability_id,
            code=str(item.get('code') or 'boundary-contract-gap'),
            statement=str(
                item.get('message')
                or 'boundary contract extraction is incomplete'
            ),
            evidence=(ref.artifact_id, semantic_id),
        )
        for item in graph_gaps
        if isinstance(item, dict)
    )
    return CapabilityResult(
        capability_id=capability_id,
        status='incomplete' if gaps else 'ok',
        artifacts=(ref,),
        claims=(
            _claim(
                capability_id=capability_id,
                statement='boundary contracts were derived from semantic evidence',
                evidence=(ref.artifact_id, semantic_id),
            ),
        ),
        gaps=gaps,
    )


def _symbolic_paths(context: CapabilityContext) -> CapabilityResult:
    capability_id = 'analysis.symbolic-paths'
    semantic_id = context.text('semantic_artifact')
    contract_id = context.text('contracts_artifact')
    semantic_payload = _payload(context, semantic_id)
    contract_payload = _payload(context, contract_id)
    _require_artifact_binding(contract_payload, 'semantic', semantic_id)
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
    paths, gaps, branch_count, explored_branch_count = _build_paths(
        model=model,
        contracts=contract_values,
        upstream_gaps=upstream_gaps,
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
    ref = context.artifacts.put_json(
        'symbolic-paths',
        'symbolic-paths-manifest-v1',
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
        _gap(
            capability_id=capability_id,
            code=str(item.get('code') or 'symbolic-path-gap'),
            statement=str(
                item.get('message') or 'symbolic path exploration is incomplete'
            ),
            evidence=(ref.artifact_id, semantic_id, contract_id),
        )
        for item in gaps
        if isinstance(item, dict)
    )
    return CapabilityResult(
        capability_id=capability_id,
        status='incomplete' if result_gaps else 'ok',
        artifacts=(ref,),
        claims=(
            _claim(
                capability_id=capability_id,
                statement='symbolic paths were derived from semantic and boundary artifacts',
                evidence=(ref.artifact_id, semantic_id, contract_id),
            ),
        ),
        gaps=result_gaps,
    )


def _generic_proof(context: CapabilityContext) -> CapabilityResult:
    capability_id = 'analysis.generic-proof'
    semantic_id = context.text('semantic_artifact')
    contract_id = context.text('contracts_artifact')
    paths_id = context.text('paths_artifact')
    semantic_payload = _payload(context, semantic_id)
    contract_payload = _payload(context, contract_id)
    paths_payload = _payload(context, paths_id)
    _require_artifact_binding(contract_payload, 'semantic', semantic_id)
    _require_artifact_binding(paths_payload, 'semantic', semantic_id)
    _require_artifact_binding(paths_payload, 'contracts', contract_id)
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
    with tempfile.TemporaryDirectory(
        prefix='.proof-inputs.',
        dir=context.project_root / '.workspace',
    ) as temporary:
        root = Path(temporary)
        semantic_path = root / 'semantic.json'
        contract_directory = root / 'contracts'
        paths_directory = root / 'paths'
        contract_bundle = BoundaryContractBundle(
            contract_id=contract_id,
            directory=contract_directory,
            manifest=contract_directory / 'manifest.json',
            manifest_sha256=contract_ref.content_sha256,
            record_sha256=contract_ref.content_sha256,
            contract_count=len(contract_payload['contracts']),
            observed_count=sum(
                isinstance(item, dict) and item.get('status') == 'observed'
                for item in contract_payload['contracts']
            ),
            unknown_count=sum(
                isinstance(item, dict) and item.get('status') == 'unknown'
                for item in contract_payload['contracts']
            ),
            gap_count=len(contract_payload['gaps']),
            readiness=str(contract_payload.get('readiness') or 'with_gaps'),
        )
        paths_bundle = SymbolicPathBundle(
            path_id=paths_id,
            directory=paths_directory,
            manifest=paths_directory / 'manifest.json',
            manifest_sha256=paths_ref.content_sha256,
            record_sha256=paths_ref.content_sha256,
            path_count=len(paths_payload['paths']),
            branch_count=int(path_coverage.get('branch_count', 0)),
            explored_branch_count=int(
                path_coverage.get('explored_branch_count', 0)
            ),
            blocker_count=len(paths_payload['gaps']),
            gap_count=len(paths_payload['gaps']),
            readiness=str(paths_payload.get('readiness') or 'with_gaps'),
        )
        contract_bundle.directory.mkdir()
        paths_bundle.directory.mkdir()
        semantic_path.write_text(
            json.dumps(semantic_payload, ensure_ascii=False, sort_keys=True),
            encoding='utf-8',
        )
        (contract_bundle.directory / 'boundary-contracts.json').write_text(
            json.dumps(contract_payload, ensure_ascii=False, sort_keys=True),
            encoding='utf-8',
        )
        (paths_bundle.directory / 'symbolic-paths.json').write_text(
            json.dumps(paths_payload, ensure_ascii=False, sort_keys=True),
            encoding='utf-8',
        )
        proof = _build_proof(
            semantic_path=semantic_path,
            semantic_ref=semantic_ref_payload,
            contracts=contract_bundle,
            paths=paths_bundle,
        )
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
    ref = context.artifacts.put_json(
        'generic-proof',
        'generic-proof-manifest-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=(semantic_id, contract_id, paths_id),
        parameters={
            'semantic_artifact': semantic_id,
            'contracts_artifact': contract_id,
            'paths_artifact': paths_id,
        },
    )
    result_gaps = tuple(
        _gap(
            capability_id=capability_id,
            code=str(item.get('code') or 'proof-obligation-blocked'),
            statement=str(
                item.get('message') or 'generic proof obligation is unresolved'
            ),
            evidence=(ref.artifact_id, semantic_id, contract_id, paths_id),
            recovery_obligations=(
                _proof_recovery(
                    str(item.get('code') or 'proof-obligation-blocked')
                ),
            ),
        )
        for item in proof.get('blockers', [])
        if isinstance(item, dict)
    )
    return CapabilityResult(
        capability_id=capability_id,
        status='incomplete' if result_gaps else 'ok',
        artifacts=(ref,),
        claims=(
            _claim(
                capability_id=capability_id,
                statement=f'generic proof result is {proof["result"]}',
                evidence=(ref.artifact_id, semantic_id, contract_id, paths_id),
            ),
        ),
        gaps=result_gaps,
    )


def _generic_report(context: CapabilityContext) -> CapabilityResult:
    capability_id = 'report.generic-analysis'
    contract_id = context.text('contracts_artifact')
    paths_id = context.text('paths_artifact')
    proof_id = context.text('proof_artifact')
    contract_payload = _payload(context, contract_id)
    paths_payload = _payload(context, paths_id)
    proof_payload = _payload(context, proof_id)
    _require_artifact_binding(proof_payload, 'contracts', contract_id)
    _require_artifact_binding(proof_payload, 'paths', paths_id)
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
    _require_artifact_binding(contract_payload, 'semantic', semantic_id)
    _require_artifact_binding(paths_payload, 'semantic', semantic_id)
    _require_artifact_binding(paths_payload, 'contracts', contract_id)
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
    path_coverage = paths_payload.get('coverage')
    if not isinstance(path_coverage, dict):
        raise CapabilityInputError(
            'symbolic paths artifact must contain coverage metadata'
        )
    with tempfile.TemporaryDirectory(
        prefix='.report-inputs.',
        dir=context.project_root / '.workspace',
    ) as temporary:
        root = Path(temporary)
        contract_directory = root / 'contracts'
        paths_directory = root / 'paths'
        proof_directory = root / 'proof'
        contract_bundle = BoundaryContractBundle(
            contract_id=contract_id,
            directory=contract_directory,
            manifest=contract_directory / 'manifest.json',
            manifest_sha256=contract_ref.content_sha256,
            record_sha256=contract_ref.content_sha256,
            contract_count=len(contract_payload['contracts']),
            observed_count=sum(
                isinstance(item, dict) and item.get('status') == 'observed'
                for item in contract_payload['contracts']
            ),
            unknown_count=sum(
                isinstance(item, dict) and item.get('status') == 'unknown'
                for item in contract_payload['contracts']
            ),
            gap_count=len(contract_payload['gaps']),
            readiness=str(contract_payload.get('readiness') or 'with_gaps'),
        )
        path_bundle = SymbolicPathBundle(
            path_id=paths_id,
            directory=paths_directory,
            manifest=paths_directory / 'manifest.json',
            manifest_sha256=paths_ref.content_sha256,
            record_sha256=paths_ref.content_sha256,
            path_count=len(paths_payload['paths']),
            branch_count=int(path_coverage.get('branch_count', 0)),
            explored_branch_count=int(
                path_coverage.get('explored_branch_count', 0)
            ),
            blocker_count=len(paths_payload['gaps']),
            gap_count=len(paths_payload['gaps']),
            readiness=str(paths_payload.get('readiness') or 'with_gaps'),
        )
        proof_bundle = GenericProofBundle(
            proof_id=proof_id,
            directory=proof_directory,
            manifest=proof_directory / 'manifest.json',
            manifest_sha256=proof_ref.content_sha256,
            record_sha256=proof_ref.content_sha256,
            result=str(proof_payload.get('result') or 'unknown'),
            eligible=bool(proof_payload.get('eligible', False)),
            obligation_count=len(proof_payload['obligations']),
            blocker_count=len(proof_payload['blockers']),
        )
        for directory in (
            contract_bundle.directory,
            path_bundle.directory,
            proof_bundle.directory,
        ):
            directory.mkdir()
        (contract_bundle.directory / 'boundary-contracts.json').write_text(
            json.dumps(contract_payload, ensure_ascii=False, sort_keys=True),
            encoding='utf-8',
        )
        (path_bundle.directory / 'symbolic-paths.json').write_text(
            json.dumps(paths_payload, ensure_ascii=False, sort_keys=True),
            encoding='utf-8',
        )
        (proof_bundle.directory / 'generic-proof.json').write_text(
            json.dumps(proof_payload, ensure_ascii=False, sort_keys=True),
            encoding='utf-8',
        )
        report = _report_record(
            project_root=context.project_root,
            contracts=contract_bundle,
            paths=path_bundle,
            proof=proof_bundle,
        )
        markdown = _markdown(report)
    payload = {
        'schema_version': 1,
        'format': 'generic-kernel-analysis-report-v1',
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
        },
    }
    ref = context.artifacts.put_json(
        'generic-report',
        'generic-kernel-analysis-report-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=(contract_id, paths_id, proof_id),
        parameters={
            'contracts_artifact': contract_id,
            'paths_artifact': paths_id,
            'proof_artifact': proof_id,
        },
    )
    blockers = report.get('blockers', [])
    result_gaps = tuple(
        _gap(
            capability_id=capability_id,
            code=str(item.get('code') or 'report-blocker'),
            statement=str(item.get('message') or 'report contains a blocker'),
            evidence=(ref.artifact_id, contract_id, paths_id, proof_id),
        )
        for item in blockers
        if isinstance(item, dict)
    )
    return CapabilityResult(
        capability_id=capability_id,
        status='incomplete' if result_gaps else 'ok',
        artifacts=(ref,),
        claims=(
            _claim(
                capability_id=capability_id,
                statement=f'generic report result is {report["result"]}',
                evidence=(ref.artifact_id, contract_id, paths_id, proof_id),
            ),
        ),
        gaps=result_gaps,
    )


def _evidence_conflict(context: CapabilityContext) -> CapabilityResult:
    capability_id = 'evidence.conflict'
    source_artifacts = _bound_ids(context, 'source_artifacts')
    if len(source_artifacts) < 2:
        raise CapabilityInputError(
            'evidence conflict needs at least two source artifacts'
        )
    source_claims = _string_list(
        context.input_payload.get('source_claims'),
        'source_claims',
        required=False,
    )
    unknown_claims = sorted(set(source_claims) - set(context.session.claim_ids))
    if unknown_claims:
        raise CapabilityInputError(
            'source_claims must reference claims in this session: '
            + ', '.join(unknown_claims)
        )
    conflict_type = context.text('conflict_type')
    domain = context.text('domain', default='generic')
    if domain not in {
        'generic',
        'integer-range',
        'loop',
        'memory',
        'launch',
        'dependency',
    }:
        raise CapabilityInputError('conflict domain is invalid')
    statement = context.text('statement')
    locations_value = context.input_payload.get('locations', [])
    if not isinstance(locations_value, list) or not all(
        isinstance(item, dict) for item in locations_value
    ):
        raise CapabilityInputError('locations must be an object array')
    observations_value = context.input_payload.get('observations', [])
    if not isinstance(observations_value, list) or not all(
        isinstance(item, dict) for item in observations_value
    ):
        raise CapabilityInputError('observations must be an object array')
    conflict = EvidenceConflict(
        conflict_id=content_id(
            'conflict',
            {
                'type': conflict_type,
                'domain': domain,
                'statement': statement,
                'source_artifacts': list(source_artifacts),
                'source_claims': list(source_claims),
                'locations': locations_value,
                'observations': observations_value,
            },
        ),
        conflict_type=conflict_type,
        statement=statement,
        source_artifacts=source_artifacts,
        domain=domain,
        source_claims=source_claims,
        locations=tuple(dict(item) for item in locations_value),
        observations=tuple(dict(item) for item in observations_value),
    )
    payload = conflict.to_dict()
    payload['sources'] = [
        _artifact_reference(context, artifact_id)
        for artifact_id in source_artifacts
    ]
    ref = context.artifacts.put_json(
        'evidence-conflict',
        'evidence-conflict-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=source_artifacts,
        parameters={
            'conflict_type': conflict_type,
            'domain': domain,
            'source_claims': list(source_claims),
        },
    )
    gap = _gap(
        capability_id=capability_id,
        code='evidence-conflict-unresolved',
        statement=statement,
        evidence=(ref.artifact_id, *source_artifacts, *source_claims),
        required_for=context.session.policy.objective_ids,
        recovery_obligations=(_conflict_recovery(),),
    )
    return CapabilityResult(
        capability_id=capability_id,
        status='incomplete',
        artifacts=(ref,),
        claims=(
            _claim(
                capability_id=capability_id,
                statement=f'unresolved evidence conflict: {conflict_type}',
                evidence=(ref.artifact_id, *source_artifacts),
            ),
        ),
        gaps=(gap,),
    )


def _evidence_reconcile(context: CapabilityContext) -> CapabilityResult:
    capability_id = 'evidence.reconcile'
    conflict_id = context.text('conflict_artifact')
    conflict_payload = _payload(context, conflict_id)
    try:
        conflict = EvidenceConflict.from_dict(conflict_payload)
    except ContractError as error:
        raise ArtifactIntegrityError(
            f'conflict artifact is invalid: {conflict_id}'
        ) from error
    if conflict.resolution_state != 'unresolved':
        raise CapabilityInputError('conflict is already resolved')
    evidence_artifacts = _bound_ids(context, 'evidence_artifacts')
    if not evidence_artifacts:
        raise CapabilityInputError(
            'reconciliation needs at least one evidence artifact'
        )
    resolution_state = context.text('resolution_state')
    if resolution_state not in {'resolved', 'dismissed'}:
        raise CapabilityInputError(
            'resolution_state must be resolved or dismissed'
        )
    statement = context.text('statement')
    reconciliation = EvidenceReconciliation(
        reconciliation_id=content_id(
            'reconciliation',
            {
                'conflict_artifact': conflict_id,
                'resolution_state': resolution_state,
                'statement': statement,
                'evidence_artifacts': list(evidence_artifacts),
            },
        ),
        conflict_artifact=conflict_id,
        resolution_state=resolution_state,
        statement=statement,
        evidence_artifacts=evidence_artifacts,
        domain=conflict.domain,
    )
    payload = reconciliation.to_dict()
    payload['conflict'] = _artifact_reference(context, conflict_id)
    payload['evidence'] = [
        _artifact_reference(context, artifact_id)
        for artifact_id in evidence_artifacts
    ]
    ref = context.artifacts.put_json(
        'evidence-reconciliation',
        'evidence-reconciliation-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=(conflict_id, *evidence_artifacts),
        parameters={
            'conflict_artifact': conflict_id,
            'resolution_state': resolution_state,
            'domain': conflict.domain,
        },
    )
    return CapabilityResult(
        capability_id=capability_id,
        status='ok',
        artifacts=(ref,),
        claims=(
            _claim(
                capability_id=capability_id,
                statement=f'evidence conflict is {resolution_state}',
                evidence=(ref.artifact_id, conflict_id, *evidence_artifacts),
            ),
        ),
    )


def _evidence_review(context: CapabilityContext) -> CapabilityResult:
    capability_id = 'evidence.review'
    reviewed_artifacts = _bound_ids(context, 'reviewed_artifacts')
    if not reviewed_artifacts:
        raise CapabilityInputError('review needs at least one artifact')
    reviewer_id = context.text('reviewer_id')
    statement = context.text('statement')
    disposition = context.text('disposition', default='noted')
    if disposition not in {'affirmed', 'questioned', 'noted'}:
        raise CapabilityInputError(
            'disposition must be affirmed, questioned or noted'
        )
    questions = _string_list(
        context.input_payload.get('questions'),
        'questions',
        required=False,
    )
    payload = {
        'schema_version': 1,
        'reviewer_id': reviewer_id,
        'disposition': disposition,
        'statement': statement,
        'questions': list(questions),
        'reviewed': [
            _artifact_reference(context, artifact_id)
            for artifact_id in reviewed_artifacts
        ],
    }
    ref = context.artifacts.put_json(
        'evidence-review',
        'evidence-review-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=reviewed_artifacts,
        parameters={
            'reviewer_id': reviewer_id,
            'disposition': disposition,
        },
    )
    return CapabilityResult(
        capability_id=capability_id,
        status='ok',
        artifacts=(ref,),
        claims=(
            _claim(
                capability_id=capability_id,
                statement=f'optional evidence review is {disposition}',
                evidence=(ref.artifact_id, *reviewed_artifacts),
            ),
        ),
    )


def _acceptance(context: CapabilityContext) -> CapabilityResult:
    capability_id = 'analysis.acceptance'
    proof_id = context.text('proof_artifact')
    report_id = context.input_payload.get('report_artifact')
    if report_id is not None and (
        not isinstance(report_id, str) or not report_id
    ):
        raise CapabilityInputError('report_artifact must be a non-empty string')
    conflict_ids = _bound_ids(context, 'conflict_artifacts')
    reconciliation_ids = _bound_ids(context, 'reconciliation_artifacts')
    proof_payload = _payload(context, proof_id)
    proof_ref = context.artifacts.ref(proof_id)
    proof_binding_ids: list[str] = []
    for field in ('semantic', 'contracts', 'paths'):
        reference = proof_payload.get(field)
        if not isinstance(reference, dict):
            raise CapabilityInputError(
                f'generic proof artifact lacks {field} binding'
            )
        binding_id = reference.get('artifact_id')
        if not isinstance(binding_id, str) or not binding_id:
            raise CapabilityInputError(
                f'generic proof {field} binding is invalid'
            )
        binding_ref = context.artifacts.ref(binding_id)
        if (
            reference.get('kind') != 'artifact'
            or reference.get('sha256') != binding_ref.content_sha256
        ):
            raise ArtifactIntegrityError(
                f'generic proof {field} binding does not match artifact'
            )
        proof_binding_ids.append(binding_id)
    if not set(proof_binding_ids).issubset(proof_ref.inputs):
        raise ArtifactIntegrityError(
            'generic proof bindings are missing from artifact lineage'
        )
    result = proof_payload.get('result')
    blockers = proof_payload.get('blockers')
    obligations = proof_payload.get('obligations')
    if result not in {
        'bug',
        'clean_reject',
        'supported_static',
        'unknown',
    }:
        raise CapabilityInputError(
            'generic proof result must be bug, clean_reject, '
            'supported_static or unknown'
        )
    if (
        result == 'supported_static'
        and proof_payload.get('eligible') is not True
    ):
        raise ArtifactIntegrityError(
            'generic proof result is supported_static but eligible is false'
        )
    if (result == 'unknown' and proof_payload.get('eligible') is True) or (
        result in {'bug', 'clean_reject'}
        and proof_payload.get('eligible') is not True
    ):
        raise ArtifactIntegrityError(
            'generic proof result and eligible flag do not match'
        )
    if not isinstance(blockers, list) or not all(
        isinstance(item, dict) for item in blockers
    ):
        raise CapabilityInputError('generic proof blockers must be objects')
    if not isinstance(obligations, list) or not all(
        isinstance(item, dict) for item in obligations
    ):
        raise CapabilityInputError('generic proof obligations must be objects')
    proof_gap_ids = gap_ids_from_records(proof_payload)
    expected_coverage = obligation_coverage(obligations)
    expected_unknown_classification = classify_unknown_blockers(
        str(result), blockers
    )
    expected_recovery_recommendations = proof_payload.get(
        'recovery_recommendations', recovery_recommendations(blockers)
    )
    if not isinstance(expected_recovery_recommendations, list):
        raise CapabilityInputError(
            'generic proof recovery_recommendations must be an array'
        )
    report_payload: dict[str, object] | None = None
    inputs = [proof_id, *conflict_ids, *reconciliation_ids]
    report_ref_payload: dict[str, object] | None = None
    if isinstance(report_id, str):
        report_payload = _payload(context, report_id)
        report_inputs = report_payload.get('inputs')
        proof_input = (
            report_inputs.get('proof')
            if isinstance(report_inputs, dict)
            else None
        )
        if (
            not isinstance(proof_input, dict)
            or proof_input.get('artifact_id') != proof_id
        ):
            raise CapabilityInputError(
                f'report artifact binding does not match {proof_id}'
            )
        report_record = report_payload.get('report')
        if (
            not isinstance(report_record, dict)
            or report_record.get('result') != result
        ):
            raise ArtifactIntegrityError(
                'report result does not match generic proof result'
            )
        if (
            report_record.get('gap_ids') != proof_gap_ids
            or report_record.get('obligation_coverage') != expected_coverage
            or report_record.get('unknown_classification')
            != expected_unknown_classification
            or report_record.get('recovery_recommendations')
            != expected_recovery_recommendations
        ):
            raise ArtifactIntegrityError(
                'report coverage does not match generic proof coverage'
            )
        report_ref = context.artifacts.ref(report_id)
        report_ref_payload = {
            'kind': 'artifact',
            'artifact_id': report_id,
            'sha256': report_ref.content_sha256,
        }
        inputs.append(report_id)
    formal_result = {
        'bug': 'BUG',
        'clean_reject': 'CLEAN_REJECT',
        'supported_static': 'SUPPORTED_STATIC',
        'unknown': 'UNKNOWN',
    }[result]
    conflicts: dict[str, EvidenceConflict] = {}
    for conflict_id in conflict_ids:
        conflict_payload = _payload(context, conflict_id)
        try:
            conflict = EvidenceConflict.from_dict(conflict_payload)
        except ContractError as error:
            raise ArtifactIntegrityError(
                f'conflict artifact is invalid: {conflict_id}'
            ) from error
        conflict_ref = context.artifacts.ref(conflict_id)
        if not set(conflict.source_artifacts).issubset(conflict_ref.inputs):
            raise ArtifactIntegrityError(
                f'conflict lineage is incomplete: {conflict_id}'
            )
        if conflict.resolution_state != 'unresolved':
            raise ArtifactIntegrityError(
                f'conflict artifact must remain unresolved: {conflict_id}'
            )
        conflicts[conflict_id] = conflict
    resolutions: dict[str, set[str]] = {}
    for reconciliation_id in reconciliation_ids:
        reconciliation_payload = _payload(context, reconciliation_id)
        try:
            reconciliation = EvidenceReconciliation.from_dict(
                reconciliation_payload
            )
        except ContractError as error:
            raise ArtifactIntegrityError(
                f'reconciliation artifact is invalid: {reconciliation_id}'
            ) from error
        if reconciliation.conflict_artifact not in conflicts:
            raise CapabilityInputError(
                'reconciliation must reference a supplied conflict artifact'
            )
        reconciliation_ref = context.artifacts.ref(reconciliation_id)
        expected_inputs = {
            reconciliation.conflict_artifact,
            *reconciliation.evidence_artifacts,
        }
        if not expected_inputs.issubset(reconciliation_ref.inputs):
            raise ArtifactIntegrityError(
                f'reconciliation lineage is incomplete: {reconciliation_id}'
            )
        resolutions.setdefault(reconciliation.conflict_artifact, set()).add(
            reconciliation.resolution_state
        )
    if formal_result == 'SUPPORTED_STATIC' and blockers:
        raise ArtifactIntegrityError(
            'generic proof claims supported_static with blockers'
        )
    effective_blockers: list[dict[str, object]] = []
    for item in blockers:
        blocker = dict(item)
        code = str(blocker.get('code') or 'proof-obligation-blocked')
        if not isinstance(blocker.get('gap_ids'), list):
            blocker['gap_ids'] = list(proof_gap_ids)
        if not isinstance(blocker.get('recovery_obligations'), list):
            blocker['recovery_obligations'] = [_proof_recovery(code).to_dict()]
        effective_blockers.append(blocker)
    conflict_blockers: list[dict[str, object]] = []
    for conflict_id, conflict in conflicts.items():
        states = resolutions.get(conflict_id, set())
        if len(states) > 1:
            conflict_blockers.append(
                {
                    'code': 'evidence-conflict-resolution-conflict',
                    'message': f'conflict has contradictory resolutions: {conflict_id}',
                    'gap_ids': [],
                    'recovery_obligations': [_conflict_recovery().to_dict()],
                }
            )
        elif not states:
            conflict_blockers.append(
                {
                    'code': 'evidence-conflict-unresolved',
                    'message': conflict.statement,
                    'gap_ids': [],
                    'recovery_obligations': [_conflict_recovery().to_dict()],
                }
            )
    effective_blockers.extend(conflict_blockers)
    if conflict_blockers and formal_result != 'UNKNOWN':
        formal_result = 'UNKNOWN'
    if formal_result == 'UNKNOWN' and not effective_blockers:
        effective_blockers.append(
            {
                'code': 'proof-result-unknown',
                'message': 'generic proof did not close all obligations',
                'gap_ids': list(proof_gap_ids),
                'recovery_obligations': [
                    _proof_recovery('proof-result-unknown').to_dict()
                ],
            }
        )
    acceptance_gap_ids = list(proof_gap_ids)
    unknown_classification = classify_unknown_blockers(
        formal_result, effective_blockers
    )
    acceptance_recovery_recommendations = recovery_recommendations(
        effective_blockers
    )
    evidence_provenance: list[dict[str, str]] = []
    for role, artifact_id in (
        ('proof', proof_id),
        ('semantic', proof_binding_ids[0]),
        ('contracts', proof_binding_ids[1]),
        ('paths', proof_binding_ids[2]),
    ):
        reference = context.artifacts.ref(artifact_id)
        evidence_provenance.append(
            provenance_reference(
                role=role,
                artifact_id=artifact_id,
                sha256=reference.content_sha256,
            )
        )
    if isinstance(report_id, str):
        evidence_provenance.append(
            provenance_reference(
                role='report',
                artifact_id=report_id,
                sha256=context.artifacts.ref(report_id).content_sha256,
            )
        )
    for role, artifact_ids in (
        ('conflict', conflict_ids),
        ('reconciliation', reconciliation_ids),
    ):
        for artifact_id in artifact_ids:
            evidence_provenance.append(
                provenance_reference(
                    role=role,
                    artifact_id=artifact_id,
                    sha256=context.artifacts.ref(artifact_id).content_sha256,
                )
            )
    payload = {
        'schema_version': 1,
        'objective_ids': list(context.session.policy.objective_ids),
        'result': formal_result,
        'proof': {
            'kind': 'artifact',
            'artifact_id': proof_id,
            'sha256': proof_ref.content_sha256,
        },
        'report': report_ref_payload,
        'conflicts': [
            _artifact_reference(context, artifact_id)
            for artifact_id in conflict_ids
        ],
        'reconciliations': [
            _artifact_reference(context, artifact_id)
            for artifact_id in reconciliation_ids
        ],
        'obligations': obligations,
        'blockers': effective_blockers,
        'gap_ids': acceptance_gap_ids,
        'obligation_coverage': expected_coverage,
        'evidence_provenance': evidence_provenance,
        'unknown_classification': unknown_classification,
        'recovery_recommendations': acceptance_recovery_recommendations,
        'reason': (
            'all declared proof obligations are closed'
            if formal_result == 'SUPPORTED_STATIC'
            else f'{len(effective_blockers)} proof obligations remain unresolved'
        ),
    }
    ref = context.artifacts.put_json(
        'acceptance',
        'acceptance-gate-v1',
        payload,
        tool_id=capability_id,
        tool_version=_TOOL_VERSION,
        environment_fingerprint=context.session.identity.environment_id,
        inputs=tuple(inputs),
        parameters={
            'proof_artifact': proof_id,
            'report_artifact': report_id,
            'conflict_artifacts': list(conflict_ids),
            'reconciliation_artifacts': list(reconciliation_ids),
            'objective_ids': list(context.session.policy.objective_ids),
        },
    )
    gaps = tuple(
        _gap(
            capability_id=capability_id,
            code=str(item.get('code') or 'acceptance-blocker'),
            statement=str(
                item.get('message') or 'acceptance obligation is unresolved'
            ),
            evidence=(
                ref.artifact_id,
                proof_id,
                *conflict_ids,
                *reconciliation_ids,
            ),
            required_for=context.session.policy.objective_ids,
            recovery_obligations=tuple(
                RecoveryObligation.from_dict(value)
                for value in item.get('recovery_obligations', [])
                if isinstance(value, dict)
            ),
        )
        for item in effective_blockers
    )
    return CapabilityResult(
        capability_id=capability_id,
        status='incomplete' if gaps else 'ok',
        artifacts=(ref,),
        claims=(
            _claim(
                capability_id=capability_id,
                statement=f'acceptance result is {formal_result}',
                evidence=(
                    ref.artifact_id,
                    proof_id,
                    *conflict_ids,
                    *reconciliation_ids,
                ),
            ),
        ),
        gaps=gaps,
    )


def register_frontend_capabilities(registry: Any) -> None:
    registry.register(
        CapabilityDescriptor(
            capability_id='evidence.external-contract',
            version='1',
            description='Record an explicitly supplied external API contract',
            produces=('external-contract',),
            outputs=(
                CapabilityOutputSpec(
                    'external-contract', ('external-contract-v1',)
                ),
            ),
            effects=('accept-external-evidence',),
            failure_modes=('blocked', 'incomplete', 'recoverable'),
        ),
        _external_contract,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='frontend.inventory',
            version='1',
            description='Inventory files in the current session scope',
            produces=('inventory',),
            outputs=(CapabilityOutputSpec('inventory', ('inventory-v1',)),),
            failure_modes=('blocked', 'incomplete', 'recoverable'),
        ),
        _inventory,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='frontend.kernel-discover',
            version='1',
            description='Discover Paddle registration variants from an inventory',
            consumes=('inventory',),
            produces=('kernel-discovery',),
            inputs=(
                CapabilityInputSpec(
                    'inventory_artifact',
                    ('inventory',),
                    ('inventory-v1',),
                ),
            ),
            outputs=(
                CapabilityOutputSpec(
                    'kernel-discovery', ('kernel-discovery-v1',)
                ),
            ),
            failure_modes=('blocked', 'incomplete', 'recoverable'),
        ),
        _kernel_discover,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='frontend.ast-build',
            version='1',
            description='Build a normalized Clang AST artifact',
            produces=('ast',),
            outputs=(
                CapabilityOutputSpec('ast', ('generic-ast-manifest-v1',)),
            ),
            effects=('read-source', 'read-toolchain'),
            failure_modes=('blocked', 'incomplete', 'recoverable'),
        ),
        _ast_build,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='frontend.semantic',
            version='1',
            description='Derive semantic facts from a normalized AST',
            consumes=('ast',),
            produces=('semantic',),
            inputs=(
                CapabilityInputSpec(
                    'ast_artifact', ('ast',), ('generic-ast-manifest-v1',)
                ),
            ),
            outputs=(
                CapabilityOutputSpec('semantic', ('clang-semantic-facts-v1',)),
            ),
            failure_modes=('blocked', 'incomplete', 'recoverable'),
        ),
        _semantic,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='modeling.semantic-lower',
            version='1',
            description='Lower a normalized AST into conservative kernel semantics',
            consumes=('ast',),
            produces=('semantic-model',),
            inputs=(
                CapabilityInputSpec(
                    'ast_artifact', ('ast',), ('generic-ast-manifest-v1',)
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
            capability_id='modeling.dependency-graph',
            version='1',
            description='Materialize dependency closure from explicit model artifacts',
            consumes=('dependency-candidates', 'function-model', 'selection'),
            produces=('dependency-graph',),
            inputs=(
                CapabilityInputSpec(
                    'candidate_artifact', ('dependency-candidates',)
                ),
                CapabilityInputSpec(
                    'model_artifacts',
                    ('function-model',),
                    cardinality='many',
                    required=False,
                ),
                CapabilityInputSpec(
                    'selection_artifacts',
                    ('selection',),
                    cardinality='many',
                    required=False,
                ),
            ),
            outputs=(
                CapabilityOutputSpec(
                    'dependency-graph', ('dependency-graph-manifest-v1',)
                ),
            ),
            failure_modes=('blocked', 'incomplete', 'recoverable'),
        ),
        _dependency_graph,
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
                    'boundary-contracts', ('boundary-contracts-manifest-v1',)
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
                    ('boundary-contracts-manifest-v1',),
                ),
            ),
            outputs=(
                CapabilityOutputSpec(
                    'symbolic-paths', ('symbolic-paths-manifest-v1',)
                ),
            ),
            requires=('solver:z3',),
            effects=('read-solver',),
            failure_modes=('blocked', 'incomplete', 'recoverable'),
        ),
        _symbolic_paths,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='analysis.generic-proof',
            version='1',
            description='Assess generic static proof obligations from evidence artifacts',
            consumes=('semantic-model', 'boundary-contracts', 'symbolic-paths'),
            produces=('generic-proof',),
            inputs=(
                CapabilityInputSpec(
                    'semantic_artifact',
                    ('semantic-model',),
                    ('generic-kernel-semantic-model-v1',),
                ),
                CapabilityInputSpec(
                    'contracts_artifact',
                    ('boundary-contracts',),
                    ('boundary-contracts-manifest-v1',),
                ),
                CapabilityInputSpec(
                    'paths_artifact',
                    ('symbolic-paths',),
                    ('symbolic-paths-manifest-v1',),
                ),
            ),
            outputs=(
                CapabilityOutputSpec(
                    'generic-proof', ('generic-proof-manifest-v1',)
                ),
            ),
            failure_modes=('blocked', 'incomplete', 'recoverable'),
        ),
        _generic_proof,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='report.generic-analysis',
            version='1',
            description='Render deterministic JSON and Markdown evidence report',
            consumes=('boundary-contracts', 'symbolic-paths', 'generic-proof'),
            produces=('generic-report',),
            inputs=(
                CapabilityInputSpec(
                    'contracts_artifact',
                    ('boundary-contracts',),
                    ('boundary-contracts-manifest-v1',),
                ),
                CapabilityInputSpec(
                    'paths_artifact',
                    ('symbolic-paths',),
                    ('symbolic-paths-manifest-v1',),
                ),
                CapabilityInputSpec(
                    'proof_artifact',
                    ('generic-proof',),
                    ('generic-proof-manifest-v1',),
                ),
            ),
            outputs=(
                CapabilityOutputSpec(
                    'generic-report', ('generic-kernel-analysis-report-v1',)
                ),
            ),
            failure_modes=('blocked', 'incomplete', 'recoverable'),
        ),
        _generic_report,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='analysis.acceptance',
            version='1',
            description='Evaluate objective proof obligations without ordering assumptions',
            consumes=(
                'generic-proof',
                'generic-report',
                'evidence-conflict',
                'evidence-reconciliation',
            ),
            produces=('acceptance',),
            inputs=(
                CapabilityInputSpec(
                    'proof_artifact',
                    ('generic-proof',),
                    ('generic-proof-manifest-v1',),
                ),
                CapabilityInputSpec(
                    'report_artifact',
                    ('generic-report',),
                    ('generic-kernel-analysis-report-v1',),
                    cardinality='optional',
                    required=False,
                ),
                CapabilityInputSpec(
                    'conflict_artifacts',
                    ('evidence-conflict',),
                    ('evidence-conflict-v1',),
                    cardinality='many',
                    required=False,
                ),
                CapabilityInputSpec(
                    'reconciliation_artifacts',
                    ('evidence-reconciliation',),
                    ('evidence-reconciliation-v1',),
                    cardinality='many',
                    required=False,
                ),
            ),
            outputs=(
                CapabilityOutputSpec('acceptance', ('acceptance-gate-v1',)),
            ),
            acceptance_obligations=('boundary-safety-v1',),
            failure_modes=(
                'blocked',
                'incomplete',
                'recoverable',
                'integrity_error',
            ),
        ),
        _acceptance,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='evidence.conflict',
            version='1',
            description='Record immutable conflicting evidence without overwriting sources',
            produces=('evidence-conflict',),
            inputs=(
                CapabilityInputSpec('source_artifacts', cardinality='many'),
            ),
            outputs=(
                CapabilityOutputSpec(
                    'evidence-conflict', ('evidence-conflict-v1',)
                ),
            ),
            failure_modes=('incomplete', 'blocked', 'recoverable'),
        ),
        _evidence_conflict,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='evidence.reconcile',
            version='1',
            description='Append a resolution record for one evidence conflict',
            produces=('evidence-reconciliation',),
            inputs=(
                CapabilityInputSpec(
                    'conflict_artifact',
                    ('evidence-conflict',),
                    ('evidence-conflict-v1',),
                ),
                CapabilityInputSpec('evidence_artifacts', cardinality='many'),
            ),
            outputs=(
                CapabilityOutputSpec(
                    'evidence-reconciliation',
                    ('evidence-reconciliation-v1',),
                ),
            ),
            failure_modes=('blocked', 'recoverable'),
        ),
        _evidence_reconcile,
    )
    registry.register(
        CapabilityDescriptor(
            capability_id='evidence.review',
            version='1',
            description='Append optional review evidence for selected artifacts',
            produces=('evidence-review',),
            inputs=(
                CapabilityInputSpec('reviewed_artifacts', cardinality='many'),
            ),
            outputs=(
                CapabilityOutputSpec(
                    'evidence-review', ('evidence-review-v1',)
                ),
            ),
            failure_modes=('blocked', 'recoverable'),
        ),
        _evidence_review,
    )
