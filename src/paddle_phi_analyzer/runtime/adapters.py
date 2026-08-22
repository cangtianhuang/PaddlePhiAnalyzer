"""Deterministic frontend adapters exposed through the Explorer registry."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .. import __version__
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
from ..modeling.semantic_analysis import analyze_semantic_ast
from .artifacts import ArtifactIntegrityError
from .capabilities import CapabilityDescriptor
from .capability_api import CapabilityContext
from .contracts import CapabilityResult, Claim, Gap, content_id

_TOOL_VERSION = __version__


def _payload(context: CapabilityContext, artifact_id: str) -> dict[str, object]:
    loaded = context.artifacts.load(artifact_id)
    value = loaded['payload']
    if not isinstance(value, dict):
        raise ValueError(f'artifact payload must be an object: {artifact_id}')
    return value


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
) -> Gap:
    return Gap(
        gap_id=content_id(
            'gap',
            {
                'capability_id': capability_id,
                'code': code,
                'statement': statement,
                'evidence': list(evidence),
            },
        ),
        code=code,
        severity=severity,
        statement=statement,
        evidence=evidence,
    )


def _claim(
    *,
    capability_id: str,
    statement: str,
    evidence: tuple[str, ...],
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


def register_frontend_capabilities(registry: Any) -> None:
    registry.register(
        CapabilityDescriptor(
            capability_id='frontend.inventory',
            version='1',
            description='Inventory files in the current session scope',
            produces=('inventory',),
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
            failure_modes=('blocked', 'incomplete', 'recoverable'),
        ),
        _semantic_lower,
    )
