"""Frontend capability adapters.

The module owns source inventory, kernel discovery, and AST capture.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .. import __version__
from ..frontend.ast_artifact import prepare_ast_artifact
from ..frontend.file_inventory import (
    FileInventory,
    InventoryEntry,
    build_inventory,
)
from ..frontend.kernel_discovery import discover_kernels
from ..frontend.profile import load_locked_header_profile
from ..frontend.target import TargetDescriptor, descriptor_from_path
from .adapter_support import claim, gap, load_payload
from .artifacts import ArtifactIntegrityError
from .capability_api import CapabilityContext
from .capability_contracts import AdapterResult

_TOOL_VERSION = __version__
_PATH_FIELDS = frozenset({'file', 'source', 'directory', 'path'})


def _stable_artifact_path(value: str, project_root: Path) -> str:
    """Keep AST provenance portable without retaining host-specific paths."""
    normalized = value.replace('\\', '/')
    if not (
        Path(value).is_absolute()
        or re.match(r'^[A-Za-z]:/', normalized)
        or normalized.startswith('//')
    ):
        return value
    path = Path(value)
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        digest = hashlib.sha256(normalized.encode('utf-8')).hexdigest()[:16]
        return f'external/{digest}/{path.name or "unknown"}'


def _normalize_ast_paths(
    value: object,
    project_root: Path,
    *,
    path_field: bool = False,
) -> object:
    if isinstance(value, dict):
        return {
            key: _normalize_ast_paths(
                item,
                project_root,
                path_field=key in _PATH_FIELDS
                or key in {'command', 'arguments'},
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _normalize_ast_paths(item, project_root, path_field=path_field)
            for item in value
        ]
    if path_field and isinstance(value, str):
        return _stable_artifact_path(value, project_root)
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


def _inventory_frompayload(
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


def _inventory(context: CapabilityContext) -> AdapterResult:
    capability_id = 'frontend.inventory'
    raw_path = context.parameters.get('path')
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError('path must be a non-empty string')
    path = context.path(raw_path, allow_directory=True, require_scope=True)
    target = descriptor_from_path(
        path,
        project_root=context.project_root,
        target_id=context.parameters.get('target_id'),
        language=str(context.parameters.get('language') or 'auto'),
    )
    inventory = build_inventory(
        target,
        project_root=context.project_root,
        max_files=context.integer('max_files', default=10_000),
        max_bytes=context.integer('max_bytes', default=128 * 1024 * 1024),
    )
    payload = inventory.to_dict(context.project_root)
    ref = context.draft_json(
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
            gap(
                capability_id=capability_id,
                code='inventory-truncated',
                statement='inventory budget prevented complete source coverage',
                evidence=(ref.artifact_id,),
            ),
        )
    return AdapterResult(
        capability_id=capability_id,
        status='incomplete' if gaps else 'ok',
        artifacts=(ref,),
        claims=(
            claim(
                capability_id=capability_id,
                statement=f'inventory observed {len(inventory.entries)} files',
                evidence=(ref.artifact_id,),
            ),
        ),
        gaps=gaps,
        diagnostics=inventory.diagnostics,
    )


def _kernel_discover(context: CapabilityContext) -> AdapterResult:
    capability_id = 'frontend.kernel-discover'
    inventory_id = context.artifact_id('inventory_artifact')
    inventory = _inventory_frompayload(
        load_payload(context, inventory_id), project_root=context.project_root
    )
    discovery = discover_kernels(inventory, project_root=context.project_root)
    payload = discovery.to_dict(context.project_root)
    ref = context.draft_json(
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
        gap(
            capability_id=capability_id,
            code='kernel-discovery-diagnostic',
            statement=str(item.get('reason') or 'kernel discovery diagnostic'),
            identity=item,
            evidence=(ref.artifact_id, inventory_id),
            severity='warning',
        )
        for item in payload['diagnostics']
        if isinstance(item, dict)
    )
    return AdapterResult(
        capability_id=capability_id,
        status='incomplete' if gaps else 'ok',
        artifacts=(ref,),
        claims=(
            claim(
                capability_id=capability_id,
                statement=f'observed {len(discovery.variants)} kernel variants',
                evidence=(ref.artifact_id, inventory_id),
            ),
        ),
        gaps=gaps,
        diagnostics=tuple(payload['diagnostics']),
    )


def _ast_build(context: CapabilityContext) -> AdapterResult:
    capability_id = 'frontend.ast-build'
    raw_source = context.parameters.get('source')
    if not isinstance(raw_source, str) or not raw_source:
        raise ValueError('source must be a non-empty string')
    source = context.path(raw_source, allow_directory=False, require_scope=True)
    profile = load_locked_header_profile(
        context.project_root / context.session.identity.profile_path
    )
    compile_database = context.parameters.get('compile_database')
    normalized_command = context.parameters.get('normalized_command')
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
    entry = context.parameters.get('entry')
    if entry is not None and not isinstance(entry, str):
        raise ValueError('entry must be a string when provided')
    cache_root = context.project_root / '.workspace' / 'cache'
    cache_root.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(
        tempfile.mkdtemp(prefix='.ast-draft.', dir=cache_root)
    )
    try:
        bundle = prepare_ast_artifact(
            project_root=context.project_root,
            source=source,
            profile=profile,
            entry=entry,
            compile_database=compile_path,
            normalized_command=command_path,
            artifact_root=temporary_root,
        )
        manifest = json.loads(bundle.manifest.read_text(encoding='utf-8'))
        ast_payload = json.loads(bundle.ast.read_text(encoding='utf-8'))
        command_payload = json.loads(
            (bundle.directory / 'normalized-command.json').read_text(
                encoding='utf-8'
            )
        )
        ast_payload = _normalize_ast_paths(ast_payload, context.project_root)
        command_payload = _normalize_ast_paths(
            command_payload, context.project_root
        )
        diagnostics = bundle.directory.joinpath(
            'clang-diagnostics.txt'
        ).read_text(encoding='utf-8')
    finally:
        shutil.rmtree(temporary_root, ignore_errors=True)
    payload = {
        'manifest': manifest,
        'ast': ast_payload,
        'normalized_command': command_payload,
        'diagnostics': diagnostics,
    }
    ref = context.draft_json(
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
            gap(
                capability_id=capability_id,
                code='clang-diagnostics',
                statement='Clang emitted diagnostics while producing the AST',
                evidence=(ref.artifact_id,),
                severity='warning',
            ),
        )
    return AdapterResult(
        capability_id=capability_id,
        status='incomplete' if gaps else 'ok',
        artifacts=(ref,),
        claims=(
            claim(
                capability_id=capability_id,
                statement='normalized Clang AST artifact was produced',
                evidence=(ref.artifact_id,),
            ),
        ),
        gaps=gaps,
    )


def register_frontend_capabilities(registry: Any) -> None:
    """Register frontend capabilities with the runtime registry."""
    from .capabilities import (
        CapabilityDescriptor,
        CapabilityInputSpec,
        CapabilityOutputSpec,
        CapabilityParameterSpec,
    )

    registry.register(
        CapabilityDescriptor(
            capability_id='frontend.inventory',
            version='1',
            description='Inventory files in the current session scope',
            produces=('inventory',),
            outputs=(CapabilityOutputSpec('inventory', ('inventory-v1',)),),
            parameter_specs=(
                CapabilityParameterSpec('path', 'string'),
                CapabilityParameterSpec(
                    'target_id', 'string_or_null', required=False, default=None
                ),
                CapabilityParameterSpec(
                    'language', 'string', required=False, default='auto'
                ),
                CapabilityParameterSpec(
                    'max_files',
                    'integer',
                    required=False,
                    default=10_000,
                    minimum=1,
                ),
                CapabilityParameterSpec(
                    'max_bytes',
                    'integer',
                    required=False,
                    default=128 * 1024 * 1024,
                    minimum=1,
                ),
            ),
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
            parameter_specs=(
                CapabilityParameterSpec('source', 'string'),
                CapabilityParameterSpec(
                    'compile_database',
                    'string_or_null',
                    required=False,
                    default=None,
                ),
                CapabilityParameterSpec(
                    'normalized_command',
                    'string_or_null',
                    required=False,
                    default=None,
                ),
                CapabilityParameterSpec(
                    'entry', 'string_or_null', required=False, default=None
                ),
            ),
            effects=('read-source', 'read-toolchain'),
            failure_modes=('blocked', 'incomplete', 'recoverable'),
        ),
        _ast_build,
    )
