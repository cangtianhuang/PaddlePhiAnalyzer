"""Deterministic discovery of Paddle registration variants."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from ..domain import KernelVariant
from .file_inventory import FileInventory
from .inventory import InventoryDiagnostic, scan_registration_file
from .target import TargetDescriptor

KERNEL_DISCOVERY_SCHEMA_VERSION = 1
_REGISTRATION_LANGUAGES = frozenset({'cpp', 'cpp-header', 'cuda'})


class KernelDiscoveryError(ValueError):
    pass


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(',', ':'), sort_keys=True
    ).encode('utf-8')


def _target_id(variant: KernelVariant, *, project_root: Path) -> str:
    source = (
        variant.source.resolve().relative_to(project_root.resolve()).as_posix()
    )
    identity = {
        'kernel_name': variant.kernel_name,
        'backend': variant.backend,
        'layout': variant.layout,
        'dtype': variant.dtype,
        'implementation': variant.implementation,
        'source': source,
        'line': variant.line,
    }
    return (
        'kernel-' + hashlib.sha256(_canonical_json(identity)).hexdigest()[:16]
    )


def _language(source: Path) -> str:
    return 'cuda' if source.suffix.lower() in {'.cu', '.cuh'} else 'cpp'


def _variant_dict(
    variant: KernelVariant, *, project_root: Path
) -> dict[str, object]:
    source = (
        variant.source.resolve().relative_to(project_root.resolve()).as_posix()
    )
    return {
        'target_id': _target_id(variant, project_root=project_root),
        'inventory_id': (
            f'{variant.kernel_name}/{variant.backend}/{variant.layout}/'
            f'{variant.dtype}/{source}:{variant.line}'
        ),
        'kernel_name': variant.kernel_name,
        'backend': variant.backend,
        'layout': variant.layout,
        'dtype': variant.dtype,
        'implementation': variant.implementation,
        'source': source,
        'line': variant.line,
    }


def _diagnostic_dict(
    diagnostic: InventoryDiagnostic, *, project_root: Path
) -> dict[str, object]:
    source = (
        diagnostic.source.resolve()
        .relative_to(project_root.resolve())
        .as_posix()
    )
    return {
        'source': source,
        'line': diagnostic.line,
        'reason': diagnostic.reason,
    }


@dataclass(frozen=True)
class KernelDiscovery:
    inventory: FileInventory
    variants: tuple[KernelVariant, ...]
    diagnostics: tuple[InventoryDiagnostic, ...]

    def to_dict(self, project_root: Path) -> dict[str, object]:
        root = project_root.resolve()
        return {
            'schema_version': KERNEL_DISCOVERY_SCHEMA_VERSION,
            'discovery_format': 'generic-kernel-discovery-v1',
            'target': self.inventory.target.to_dict(root),
            'inventory_sha256': hashlib.sha256(
                _canonical_json(self.inventory.to_dict(root))
            ).hexdigest(),
            'variants': [
                _variant_dict(item, project_root=root) for item in self.variants
            ],
            'targets': [
                target_from_variant(item, project_root=root).to_dict(root)
                for item in self.variants
            ],
            'diagnostics': [
                _diagnostic_dict(item, project_root=root)
                for item in self.diagnostics
            ],
            'summary': {
                'variant_count': len(self.variants),
                'diagnostic_count': len(self.diagnostics),
                'inventory_truncated': self.inventory.truncated,
            },
        }


def discover_kernels(
    inventory: FileInventory, *, project_root: Path
) -> KernelDiscovery:
    root = project_root.resolve()
    variants: list[KernelVariant] = []
    diagnostics: list[InventoryDiagnostic] = []
    for entry in inventory.entries:
        if entry.language not in _REGISTRATION_LANGUAGES:
            continue
        try:
            found, rejected = scan_registration_file(entry.path)
        except (OSError, UnicodeError) as error:
            diagnostics.append(
                InventoryDiagnostic(
                    source=entry.path,
                    line=0,
                    reason=f'注册文件无法读取：{error}',
                )
            )
            continue
        variants.extend(found)
        diagnostics.extend(rejected)
    variants.sort(key=lambda item: _target_id(item, project_root=root))
    diagnostics.sort(
        key=lambda item: (item.source.as_posix(), item.line, item.reason)
    )
    return KernelDiscovery(
        inventory=inventory,
        variants=tuple(variants),
        diagnostics=tuple(diagnostics),
    )


def target_from_variant(
    variant: KernelVariant,
    *,
    project_root: Path,
    paddle_commit: str | None = None,
) -> TargetDescriptor:
    root = project_root.resolve()
    source = variant.source.resolve()
    if not source.is_relative_to(root):
        raise KernelDiscoveryError('注册源码必须位于项目目录内')
    return TargetDescriptor(
        target_id=_target_id(variant, project_root=root),
        kind='kernel',
        path=source,
        language=_language(source),
        kernel_name=variant.kernel_name,
        entry=variant.implementation,
        backend=variant.backend,
        layout=variant.layout,
        dtype=variant.dtype,
        paddle_commit=paddle_commit,
        rule_set='generic-kernel-v1',
    )
