"""Capability registration facade for the domain adapter modules."""

from __future__ import annotations

from typing import Any

from .acceptance_adapters import _acceptance
from .analysis_adapters import (
    _boundary_contracts,
    _generic_proof,
    _generic_report,
    _semantic_lower,
    _symbolic_paths,
)
from .capabilities import (
    CapabilityDescriptor,
    CapabilityInputSpec,
    CapabilityOutputSpec,
)
from .evidence_adapters import (
    _evidence_conflict,
    _evidence_reconcile,
    _evidence_review,
    _external_contract,
)
from .frontend_adapters import (
    _ast_build,
    _inventory,
    _kernel_discover,
)


def register_capabilities(registry: Any) -> None:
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
            consumes=('boundary-contracts', 'symbolic-paths', 'proof'),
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
    registry.register(
        CapabilityDescriptor(
            capability_id='analysis.acceptance',
            version='1',
            description='Evaluate objective proof obligations without ordering assumptions',
            consumes=(
                'proof',
                'analysis-report',
                'evidence-conflict',
                'evidence-reconciliation',
            ),
            produces=('acceptance',),
            inputs=(
                CapabilityInputSpec(
                    'proof_artifact',
                    ('proof',),
                    ('proof-v1',),
                ),
                CapabilityInputSpec(
                    'report_artifact',
                    ('analysis-report',),
                    ('analysis-report-v1',),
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
