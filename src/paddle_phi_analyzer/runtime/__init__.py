"""Explorer session contracts, artifact lineage, and capability execution."""

from .capabilities import (
    CapabilityDescriptor,
    CapabilityInputSpec,
    CapabilityLimits,
    CapabilityOutputSpec,
    CapabilityRegistry,
)
from .capability_api import CapabilityContext, CapabilityInputError
from .contracts import (
    ArtifactDraft,
    CapabilityResult,
    EvidenceConflict,
    EvidenceReconciliation,
    ScopeExpansion,
)
from .execution import (
    ArtifactBinding,
    CapabilityExecution,
    DraftMaterializationError,
    ExecutionError,
    ExecutionPersistenceError,
    ExecutionReceipt,
    ExecutionRequest,
    ExplorerRuntime,
)
from .session import SessionConflictError
from .subprocess import (
    PROTOCOL_VERSION,
    LocalProcessRunner,
    LocalSubprocessAdapter,
    ProcessResult,
    ProcessRunner,
    allowlisted_command,
)

__all__ = [
    'CapabilityContext',
    'CapabilityDescriptor',
    'CapabilityInputSpec',
    'CapabilityLimits',
    'CapabilityOutputSpec',
    'CapabilityInputError',
    'CapabilityResult',
    'CapabilityRegistry',
    'ArtifactDraft',
    'EvidenceConflict',
    'EvidenceReconciliation',
    'ArtifactBinding',
    'CapabilityExecution',
    'DraftMaterializationError',
    'ExecutionError',
    'ExecutionPersistenceError',
    'ExecutionReceipt',
    'ExecutionRequest',
    'ExplorerRuntime',
    'ScopeExpansion',
    'SessionConflictError',
    'LocalProcessRunner',
    'LocalSubprocessAdapter',
    'ProcessResult',
    'ProcessRunner',
    'allowlisted_command',
    'PROTOCOL_VERSION',
]
