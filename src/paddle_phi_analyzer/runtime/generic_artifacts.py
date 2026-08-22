# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compose the kernel-independent artifacts used by formal run stages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..analysis.boundary_contracts import (
    BoundaryContractBundle,
    prepare_boundary_contracts,
)
from ..analysis.proof_bundle import (
    GenericProofBundle,
    prepare_generic_proof,
)
from ..analysis.symbolic_paths import (
    SymbolicPathBundle,
    prepare_symbolic_paths,
)
from ..frontend.source_bundle import SourceBundle
from ..modeling.semantic_artifact import (
    SemanticArtifactBundle,
    prepare_semantic_artifact,
)
from ..reporting.generic_artifact_report import (
    GenericArtifactReportBundle,
    prepare_generic_artifact_report,
)


def contract_records_for_source(
    source_bundle: SourceBundle,
) -> tuple[Path, ...]:
    """Discover model evidence produced for the same formal run."""
    run_directory = source_bundle.directory.parent
    paths = [
        *run_directory.glob('dependency-models/*/dependency-model.json'),
        *run_directory.glob('model-call-models/*/model-call-model.json'),
    ]
    return tuple(sorted(path for path in paths if path.is_file()))


@dataclass(frozen=True)
class GenericRunArtifacts:
    """Stable references for the generic analysis chain.

    ``proof`` and ``report`` are optional because the formal state machine
    reaches them at later stages.  Every returned dictionary contains only
    artifact metadata, while the artifact loaders re-check the full records.
    """

    semantic: SemanticArtifactBundle
    contracts: BoundaryContractBundle
    paths: SymbolicPathBundle
    proof: GenericProofBundle | None = None
    report: GenericArtifactReportBundle | None = None

    def to_dict(self, project_root: Path) -> dict[str, object]:
        result: dict[str, object] = {
            'semantic': self.semantic.to_dict(project_root),
            'contracts': self.contracts.to_dict(project_root),
            'paths': self.paths.to_dict(project_root),
        }
        if self.proof is not None:
            result['proof'] = self.proof.to_dict(project_root)
        if self.report is not None:
            result['report'] = self.report.to_dict(project_root)
        return result


def prepare_generic_paths(
    *,
    project_root: Path,
    source_bundle: SourceBundle,
    entry: str | None,
    entry_type: str | None = None,
    target_dtype: str | None = None,
) -> GenericRunArtifacts:
    semantic = prepare_semantic_artifact(
        project_root=project_root,
        ast=source_bundle.directory / 'ast.json',
        entry=entry,
        entry_type=entry_type,
        target_dtype=target_dtype,
        contract_records=contract_records_for_source(source_bundle),
    )
    contracts = prepare_boundary_contracts(
        project_root=project_root,
        semantic=semantic.semantic,
    )
    paths = prepare_symbolic_paths(
        project_root=project_root,
        semantic=semantic.semantic,
        contracts=contracts.directory,
    )
    return GenericRunArtifacts(
        semantic=semantic,
        contracts=contracts,
        paths=paths,
    )


def prepare_generic_proof_artifacts(
    *,
    project_root: Path,
    source_bundle: SourceBundle,
    entry: str | None,
    entry_type: str | None = None,
    target_dtype: str | None = None,
) -> GenericRunArtifacts:
    artifacts = prepare_generic_paths(
        project_root=project_root,
        source_bundle=source_bundle,
        entry=entry,
        entry_type=entry_type,
        target_dtype=target_dtype,
    )
    proof = prepare_generic_proof(
        project_root=project_root,
        semantic=artifacts.semantic.semantic,
        contracts=artifacts.contracts.directory,
        paths=artifacts.paths.directory,
    )
    return GenericRunArtifacts(**{**artifacts.__dict__, 'proof': proof})


def prepare_generic_report_artifacts(
    *,
    project_root: Path,
    source_bundle: SourceBundle,
    entry: str | None,
    entry_type: str | None = None,
    target_dtype: str | None = None,
) -> GenericRunArtifacts:
    artifacts = prepare_generic_proof_artifacts(
        project_root=project_root,
        source_bundle=source_bundle,
        entry=entry,
        entry_type=entry_type,
        target_dtype=target_dtype,
    )
    assert artifacts.proof is not None
    report = prepare_generic_artifact_report(
        project_root=project_root,
        contracts=artifacts.contracts.directory,
        paths=artifacts.paths.directory,
        proof=artifacts.proof.directory,
    )
    return GenericRunArtifacts(**{**artifacts.__dict__, 'report': report})
