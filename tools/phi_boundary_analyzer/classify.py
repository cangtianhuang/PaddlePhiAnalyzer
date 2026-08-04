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

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .contracts import evaluate_contracts
from .model import AnalysisResult

if TYPE_CHECKING:
    from .contracts import ContractFinding
    from .executor import ExecutionResult


@dataclass(frozen=True)
class ClassificationReport:
    result: AnalysisResult
    findings: tuple[ContractFinding, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            'schema_version': 1,
            'result': self.result.value,
            'findings': [
                {
                    'contract_id': finding.contract_id,
                    'seed': finding.seed_name,
                    'message': finding.message,
                    'source': (
                        None
                        if finding.source_file is None
                        else {
                            'file': finding.source_file,
                            'line': finding.source_line,
                        }
                    ),
                    'witness': dict(finding.witness),
                }
                for finding in self.findings
            ],
            'reasons': list(self.reasons),
        }


def classify_execution(execution: ExecutionResult) -> ClassificationReport:
    contracts = evaluate_contracts(execution)
    if contracts.findings:
        return ClassificationReport(
            result=AnalysisResult.BUG,
            findings=contracts.findings,
            reasons=(),
        )

    unknown_reasons = [*execution.incomplete_reasons]
    for path in execution.paths:
        unknown_reasons.extend(path.unknown_reasons)
    unknown_reasons.extend(contracts.unknown_reasons)
    if unknown_reasons:
        return ClassificationReport(
            result=AnalysisResult.UNKNOWN,
            findings=(),
            reasons=tuple(dict.fromkeys(unknown_reasons)),
        )

    if not execution.paths:
        return ClassificationReport(
            result=AnalysisResult.UNKNOWN,
            findings=(),
            reasons=('没有可行边界路径',),
        )

    if all(path.returned and not path.launches for path in execution.paths):
        return ClassificationReport(
            result=AnalysisResult.CLEAN_REJECT,
            findings=(),
            reasons=(),
        )

    if all(path.launches or path.returned for path in execution.paths):
        return ClassificationReport(
            result=AnalysisResult.SUPPORTED_STATIC,
            findings=(),
            reasons=(),
        )

    return ClassificationReport(
        result=AnalysisResult.UNKNOWN,
        findings=(),
        reasons=('存在未触达已建模危险点且未提前返回的路径',),
    )
