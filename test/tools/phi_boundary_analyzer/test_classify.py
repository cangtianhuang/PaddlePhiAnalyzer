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

import json
import os
import shutil
from pathlib import Path

from tools.phi_boundary_analyzer.clang_ast import ClangAstFrontend
from tools.phi_boundary_analyzer.classify import classify_execution
from tools.phi_boundary_analyzer.compile_db import NormalizedCommand
from tools.phi_boundary_analyzer.domains import make_boundary_seeds
from tools.phi_boundary_analyzer.executor import (
    ExecutionResult,
    execute_function,
)
from tools.phi_boundary_analyzer.lowering import lower_function
from tools.phi_boundary_analyzer.model import AnalysisResult

CLANG = Path(
    os.environ.get('PADDLE_PHI_CLANG') or shutil.which('clang++') or 'clang++'
)
FIXTURE = Path(
    'test/tools/phi_boundary_analyzer/fixtures/boundary_contracts.cu'
).resolve()


def syntax_command() -> NormalizedCommand:
    return NormalizedCommand(
        directory=FIXTURE.parent,
        source=FIXTURE,
        arguments=(
            str(CLANG),
            '-x',
            'cuda',
            '--cuda-host-only',
            '-nocudainc',
            '-nocudalib',
            '-DPHI_BOUNDARY_STANDALONE_CUDA',
            '-std=c++17',
            '-fsyntax-only',
            '-Xclang',
            '-ast-dump=json',
            str(FIXTURE),
        ),
        diagnostics=(),
        profile_id='standalone-contract-fixture',
        profile_fingerprint='standalone-contract-fixture-v1',
    )


def execute_case(tmp_path, name: str, seed_name: str) -> ExecutionResult:
    frontend = ClangAstFrontend(clang=CLANG, cache_dir=tmp_path / 'cache')
    unit = frontend.parse(syntax_command(), filter_name=name)
    function = lower_function(unit, name).function
    seeds = {
        seed.name: seed for seed in make_boundary_seeds(('input',), rank=1)
    }
    return execute_function(function, (seeds[seed_name],))


def combine_results(*results: ExecutionResult) -> ExecutionResult:
    return ExecutionResult(
        paths=tuple(path for result in results for path in result.paths),
        explored_branches=sum(result.explored_branches for result in results),
        pruned_branches=sum(result.pruned_branches for result in results),
        solver_checks=sum(result.solver_checks for result in results),
        incomplete_reasons=tuple(
            reason for result in results for reason in result.incomplete_reasons
        ),
    )


def test_zero_grid_is_bug_with_satisfiable_contract_violation(tmp_path):
    execution = execute_case(tmp_path, 'ZeroGridCase', 'zero-size')

    report = classify_execution(execution)

    assert report.result == AnalysisResult.BUG
    assert report.findings[0].contract_id == 'cuda-launch.grid-positive'
    assert report.findings[0].seed_name == 'zero-size'


def test_classification_report_has_deterministic_json_data(tmp_path):
    execution = execute_case(tmp_path, 'ZeroGridCase', 'zero-size')

    payload = classify_execution(execution).to_dict()

    assert payload['schema_version'] == 1
    assert payload['result'] == 'bug'
    assert payload['findings'][0]['contract_id'] == (
        'cuda-launch.grid-positive'
    )
    assert payload['findings'][0]['witness'] == {'grid[0]': '0'}
    assert json.loads(json.dumps(payload, ensure_ascii=False)) == payload


def test_large_tensor_rejected_before_launch_is_clean_reject(tmp_path):
    execution = execute_case(
        tmp_path,
        'RejectLargeCase',
        'int32-overflow',
    )

    report = classify_execution(execution)

    assert report.result == AnalysisResult.CLEAN_REJECT
    assert report.findings == ()


def test_satisfiable_int32_narrowing_is_bug(tmp_path):
    execution = execute_case(tmp_path, 'NarrowIntCase', 'int32-overflow')

    report = classify_execution(execution)

    assert report.result == AnalysisResult.BUG
    assert report.findings[0].contract_id == (
        'machine-int.narrowing-preserves-value'
    )
    assert report.findings[0].witness == (
        ('source', '2147483648'),
        ('result', '-2147483648'),
    )


def test_narrowing_unrelated_to_path_or_launch_is_not_bug(tmp_path):
    execution = execute_case(
        tmp_path,
        'IrrelevantNarrowCase',
        'int32-overflow',
    )

    report = classify_execution(execution)

    assert report.result == AnalysisResult.SUPPORTED_STATIC
    assert report.findings == ()


def test_unmodeled_third_party_call_is_unknown(tmp_path):
    execution = execute_case(
        tmp_path,
        'OpaqueCallCase',
        'int32-overflow',
    )

    report = classify_execution(execution)

    assert report.result == AnalysisResult.UNKNOWN
    assert report.reasons == ('函数内联预算耗尽：ThirdPartyBoundaryCall',)


def test_legal_reachable_launch_is_supported_static(tmp_path):
    execution = execute_case(
        tmp_path,
        'LegalLaunchCase',
        'int32-overflow',
    )

    report = classify_execution(execution)

    assert report.result == AnalysisResult.SUPPORTED_STATIC
    assert report.findings == ()


def test_satisfiable_bug_has_priority_over_unknown(tmp_path):
    buggy = execute_case(tmp_path, 'ZeroGridCase', 'zero-size')
    unknown = execute_case(
        tmp_path,
        'OpaqueCallCase',
        'int32-overflow',
    )

    report = classify_execution(combine_results(buggy, unknown))

    assert report.result == AnalysisResult.BUG


def test_no_feasible_path_is_unknown():
    execution = ExecutionResult((), 0, 0, 0, ())

    report = classify_execution(execution)

    assert report.result == AnalysisResult.UNKNOWN
    assert report.reasons == ('没有可行边界路径',)
