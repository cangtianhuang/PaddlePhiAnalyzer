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

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from paddle_phi_analyzer.runtime.contracts import CapabilityResult
from paddle_phi_analyzer.runtime.session import SessionStore

PROJECT_ROOT = Path(__file__).parents[2]


def run_cli(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            '-m',
            'paddle_phi_analyzer.cli',
            *arguments,
        ],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            'PYTHONPATH': str(PROJECT_ROOT / 'src'),
        },
    )


def prepare_paddle_workspace(root: Path) -> str:
    paddle = root / '.workspace' / 'paddle'
    source = paddle / 'paddle' / 'kernel.cu'
    source.parent.mkdir(parents=True)
    source.write_text(
        'PD_REGISTER_KERNEL(fixture, GPU, ALL_LAYOUT, Kernel, float) {}\n',
        encoding='utf-8',
    )
    subprocess.run(['git', '-C', str(paddle), 'init'], check=True)
    subprocess.run(['git', '-C', str(paddle), 'add', '.'], check=True)
    subprocess.run(
        [
            'git',
            '-C',
            str(paddle),
            '-c',
            'user.name=Test',
            '-c',
            'user.email=test@example.com',
            'commit',
            '-m',
            'fixture',
        ],
        check=True,
        capture_output=True,
    )
    return subprocess.run(
        ['git', '-C', str(paddle), 'rev-parse', 'HEAD'],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_help_lists_current_commands_in_chinese():
    result = run_cli('--help')

    assert result.returncode == 0
    assert 'PHI 边界静态分析器' in result.stdout
    assert 'inventory' in result.stdout
    assert 'analyze' in result.stdout
    assert 'kernel-discover' in result.stdout
    assert 'frontends' in result.stdout
    assert 'semantic' in result.stdout
    assert 'ast-build' in result.stdout
    assert 'semantic-build' in result.stdout
    assert 'dependency-graph' in result.stdout
    assert 'boundary-contracts' in result.stdout
    assert 'symbolic-paths' in result.stdout
    assert 'generic-proof' in result.stdout
    assert 'generic-report' in result.stdout
    assert 'rules' in result.stdout
    assert 'parse' not in result.stdout
    assert '\n    target-check ' not in result.stdout
    assert 'session-create' in result.stdout
    assert 'session-status' in result.stdout
    assert 'session-snapshot' in result.stdout
    assert 'capability-invoke' in result.stdout
    assert 'scope-expand' not in result.stdout
    assert 'run-create' not in result.stdout
    assert 'Executor' not in result.stdout
    assert 'Reviewer' not in result.stdout


def test_inventory_command_accepts_file_and_returns_structured_manifest(
    tmp_path,
):
    source = tmp_path / 'fixture.cu'
    source.write_text('__global__ void k() {}\n', encoding='utf-8')

    result = run_cli(
        'inventory',
        '--project-root',
        str(tmp_path),
        '--path',
        str(source),
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload['tool'] == 'inventory'
    assert payload['status'] == 'ok'
    assert payload['data']['target']['kind'] == 'file'
    assert payload['data']['entries'][0]['language'] == 'cuda'


def test_rules_command_lists_only_generic_rule_packs():
    result = run_cli('rules')

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert [item['rule_set'] for item in payload['data']['rule_packs']] == [
        'generic-file-v1',
        'generic-kernel-v1',
    ]


def test_frontends_command_lists_deterministic_language_registry():
    result = run_cli('frontends')

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert [item['frontend_id'] for item in payload['data']['frontends']] == [
        'c-family-lexical-v1',
        'python-ast-v1',
        'structured-data-v1',
        'text-facts-v1',
    ]


def test_capability_invoke_uses_execution_receipt_and_commits_event(tmp_path):
    configs = tmp_path / 'configs'
    configs.mkdir()
    commit = prepare_paddle_workspace(tmp_path)
    (configs / 'source.json').write_text(
        json.dumps(
            {
                'schema_version': 2,
                'commit': commit,
                'workspace': '.workspace/paddle',
            }
        ),
        encoding='utf-8',
    )
    (configs / 'target.json').write_text(
        json.dumps(
            {
                'schema_version': 2,
                'target_id': 'fixture-target',
                'kernel_name': 'fixture',
                'backend': 'GPU',
                'layout': 'ALL_LAYOUT',
                'dtype': 'float',
                'source': 'paddle/kernel.cu',
                'entry': 'Kernel',
            }
        ),
        encoding='utf-8',
    )
    (configs / 'profile.json').write_text(
        json.dumps(
            {
                'schema_version': 1,
                'profile_id': 'fixture-profile',
                'paddle_commit': commit,
                'manifest': 'environment.json',
                'fingerprint': 'b' * 64,
            }
        ),
        encoding='utf-8',
    )
    created = run_cli(
        'session-create',
        '--project-root',
        str(tmp_path),
        '--source-lock',
        'configs/source.json',
        '--target',
        'configs/target.json',
        '--profile-lock',
        'configs/profile.json',
    )
    assert created.returncode == 0, created.stderr
    session_id = json.loads(created.stdout)['data']['session_id']
    request = tmp_path / 'execution.json'
    request.write_text(
        json.dumps(
            {
                'parameters': {
                    'path': '.workspace/paddle/paddle/kernel.cu',
                    'max_files': 10,
                    'max_bytes': 10000,
                },
                'decision': {'reason': 'inspect target source'},
            }
        ),
        encoding='utf-8',
    )
    result = run_cli(
        'capability-invoke',
        '--project-root',
        str(tmp_path),
        '--session-id',
        session_id,
        '--capability-id',
        'frontend.inventory',
        '--input',
        str(request),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload['status'] == 'ok'
    assert payload['data']['committed'] is True
    assert payload['data']['event_id']
    assert (
        payload['data']['session']['event_ids'][-1]
        == payload['data']['event_id']
    )
    assert payload['data']['artifacts'][0]['kind'] == 'inventory'


def test_capability_input_requires_explicit_execution_document(tmp_path):
    request = tmp_path / 'execution.json'
    request.write_text(json.dumps({'path': 'fixture.cu'}), encoding='utf-8')
    result = run_cli(
        'capability-invoke',
        '--project-root',
        str(tmp_path),
        '--session-id',
        'fixture-session',
        '--capability-id',
        'frontend.inventory',
        '--input',
        str(request),
    )
    assert result.returncode == 2
    error = json.loads(result.stderr)
    assert error['status'] == 'error'
    assert error['diagnostics'][0]['code'] == 'ValueError'


def test_semantic_command_consumes_normalized_ast_artifact(tmp_path):
    source = tmp_path / 'fixture.cu'
    source.write_text('void Kernel() {}\n', encoding='utf-8')
    ast_path = tmp_path / 'ast.json'
    ast_path.write_text(
        json.dumps(
            {
                'source': str(source),
                'command': ['clang++', '-ast-dump=json'],
                'root': {
                    'kind': 'TranslationUnitDecl',
                    'name': None,
                    'type_name': None,
                    'value': None,
                    'opcode': None,
                    'cast_kind': None,
                    'value_category': None,
                    'referenced_name': None,
                    'referenced_kind': None,
                    'has_else': False,
                    'location': None,
                    'children': [
                        {
                            'kind': 'FunctionDecl',
                            'name': 'Kernel',
                            'type_name': 'void ()',
                            'value': None,
                            'opcode': None,
                            'cast_kind': None,
                            'value_category': None,
                            'referenced_name': None,
                            'referenced_kind': None,
                            'has_else': False,
                            'location': {
                                'file': str(source),
                                'line': 1,
                                'column': 1,
                            },
                            'children': [
                                {'kind': 'CompoundStmt', 'children': []}
                            ],
                        }
                    ],
                },
            }
        ),
        encoding='utf-8',
    )

    result = run_cli(
        'semantic',
        '--project-root',
        str(tmp_path),
        '--ast',
        str(ast_path),
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload['tool'] == 'semantic'
    assert payload['data']['facts']['function_count'] == 1

    report_result = run_cli(
        'analyze',
        '--project-root',
        str(tmp_path),
        '--path',
        str(source),
        '--ast',
        str(ast_path),
        '--entry',
        'Kernel',
    )

    assert report_result.returncode == 0, report_result.stderr
    report_payload = json.loads(report_result.stdout)
    inspection = tmp_path / report_payload['data']['directory']
    analysis = json.loads(
        (inspection / 'analysis.json').read_text(encoding='utf-8')
    )
    manifest = json.loads(
        (inspection / 'manifest.json').read_text(encoding='utf-8')
    )
    assert analysis['semantic']['entry'] == 'Kernel'
    assert analysis['semantic_sha256']
    assert analysis['semantic']['ast_sha256']
    assert analysis['semantic']['command_sha256']
    assert analysis['semantic']['target_kind'] == 'file'
    assert analysis['semantic']['target_id'] == analysis['target']['target_id']
    assert any(
        item['code'] == 'semantic-source-hash-missing'
        for item in analysis['semantic']['gaps']
    )
    assert 'semantic' in manifest['files']


def test_analyze_kernel_target_defaults_to_declared_entry(tmp_path):
    source = tmp_path / 'fixture.cu'
    source.write_text('void Kernel() {}\n', encoding='utf-8')
    target = tmp_path / 'target.json'
    target.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'target_id': 'kernel-fixture',
                'kind': 'kernel',
                'path': 'fixture.cu',
                'language': 'cuda',
                'kernel_name': 'fixture',
                'entry': 'Kernel',
                'backend': 'GPU',
                'layout': 'ALL_LAYOUT',
                'dtype': 'float',
                'paddle_commit': None,
                'rule_set': 'generic-kernel-v1',
            }
        ),
        encoding='utf-8',
    )
    ast = tmp_path / 'ast.json'
    ast.write_text(
        json.dumps(
            {
                'source': str(source),
                'source_sha256': hashlib.sha256(
                    source.read_bytes()
                ).hexdigest(),
                'command': ['clang++', '-ast-dump=json'],
                'root': {
                    'kind': 'TranslationUnitDecl',
                    'children': [
                        {
                            'kind': 'FunctionDecl',
                            'name': 'Kernel',
                            'type_name': 'void ()',
                            'children': [
                                {'kind': 'CompoundStmt', 'children': []}
                            ],
                        }
                    ],
                },
            }
        ),
        encoding='utf-8',
    )

    result = run_cli(
        'analyze',
        '--project-root',
        str(tmp_path),
        '--target',
        str(target),
        '--ast',
        str(ast),
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    inspection = tmp_path / payload['data']['directory']
    analysis = json.loads(
        (inspection / 'analysis.json').read_text(encoding='utf-8')
    )
    assert analysis['target']['kind'] == 'kernel'
    assert analysis['semantic']['entry'] == 'Kernel'
    assert analysis['semantic']['target_kind'] == 'kernel'
    assert analysis['result'] == 'supported_static'
    assert analysis['supported_static_gate']['eligible'] is True
    assert analysis['generic_proof']['format'] == 'generic-static-proof-v1'
    assert not any(
        item['code'] == 'generic-rule-does-not-prove-safety'
        for item in analysis['gaps']
    )


def test_analyze_command_persists_generic_unknown_report(tmp_path):
    source = tmp_path / 'fixture.py'
    source.write_text('print("ok")\n', encoding='utf-8')

    result = run_cli(
        'analyze',
        '--project-root',
        str(tmp_path),
        '--path',
        str(source),
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload['tool'] == 'analyze'
    assert payload['status'] == 'ok'
    assert payload['data']['result'] == 'unknown'
    report = tmp_path / payload['data']['directory'] / 'report.json'
    assert report.is_file()
    assert json.loads(report.read_text(encoding='utf-8'))['result'] == 'unknown'


def test_kernel_discover_and_explicit_kernel_analyze(tmp_path):
    source = tmp_path / 'registration.cu'
    source.write_text(
        'PD_REGISTER_KERNEL(foo, GPU, ALL_LAYOUT, phi::FooKernel, float) {}\n',
        encoding='utf-8',
    )

    discovered = run_cli(
        'kernel-discover',
        '--project-root',
        str(tmp_path),
        '--path',
        str(source),
    )

    assert discovered.returncode == 0, discovered.stderr
    discovery_payload = json.loads(discovered.stdout)
    target = discovery_payload['data']['targets'][0]
    target_path = tmp_path / 'target.json'
    target_path.write_text(
        json.dumps(target, ensure_ascii=False), encoding='utf-8'
    )
    analyzed = run_cli(
        'analyze',
        '--project-root',
        str(tmp_path),
        '--target',
        str(target_path),
    )

    assert analyzed.returncode == 0, analyzed.stderr
    analysis_payload = json.loads(analyzed.stdout)
    assert analysis_payload['data']['result'] == 'unknown'


def test_removed_parse_command_returns_nonzero():
    result = run_cli('parse')

    assert result.returncode != 0
    assert 'invalid choice' in result.stderr


def test_unknown_command_returns_nonzero():
    result = run_cli('unknown-command')

    assert result.returncode != 0
    assert 'invalid choice' in result.stderr


def test_session_finalize_cli_accepts_unknown_acceptance_artifact(tmp_path):
    commit = prepare_paddle_workspace(tmp_path)
    configs = tmp_path / 'configs'
    configs.mkdir()
    source_lock = configs / 'source.json'
    source_lock.write_text(
        json.dumps(
            {
                'schema_version': 2,
                'commit': commit,
                'workspace': '.workspace/paddle',
            }
        ),
        encoding='utf-8',
    )
    target = configs / 'target.json'
    target.write_text(
        json.dumps(
            {
                'schema_version': 2,
                'target_id': 'fixture-target',
                'kernel_name': 'fixture',
                'backend': 'GPU',
                'layout': 'ALL_LAYOUT',
                'dtype': 'float',
                'source': 'paddle/kernel.cu',
                'entry': 'Kernel',
            }
        ),
        encoding='utf-8',
    )
    profile = configs / 'profile.json'
    profile.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'profile_id': 'fixture-profile',
                'paddle_commit': commit,
                'manifest': 'environment.json',
                'fingerprint': 'b' * 64,
            }
        ),
        encoding='utf-8',
    )

    created = run_cli(
        'session-create',
        '--project-root',
        str(tmp_path),
        '--source-lock',
        str(source_lock),
        '--target',
        str(target),
        '--profile-lock',
        str(profile),
    )
    assert created.returncode == 0, created.stderr
    session_id = json.loads(created.stdout)['data']['session_id']
    store = SessionStore(tmp_path)
    record = store.load(session_id)
    acceptance = store.artifacts.put_json(
        'acceptance',
        'acceptance-gate-v1',
        {
            'result': 'UNKNOWN',
            'objective_ids': ['boundary-safety-v1'],
            'blockers': [{'code': 'missing', 'message': 'evidence missing'}],
        },
        tool_id='fixture.acceptance',
        tool_version='1',
        environment_fingerprint=record.identity.environment_id,
    )
    store.append_result(
        session_id,
        CapabilityResult(
            capability_id='analysis.acceptance',
            status='incomplete',
            artifacts=(acceptance,),
        ),
    )

    finalized = run_cli(
        'session-finalize',
        '--project-root',
        str(tmp_path),
        '--session-id',
        session_id,
        '--acceptance-artifact',
        acceptance.artifact_id,
    )
    assert finalized.returncode == 0, finalized.stderr
    payload = json.loads(finalized.stdout)
    assert payload['status'] == 'ok'
    assert payload['data']['status'] == 'FINALIZED'
    assert payload['data']['session_id'] == session_id
