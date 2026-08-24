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
import subprocess
import sys
from pathlib import Path

from paddle_phi_analyzer.runtime.capability_contracts import CapabilityResult
from paddle_phi_analyzer.runtime.session_store import SessionStore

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


def write_objective(configs: Path) -> Path:
    objective = configs / 'objective.json'
    objective.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'objective_id': 'boundary-safety-v1',
                'version': '1',
                'description': 'fixture objective',
                'applicability': {'target_kind': ['kernel']},
                'obligations': [
                    {
                        'id': 'semantic-complete',
                        'description': 'fixture semantic obligation',
                        'rule_id': 'semantic-complete',
                        'required_evidence': [
                            {'kind': 'semantic', 'schema': 'semantic-v1'}
                        ],
                    },
                    {
                        'id': 'boundary-contracts-observed',
                        'description': 'fixture contract obligation',
                        'rule_id': 'boundary-contracts-observed',
                        'required_evidence': [
                            {
                                'kind': 'contracts',
                                'schema': 'boundary-contracts-v1',
                            }
                        ],
                    },
                    {
                        'id': 'symbolic-paths-covered',
                        'description': 'fixture paths obligation',
                        'rule_id': 'symbolic-paths-covered',
                        'required_evidence': [
                            {'kind': 'paths', 'schema': 'symbolic-paths-v1'}
                        ],
                    },
                ],
                'allowed_results': [
                    'BUG',
                    'CLEAN_REJECT',
                    'SUPPORTED_STATIC',
                    'UNKNOWN',
                ],
            }
        ),
        encoding='utf-8',
    )
    return objective


def test_help_lists_current_commands_in_chinese():
    result = run_cli('--help')

    assert result.returncode == 0
    assert 'PHI 边界静态分析器' in result.stdout
    for command in (
        'session-create',
        'session-status',
        'session-snapshot',
        'session-audit',
        'capabilities',
        'capability-invoke',
        'session-finalize',
    ):
        assert command in result.stdout
    for removed in (
        'inventory',
        'kernel-discover',
        'semantic',
        'ast-build',
        'boundary-contracts',
        'symbolic-paths',
        'generic-proof',
        'generic-report',
    ):
        assert removed not in result.stdout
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
    write_objective(configs)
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
        '--objective-lock',
        'configs/objective.json',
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


def test_session_create_requires_profile_and_objective_locks(tmp_path):
    result = run_cli(
        'session-create',
        '--project-root',
        str(tmp_path),
        '--source-lock',
        'configs/source.json',
        '--target',
        'configs/target.json',
    )

    assert result.returncode == 2
    assert 'required' in result.stderr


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
    objective = write_objective(configs)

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
        '--objective-lock',
        str(objective),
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
