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

import importlib.util
import json
import stat
from pathlib import Path

_MODULE_SPEC = importlib.util.spec_from_file_location(
    'run_agent_acceptance_loop',
    Path('scripts/run-agent-acceptance-loop.py'),
)
assert _MODULE_SPEC is not None and _MODULE_SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_MODULE_SPEC)
_MODULE_SPEC.loader.exec_module(_MODULE)
main = _MODULE.main


def _fake_agent(path: Path, *, succeeds: bool) -> None:
    path.write_text(
        '#!/usr/bin/env python3\n'
        'from pathlib import Path\n'
        'import sys\n'
        'from os import environ\n'
        'prompt = sys.argv[1]\n'
        "role = 'review' if Path(environ['PADDLE_PHI_ACCEPTANCE_DIR']).name == 'reviewer' else 'executor'\n"
        "Path(environ['PADDLE_PHI_ACCEPTANCE_DIR']).joinpath(f'{role}-log.md').write_text("
        "'PASS\\n')\n"
        f'raise SystemExit({0 if succeeds else 3})\n',
        encoding='utf-8',
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def test_loop_runs_executor_then_reviewer(tmp_path, monkeypatch):
    executor = tmp_path / 'executor.py'
    reviewer = tmp_path / 'reviewer.py'
    _fake_agent(executor, succeeds=True)
    _fake_agent(reviewer, succeeds=True)

    result = main(
        [
            '--project-root',
            str(tmp_path),
            '--executor-command',
            str(executor),
            '--reviewer-command',
            str(reviewer),
        ]
    )

    assert result == 0
    summaries = list(
        (tmp_path / '.workspace/agent-acceptance').glob('*/leader-summary.json')
    )
    payload = json.loads(summaries[0].read_text())
    assert payload['result'] == 'PASS'
    assert payload['executor']['log_present'] is True
    assert payload['reviewer']['log_present'] is True


def test_loop_does_not_start_reviewer_after_executor_failure(tmp_path):
    executor = tmp_path / 'executor.py'
    reviewer = tmp_path / 'reviewer.py'
    _fake_agent(executor, succeeds=False)
    _fake_agent(reviewer, succeeds=True)

    result = main(
        [
            '--project-root',
            str(tmp_path),
            '--executor-command',
            str(executor),
            '--reviewer-command',
            str(reviewer),
        ]
    )

    assert result == 1
    summaries = list(
        (tmp_path / '.workspace/agent-acceptance').glob('*/leader-summary.json')
    )
    payload = json.loads(summaries[0].read_text())
    assert payload['result'] == 'FAIL'
    assert payload['reviewer']['exit_code'] == 125


def test_default_commands_use_ducx_username_and_yolo(monkeypatch):
    monkeypatch.delenv('PADDLE_PHI_EXECUTOR_CMD', raising=False)
    monkeypatch.delenv('PADDLE_PHI_REVIEWER_CMD', raising=False)

    assert _MODULE._command(None, 'PADDLE_PHI_EXECUTOR_CMD') == [
        'ducx',
        '--username',
        'lihaoyang08',
        '--yolo',
    ]
    assert _MODULE._command(None, 'PADDLE_PHI_REVIEWER_CMD') == [
        'ducx',
        '--username',
        'lihaoyang08',
        '--yolo',
    ]
