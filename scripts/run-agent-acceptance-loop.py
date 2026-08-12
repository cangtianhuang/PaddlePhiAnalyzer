#!/usr/bin/env python3
"""Run the external-agent framework acceptance loop.

The driver is deliberately an orchestrator, not an analysis agent. It starts
an executor, waits for its log, starts an independent reviewer, then writes a
leader summary. Agent commands are supplied by flags or environment variables
so the driver does not guess a local Codex installation.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path


def _command(value: str | None, env_name: str) -> list[str]:
    defaults = {
        'PADDLE_PHI_EXECUTOR_CMD': 'ducx --username lihaoyang08 --yolo',
        'PADDLE_PHI_REVIEWER_CMD': 'ducx --username lihaoyang08 --yolo',
    }
    raw = value or os.environ.get(env_name) or defaults[env_name]
    command = shlex.split(raw)
    if not command:
        raise ValueError(f'{env_name} is empty')
    return command


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')


def _prompt(role: str, project_root: Path, workdir: Path, scenario: str) -> str:
    log_name = 'executor-log.md' if role == 'executor' else 'review-log.md'
    extra = ''
    if role == 'reviewer':
        extra = (
            f'\nRead the executor log at {workdir.parent / "executor" / "executor-log.md"}. '
            'Do not trust its summary without checking the referenced files.\n'
        )
    return f"""You are the {role} Agent in a framework-only acceptance test.
Project root: {project_root}
Acceptance work directory: {workdir}
Scenario: {scenario}
{extra}
Read AGENTS.md and docs/superpowers/plans/2026-08-12-agent-framework-acceptance.md.
Do not create a new formal Kernel run. Do not read new Paddle Kernel source.
Do not modify project code, .workspace/paddle, CUDA, or an existing run.
Use only synthetic fixtures or the already completed REPORTED report replay.
Write your complete observations to {workdir / log_name}.
Include every command, exit code, relevant JSON status, evidence id, uncertainty,
and a clear PASS/FAIL conclusion. Stop immediately on a tool error and record it.
"""


def _run_agent(
    command: list[str],
    prompt: str,
    project_root: Path,
    workdir: Path,
    output_name: str,
) -> int:
    prompt_path = workdir / 'prompt.txt'
    _write(prompt_path, prompt)
    result = subprocess.run(
        [*command, prompt],
        cwd=project_root,
        env={**os.environ, 'PADDLE_PHI_ACCEPTANCE_DIR': str(workdir)},
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    _write(workdir / output_name, result.stdout)
    return result.returncode


def _summary(
    root: Path,
    scenario: str,
    executor_dir: Path,
    reviewer_dir: Path,
    executor_code: int,
    reviewer_code: int,
) -> dict[str, object]:
    executor_log = executor_dir / 'executor-log.md'
    reviewer_log = reviewer_dir / 'review-log.md'
    payload = {
        'schema_version': 1,
        'scenario': scenario,
        'executor': {
            'exit_code': executor_code,
            'log': executor_log.as_posix(),
            'log_present': executor_log.is_file(),
        },
        'reviewer': {
            'exit_code': reviewer_code,
            'log': reviewer_log.as_posix(),
            'log_present': reviewer_log.is_file(),
        },
        'result': (
            'PASS'
            if executor_code == 0
            and reviewer_code == 0
            and executor_log.is_file()
            and reviewer_log.is_file()
            else 'FAIL'
        ),
    }
    _write(root / 'leader-summary.json', json.dumps(payload, indent=2) + '\n')
    markdown = [
        '# Agent framework acceptance summary',
        '',
        f'**Result:** `{payload["result"]}`',
        '',
        f'- Scenario: `{scenario}`',
        f'- Executor exit code: `{executor_code}`',
        f'- Reviewer exit code: `{reviewer_code}`',
        f'- Executor log: `{executor_log}`',
        f'- Reviewer log: `{reviewer_log}`',
        '',
        'The leader summary reports orchestration facts only. The reviewer log is the authority for acceptance findings.',
        '',
    ]
    _write(root / 'leader-summary.md', '\n'.join(markdown))
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path('.'))
    parser.add_argument(
        '--scenario',
        choices=('report-replay', 'state-contract'),
        default='report-replay',
    )
    parser.add_argument('--executor-command')
    parser.add_argument('--reviewer-command')
    args = parser.parse_args(argv)
    project_root = args.project_root.resolve()
    try:
        executor_command = _command(
            args.executor_command, 'PADDLE_PHI_EXECUTOR_CMD'
        )
        reviewer_command = _command(
            args.reviewer_command, 'PADDLE_PHI_REVIEWER_CMD'
        )
    except ValueError as error:
        parser.error(str(error))
    stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')
    root = (
        project_root
        / '.workspace'
        / 'agent-acceptance'
        / f'{stamp}-{uuid.uuid4().hex[:8]}'
    )
    executor_dir = root / 'executor'
    reviewer_dir = root / 'reviewer'
    executor_dir.mkdir(parents=True)
    reviewer_dir.mkdir(parents=True)
    try:
        executor_code = _run_agent(
            executor_command,
            _prompt('executor', project_root, executor_dir, args.scenario),
            project_root,
            executor_dir,
            'executor-output.txt',
        )
    except FileNotFoundError as error:
        _write(executor_dir / 'executor-output.txt', str(error))
        executor_code = 127
    if executor_code != 0 or not (executor_dir / 'executor-log.md').is_file():
        reviewer_code = 125
    else:
        try:
            reviewer_code = _run_agent(
                reviewer_command,
                _prompt('reviewer', project_root, reviewer_dir, args.scenario),
                project_root,
                reviewer_dir,
                'reviewer-output.txt',
            )
        except FileNotFoundError as error:
            _write(reviewer_dir / 'reviewer-output.txt', str(error))
            reviewer_code = 127
    payload = _summary(
        root,
        args.scenario,
        executor_dir,
        reviewer_dir,
        executor_code,
        reviewer_code,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload['result'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
