#!/usr/bin/env python3
"""Prepare and summarize a two-child-agent acceptance run.

The leader Agent owns child-agent creation. This script only writes task
files, validates the two child results, and produces a leader summary.
It never starts ducX or any other Agent process.
"""

from __future__ import annotations

import argparse
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path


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
    return f"""你是 {role} 子 Agent，正在进行只针对框架的验收。
项目根目录：{project_root}
验收目录：{workdir}
验收路线：{scenario}
{extra}
请先阅读 AGENTS.md 和
docs/superpowers/plans/2026-08-12-agent-framework-acceptance.md。
不要创建新的正式 Kernel 运行，不要读取新的 Paddle Kernel 源码。
不要修改项目代码、.workspace/paddle、CUDA 或已有运行。
只能使用合成 fixture 或已经完成的 REPORTED 报告回放。
将完整过程写入 {workdir / log_name}，包括命令、退出码、状态、证据编号、
不确定项和明确的 PASS/FAIL。工具报错后立即停止并记录。
"""


def _new_run(project_root: Path, scenario: str) -> dict[str, object]:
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
    _write(
        executor_dir / 'prompt.txt',
        _prompt('executor', project_root, executor_dir, scenario),
    )
    _write(
        reviewer_dir / 'prompt.txt',
        _prompt('reviewer', project_root, reviewer_dir, scenario),
    )
    manifest = {
        'schema_version': 2,
        'scenario': scenario,
        'status': 'WAITING_EXECUTOR',
        'run_dir': root.as_posix(),
        'executor_prompt': (executor_dir / 'prompt.txt').as_posix(),
        'executor_log': (executor_dir / 'executor-log.md').as_posix(),
        'reviewer_prompt': (reviewer_dir / 'prompt.txt').as_posix(),
        'reviewer_log': (reviewer_dir / 'review-log.md').as_posix(),
        'child_agent_start': (
            '主 Agent 必须明确创建 executor 子 Agent；其完成并确认日志后，'
            '再明确创建 reviewer 子 Agent。'
        ),
    }
    _write(
        root / 'acceptance-manifest.json',
        json.dumps(manifest, indent=2, ensure_ascii=False) + '\n',
    )
    return manifest


def _summary(
    root: Path,
    scenario: str,
    executor_code: int,
    reviewer_code: int,
) -> dict[str, object]:
    executor_log = root / 'executor' / 'executor-log.md'
    reviewer_log = root / 'reviewer' / 'review-log.md'
    payload = {
        'schema_version': 2,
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
    _write(
        root / 'leader-summary.json',
        json.dumps(payload, indent=2, ensure_ascii=False) + '\n',
    )
    _write(
        root / 'leader-summary.md',
        '\n'.join(
            [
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
                'This summary records orchestration facts only. The reviewer log is the authority for findings.',
                '',
            ]
        ),
    )
    return payload


def _prepare(args: argparse.Namespace) -> int:
    manifest = _new_run(args.project_root.resolve(), args.scenario)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _finalize(args: argparse.Namespace) -> int:
    root = args.run_dir.resolve()
    manifest_path = root / 'acceptance-manifest.json'
    if not manifest_path.is_file():
        raise ValueError(f'acceptance manifest not found: {manifest_path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    payload = _summary(
        root,
        manifest['scenario'],
        args.executor_exit_code,
        args.reviewer_exit_code
        if args.executor_exit_code == 0
        and (root / 'executor/executor-log.md').is_file()
        else 125,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload['result'] == 'PASS' else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    prepare = subparsers.add_parser(
        'prepare', help='create child-agent task files'
    )
    prepare.add_argument('--project-root', type=Path, default=Path('.'))
    prepare.add_argument(
        '--scenario',
        choices=('report-replay', 'state-contract'),
        default='report-replay',
    )
    prepare.set_defaults(handler=_prepare)
    finalize = subparsers.add_parser(
        'finalize', help='validate logs and write leader summary'
    )
    finalize.add_argument('--run-dir', type=Path, required=True)
    finalize.add_argument('--executor-exit-code', type=int, default=0)
    finalize.add_argument('--reviewer-exit-code', type=int, default=0)
    finalize.set_defaults(handler=_finalize)
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
