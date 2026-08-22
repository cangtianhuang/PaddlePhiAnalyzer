"""Strict preparation and finalization for the unified Agent workflow.

This module deliberately does not start Agents or analyze Paddle sources.  The
leader Agent owns child-Agent creation; this module records the inputs and
verifies the resulting, structured files.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .runtime.schema_registry import all_schema_paths


class WorkflowError(ValueError):
    """Raised when the workflow contract is not satisfied."""


def _module_available(name: str) -> bool:
    return (
        subprocess.run(
            [
                sys.executable,
                '-c',
                f'import importlib.util; '
                f'raise SystemExit(importlib.util.find_spec({name!r}) is None)',
            ],
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding='utf-8')


def _project_root(value: Path) -> Path:
    return value.resolve()


def _prompt(
    role: str,
    project_root: Path,
    run_dir: Path,
    mode: str,
    target: Path,
    log_path: Path,
    result_path: Path,
) -> str:
    other = run_dir / 'executor' / 'executor-log.md'
    review_note = (
        f'\n先读取 Executor 日志：{other}\n'
        '独立复核引用的工具 JSON、evidence、manifest 和报告，不要只相信总结。\n'
        '同时审查测试框架、tool-contracts/result-semantics 文档以及 Executor 自身问题。\n'
        '发现问题按阻断、重要、一般、建议分类，并给出证据和最小复现。\n'
        if role == 'reviewer'
        else ''
    )
    environment_id = 'workspace-clang20.1.2-cuda13.0-python3.12'
    environment_note = (
        '所有执行工具、Python 依赖、Clang、protoc 和 CUDA headers 必须来自 '
        '.workspace，并在运行资料中记录环境指纹。'
    )
    kernel_start = (
        '首个命令必须精确使用：`plugins/paddle-phi-analyzer/scripts/phi-tool '
        'run-list --project-root .`。先检查是否存在相同目标和 commit 的可恢复运行；'
        '只有没有兼容运行时，才执行精确的 `plugins/paddle-phi-analyzer/scripts/phi-tool '
        'run-create --project-root . --source-lock configs/paddle-source.lock.json '
        '--target configs/analysis-target.json`。不要省略 `--source-lock`，不要先试错；'
        '任何非零退出码都必须立即停止，不得重试或创建替代运行。\n'
        if mode == 'kernel'
        else ''
    )
    transcript = (
        '每次工具调用都必须在日志中记录完整命令（含全部参数）、退出码和原始结构化 stdout JSON；'
        '不得只记录分组摘要。\n'
    )
    return f"""你是 {role} 子 Agent，执行统一 PaddlePhiAnalyzer 工作流。
项目根目录：{project_root}
工作目录：{run_dir}
模式：{mode}
执行环境：{environment_id}。{environment_note}
目标：{target}
{review_note}
{kernel_start}{transcript}
严格边界：不得启动其他 Agent 或 ducX；不得修改正式运行、.workspace/paddle、CUDA
或固定配置。遇到门禁、工具或状态错误立即停止，不重试、不创建替代运行。
{('Kernel 模式必须严格按 next_allowed_tools 调用 phi-tool run-*，从 run-list 开始。' if mode == 'kernel' else 'File 模式只能检查 manifest 指定的文件或临时 fixture。')}
完整记录命令、退出码、结构化输出、run_id/evidence_id（如有）、不确定项和结论。
将过程写入：{log_path}
将结构化结果写入：{result_path}
"""


def _new_run(project_root: Path, mode: str, target: Path) -> dict[str, Any]:
    target = (
        (project_root / target).resolve()
        if not target.is_absolute()
        else target.resolve()
    )
    if not target.is_file():
        raise WorkflowError(f'target file not found: {target}')
    if not target.is_relative_to(project_root):
        raise WorkflowError('target must be inside project root')
    expected_kernel_target = (
        project_root / 'configs/analysis-target.json'
    ).resolve()
    if mode == 'kernel' and target != expected_kernel_target:
        raise WorkflowError(
            'kernel target must be configs/analysis-target.json'
        )
    stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')
    run_dir = (
        project_root
        / '.workspace'
        / 'agent-workflow'
        / f'{stamp}-{uuid.uuid4().hex[:8]}'
    )
    executor_dir = run_dir / 'executor'
    reviewer_dir = run_dir / 'reviewer'
    executor_dir.mkdir(parents=True)
    reviewer_dir.mkdir(parents=True)
    executor_log = executor_dir / 'executor-log.md'
    reviewer_log = reviewer_dir / 'review-log.md'
    executor_result = executor_dir / 'executor-result.json'
    reviewer_result = reviewer_dir / 'reviewer-result.json'
    _write(
        executor_dir / 'prompt.txt',
        _prompt(
            'executor',
            project_root,
            run_dir,
            mode,
            target,
            executor_log,
            executor_result,
        ),
    )
    _write(
        reviewer_dir / 'prompt.txt',
        _prompt(
            'reviewer',
            project_root,
            run_dir,
            mode,
            target,
            reviewer_log,
            reviewer_result,
        ),
    )
    manifest = {
        'schema_version': 1,
        'status': 'WAITING_EXECUTOR',
        'project_root': project_root.as_posix(),
        'mode': mode,
        'environment_id': 'workspace-clang20.1.2-cuda13.0-python3.12',
        'target': target.as_posix(),
        'run_dir': run_dir.as_posix(),
        'policy': (
            {
                'allowed_paths': [
                    target.as_posix(),
                    executor_result.as_posix(),
                    reviewer_result.as_posix(),
                ],
                'allowed_commands': ['file inspection', 'fixture tests'],
                'output_policy': 'only executor/reviewer logs and result JSON',
            }
            if mode == 'file'
            else {
                'allowed_paths': [target.as_posix()],
                'allowed_commands': [
                    'phi-tool run-list',
                    'phi-tool run-* allowed by next_allowed_tools',
                ],
                'output_policy': 'only formal tool outputs and child logs',
                'start': 'run-list',
                'forbidden': [
                    'source outside current target',
                    'new kernel target',
                ],
            }
        ),
        'executor': {
            'prompt': (executor_dir / 'prompt.txt').as_posix(),
            'log': executor_log.as_posix(),
            'result': executor_result.as_posix(),
        },
        'reviewer': {
            'prompt': (reviewer_dir / 'prompt.txt').as_posix(),
            'log': reviewer_log.as_posix(),
            'result': reviewer_result.as_posix(),
        },
        'child_agent_start': (
            '主 Agent 必须先创建 Executor，确认其日志后再创建 Reviewer。'
        ),
    }
    _write(
        run_dir / 'workflow-manifest.json',
        json.dumps(manifest, indent=2, ensure_ascii=False) + '\n',
    )
    return manifest


def _check(project_root: Path) -> dict[str, Any]:
    if not project_root.is_dir():
        raise WorkflowError(f'project root does not exist: {project_root}')
    required_files = [
        project_root / 'configs/analysis-target.json',
        project_root / 'configs/paddle-source.lock.json',
        project_root / 'configs/header-profile.lock.json',
        project_root / 'plugins/paddle-phi-analyzer/scripts/phi-tool',
    ]
    schema_dir = project_root / 'schemas/phi-boundary'
    missing = [str(path) for path in required_files if not path.is_file()]
    for path in required_files[:3]:
        if path.is_file():
            try:
                value = json.loads(path.read_text(encoding='utf-8'))
            except (OSError, json.JSONDecodeError) as error:
                raise WorkflowError(
                    f'invalid JSON configuration: {path}'
                ) from error
            if not isinstance(value, dict):
                raise WorkflowError(
                    f'configuration must be a JSON object: {path}'
                )
    schemas = (
        list(all_schema_paths(project_root)) if schema_dir.is_dir() else []
    )
    if not schemas:
        missing.append(str(schema_dir))
    for path in schemas:
        try:
            value = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as error:
            raise WorkflowError(f'invalid schema JSON: {path}') from error
        if not isinstance(value, dict):
            raise WorkflowError(f'schema must be a JSON object: {path}')
    plugin = required_files[3]
    if plugin.is_file() and not plugin.stat().st_mode & 0o111:
        raise WorkflowError(f'plugin is not executable: {plugin}')
    if (sys.version_info.major, sys.version_info.minor) < (3, 10):
        raise WorkflowError(
            'Python >=3.10 is required, got '
            f'{sys.version_info.major}.{sys.version_info.minor}'
        )

    commands = {
        name: f'{sys.executable} -m {name}' if _module_available(name) else None
        for name in ('pytest', 'ruff')
    }
    missing.extend(name for name, path in commands.items() if path is None)
    if missing:
        raise WorkflowError(
            'required workflow inputs are missing: ' + ', '.join(missing)
        )
    return {
        'python': sys.executable,
        'commands': commands,
        'files': [str(p) for p in required_files],
        'schema_dir': str(schema_dir),
    }


def _load_manifest(root: Path) -> dict[str, Any]:
    path = root / 'workflow-manifest.json'
    if path.is_symlink():
        raise WorkflowError(f'workflow manifest must not be a symlink: {path}')
    if not path.is_file():
        raise WorkflowError(f'workflow manifest not found: {path}')
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as error:
        raise WorkflowError(
            f'workflow manifest is not valid JSON: {path}'
        ) from error
    if not isinstance(value, dict) or value.get('schema_version') != 1:
        raise WorkflowError('unsupported workflow manifest')
    if value.get('run_dir') != root.as_posix():
        raise WorkflowError(
            'manifest run_dir does not match requested directory'
        )
    if value.get('mode') not in ('kernel', 'file'):
        raise WorkflowError('manifest mode must be kernel or file')
    project_root = Path(value.get('project_root', '')).resolve()
    expected_parent = (project_root / '.workspace' / 'agent-workflow').resolve()
    if root.parent != expected_parent:
        raise WorkflowError(
            'run directory is outside project workflow directory'
        )
    target = Path(value.get('target', '')).resolve()
    if not target.is_file() or not target.is_relative_to(project_root):
        raise WorkflowError('manifest target must be a project-root file')
    if value.get('status') != 'WAITING_EXECUTOR':
        raise WorkflowError('manifest status must be WAITING_EXECUTOR')
    policy = value.get('policy')
    if not isinstance(policy, dict):
        raise WorkflowError('manifest policy is required')
    allowed_paths = policy.get('allowed_paths')
    allowed_commands = policy.get('allowed_commands')
    if not isinstance(allowed_paths, list) or not isinstance(
        allowed_commands, list
    ):
        raise WorkflowError('manifest policy lists are required')
    if value['mode'] == 'file':
        expected_policy = {
            'allowed_paths': [
                target.as_posix(),
                (root / 'executor/executor-result.json').as_posix(),
                (root / 'reviewer/reviewer-result.json').as_posix(),
            ],
            'allowed_commands': ['file inspection', 'fixture tests'],
            'output_policy': 'only executor/reviewer logs and result JSON',
        }
    else:
        expected_policy = {
            'allowed_paths': [target.as_posix()],
            'allowed_commands': [
                'phi-tool run-list',
                'phi-tool run-* allowed by next_allowed_tools',
            ],
            'output_policy': 'only formal tool outputs and child logs',
            'start': 'run-list',
            'forbidden': ['source outside current target', 'new kernel target'],
        }
    if policy != expected_policy:
        raise WorkflowError('manifest policy does not match fixed mode policy')
    for role in ('executor', 'reviewer'):
        record = value.get(role)
        if not isinstance(record, dict):
            raise WorkflowError(f'manifest is missing {role} record')
        for field in ('prompt', 'log', 'result'):
            path = _manifest_path(record.get(field), root, f'{role}.{field}')
            expected = (
                root
                / role
                / {
                    'prompt': 'prompt.txt',
                    'log': 'executor-log.md'
                    if role == 'executor'
                    else 'review-log.md',
                    'result': 'executor-result.json'
                    if role == 'executor'
                    else 'reviewer-result.json',
                }[field]
            )
            if path != expected:
                raise WorkflowError(
                    f'manifest path does not match fixed layout: {role}.{field}'
                )
            if field == 'prompt':
                if not path.is_file():
                    raise WorkflowError(f'missing prompt: {path}')
                prompt = path.read_text(encoding='utf-8')
                if value['mode'] not in prompt or str(target) not in prompt:
                    raise WorkflowError(
                        f'prompt does not match manifest: {path}'
                    )
    return value


def _manifest_path(value: Any, root: Path, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise WorkflowError(f'manifest field must be a path: {field}')
    path = Path(value).resolve()
    if not path.is_relative_to(root):
        raise WorkflowError(f'manifest path escapes run directory: {field}')
    return path


def _result_object(path: Path, field: str) -> bool:
    if not path.is_file():
        return False
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as error:
        raise WorkflowError(f'invalid result JSON: {field}') from error
    valid = {'PASS', 'OK', 'SUCCESS', 'pass', 'ok', 'success'}
    if not isinstance(value, dict) or not any(
        isinstance(value.get(key), str) and value.get(key) in valid
        for key in ('status', 'result')
    ):
        raise WorkflowError(
            f'result JSON must be an object with status or result: {field}'
        )
    return True


def _finalize(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    root = args.run_dir.resolve()
    manifest = _load_manifest(root)
    summary_path = root / 'leader-summary.json'
    summary_md = root / 'leader-summary.md'
    if summary_path.exists() or summary_md.exists():
        raise WorkflowError(f'workflow already finalized: {summary_path}')
    executor = manifest.get('executor')
    reviewer = manifest.get('reviewer')
    if not isinstance(executor, dict) or not isinstance(reviewer, dict):
        raise WorkflowError('manifest is missing executor/reviewer records')
    executor_log = _manifest_path(executor.get('log'), root, 'executor.log')
    reviewer_log = _manifest_path(reviewer.get('log'), root, 'reviewer.log')
    _manifest_path(executor.get('prompt'), root, 'executor.prompt')
    _manifest_path(reviewer.get('prompt'), root, 'reviewer.prompt')
    executor_result = _manifest_path(
        executor.get('result'), root, 'executor.result'
    )
    reviewer_result = _manifest_path(
        reviewer.get('result'), root, 'reviewer.result'
    )
    executor_ok = (
        args.executor_exit_code == 0
        and executor_log.is_file()
        and _result_object(executor_result, 'executor.result')
    )
    reviewer_skipped = not executor_ok
    reviewer_code = args.reviewer_exit_code
    if not executor_ok and (
        reviewer_code != 125
        or reviewer_log.exists()
        or reviewer_result.exists()
    ):
        raise WorkflowError('reviewer must be skipped with exit code 125')
    reviewer_ok = executor_ok and (
        reviewer_code == 0
        and reviewer_log.is_file()
        and _result_object(reviewer_result, 'reviewer.result')
    )
    payload = {
        'schema_version': 1,
        'mode': manifest.get('mode'),
        'target': manifest.get('target'),
        'executor': {
            'exit_code': args.executor_exit_code,
            'log': str(executor_log),
            'result': str(executor_result),
            'files_present': executor_log.is_file()
            and executor_result.is_file(),
        },
        'reviewer': {
            'exit_code': reviewer_code,
            'skipped': reviewer_skipped,
            'log': str(reviewer_log),
            'result': str(reviewer_result),
            'files_present': reviewer_log.is_file()
            and reviewer_result.is_file(),
        },
        'result': 'PASS' if executor_ok and reviewer_ok else 'FAIL',
    }
    _write(
        summary_path, json.dumps(payload, indent=2, ensure_ascii=False) + '\n'
    )
    _write(
        summary_md,
        '\n'.join(
            [
                '# Agent workflow summary',
                '',
                f'**Result:** `{payload["result"]}`',
                '',
                f'- Mode: `{payload["mode"]}`',
                f'- Target: `{payload["target"]}`',
                f'- Executor exit code: `{args.executor_exit_code}`',
                f'- Reviewer exit code: `{reviewer_code}`',
                f'- Reviewer skipped: `{reviewer_skipped}`',
                '',
                'This summary records orchestration facts only; it does not provide an analysis conclusion.',
                '',
            ]
        ),
    )
    return payload, 0 if payload['result'] == 'PASS' else 1


def _prepare(args: argparse.Namespace) -> int:
    project_root = _project_root(args.project_root)
    _check(project_root)
    print(
        json.dumps(
            _new_run(project_root, args.mode, args.target),
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    check = sub.add_parser('check')
    check.add_argument('--project-root', type=Path, default=Path('.'))
    check.set_defaults(
        handler=lambda args: (
            print(
                json.dumps(_check(_project_root(args.project_root)), indent=2)
            )
            or 0
        )
    )
    prepare = sub.add_parser('prepare')
    prepare.add_argument('--project-root', type=Path, default=Path('.'))
    prepare.add_argument('--mode', choices=('kernel', 'file'), required=True)
    prepare.add_argument('--target', type=Path, required=True)
    prepare.set_defaults(handler=_prepare)
    finalize = sub.add_parser('finalize')
    finalize.add_argument('--run-dir', type=Path, required=True)
    finalize.add_argument('--executor-exit-code', type=int, required=True)
    finalize.add_argument('--reviewer-exit-code', type=int, required=True)
    finalize.set_defaults(handler=_finalize)
    args = parser.parse_args(argv)
    try:
        result = args.handler(args)
        return result[1] if isinstance(result, tuple) else result
    except (OSError, WorkflowError, KeyError, TypeError) as error:
        parser.error(str(error))
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
