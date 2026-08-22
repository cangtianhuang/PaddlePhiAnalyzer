# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.

import json
from pathlib import Path

import paddle_phi_analyzer.agent_workflow as workflow
from paddle_phi_analyzer.agent_workflow import main


def _prepare(tmp_path: Path, mode: str = 'file') -> Path:
    original_module_available = workflow._module_available
    workflow._module_available = lambda name: name in {'pytest', 'ruff'}
    bin_dir = tmp_path / '.venv/bin'
    bin_dir.mkdir(parents=True)
    for name in ('pytest', 'ruff'):
        tool = bin_dir / name
        tool.write_text('#!/bin/sh\n', encoding='utf-8')
        tool.chmod(0o755)
    (tmp_path / 'configs').mkdir()
    for name in (
        'analysis-target.json',
        'paddle-source.lock.json',
        'header-profile.lock.json',
    ):
        (tmp_path / 'configs' / name).write_text('{}\n', encoding='utf-8')
    schema_dir = tmp_path / 'schemas/phi-boundary'
    schema_dir.mkdir(parents=True)
    (schema_dir / 'test.schema.json').write_text('{}\n', encoding='utf-8')
    plugin = tmp_path / 'plugins/paddle-phi-analyzer/scripts/phi-tool'
    plugin.parent.mkdir(parents=True)
    plugin.write_text('#!/bin/sh\n', encoding='utf-8')
    plugin.chmod(0o755)
    target = (
        tmp_path / 'configs/analysis-target.json'
        if mode == 'kernel'
        else tmp_path / 'target.json'
    )
    target.write_text('{}\n', encoding='utf-8')
    try:
        assert (
            main(
                [
                    'prepare',
                    '--project-root',
                    str(tmp_path),
                    '--mode',
                    mode,
                    '--target',
                    str(target),
                ]
            )
            == 0
        )
    finally:
        workflow._module_available = original_module_available
    manifests = list(
        (tmp_path / '.workspace/agent-workflow').glob(
            '*/workflow-manifest.json'
        )
    )
    assert len(manifests) == 1
    return manifests[0].parent


def test_prepare_creates_unified_tasks_and_manifest(tmp_path, capsys):
    run_dir = _prepare(tmp_path, 'kernel')
    manifest = json.loads((run_dir / 'workflow-manifest.json').read_text())
    assert manifest['mode'] == 'kernel'
    assert manifest['status'] == 'WAITING_EXECUTOR'
    assert (run_dir / 'executor/prompt.txt').is_file()
    assert (run_dir / 'reviewer/prompt.txt').is_file()
    assert '主 Agent 必须先创建 Executor' in manifest['child_agent_start']
    assert 'next_allowed_tools' in (run_dir / 'executor/prompt.txt').read_text()
    prompt = (run_dir / 'executor/prompt.txt').read_text()
    assert 'run-list --project-root .' in prompt
    assert '--source-lock configs/paddle-source.lock.json' in prompt
    assert '每次工具调用都必须在日志中记录完整命令' in prompt
    assert capsys.readouterr().out


def test_finalize_requires_structured_child_results(tmp_path):
    run_dir = _prepare(tmp_path)
    assert (
        main(
            [
                'finalize',
                '--run-dir',
                str(run_dir),
                '--executor-exit-code',
                '3',
                '--reviewer-exit-code',
                '125',
            ]
        )
        == 1
    )
    payload = json.loads((run_dir / 'leader-summary.json').read_text())
    assert payload['result'] == 'FAIL'
    assert payload['reviewer']['exit_code'] == 125
    assert payload['reviewer']['skipped'] is True


def test_finalize_passes_only_with_both_logs_and_results(tmp_path):
    run_dir = _prepare(tmp_path)
    (run_dir / 'executor/executor-log.md').write_text('PASS\n')
    (run_dir / 'reviewer/review-log.md').write_text('PASS\n')
    (run_dir / 'executor/executor-result.json').write_text(
        '{"status":"PASS"}\n'
    )
    (run_dir / 'reviewer/reviewer-result.json').write_text(
        '{"result":"PASS"}\n'
    )
    assert (
        main(
            [
                'finalize',
                '--run-dir',
                str(run_dir),
                '--executor-exit-code',
                '0',
                '--reviewer-exit-code',
                '0',
            ]
        )
        == 0
    )
    payload = json.loads((run_dir / 'leader-summary.json').read_text())
    assert payload['result'] == 'PASS'
    assert 'analysis conclusion' in (run_dir / 'leader-summary.md').read_text()


def test_finalize_cannot_run_twice(tmp_path):
    run_dir = _prepare(tmp_path)
    for path in (
        run_dir / 'executor/executor-log.md',
        run_dir / 'reviewer/review-log.md',
        run_dir / 'executor/executor-result.json',
        run_dir / 'reviewer/reviewer-result.json',
    ):
        path.write_text('{"status":"PASS"}\n')
    arguments = [
        'finalize',
        '--run-dir',
        str(run_dir),
        '--executor-exit-code',
        '0',
        '--reviewer-exit-code',
        '0',
    ]
    assert main(arguments) == 0
    try:
        main(arguments)
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError('second finalize unexpectedly succeeded')


def test_prepare_rejects_target_outside_project(tmp_path):
    target = tmp_path.parent / 'outside.json'
    target.write_text('{}\n', encoding='utf-8')
    try:
        main(
            [
                'prepare',
                '--project-root',
                str(tmp_path),
                '--mode',
                'file',
                '--target',
                str(target),
            ]
        )
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError('outside target unexpectedly accepted')


def test_finalize_rejects_manifest_path_escape(tmp_path):
    run_dir = _prepare(tmp_path)
    manifest_path = run_dir / 'workflow-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['executor']['log'] = (tmp_path / 'outside.log').as_posix()
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    try:
        main(
            [
                'finalize',
                '--run-dir',
                str(run_dir),
                '--executor-exit-code',
                '3',
                '--reviewer-exit-code',
                '0',
            ]
        )
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError('manifest path escape unexpectedly accepted')


def test_finalize_rejects_fixed_layout_path_change(tmp_path):
    run_dir = _prepare(tmp_path)
    manifest_path = run_dir / 'workflow-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['reviewer']['log'] = (run_dir / 'reviewer' / 'wrong.md').as_posix()
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    with __import__('pytest').raises(SystemExit) as error:
        main(
            [
                'finalize',
                '--run-dir',
                str(run_dir),
                '--executor-exit-code',
                '3',
                '--reviewer-exit-code',
                '0',
            ]
        )
    assert error.value.code == 2


def test_finalize_rejects_manifest_outside_workflow_root(tmp_path):
    run_dir = _prepare(tmp_path)
    manifest_path = run_dir / 'workflow-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['run_dir'] = str(tmp_path / 'other')
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    with __import__('pytest').raises(SystemExit) as error:
        main(
            [
                'finalize',
                '--run-dir',
                str(run_dir),
                '--executor-exit-code',
                '3',
                '--reviewer-exit-code',
                '0',
            ]
        )
    assert error.value.code == 2


def test_finalize_rejects_non_object_result(tmp_path):
    run_dir = _prepare(tmp_path)
    (run_dir / 'executor/executor-log.md').write_text('PASS\n')
    (run_dir / 'reviewer/review-log.md').write_text('PASS\n')
    (run_dir / 'executor/executor-result.json').write_text('[]\n')
    (run_dir / 'reviewer/reviewer-result.json').write_text('{}\n')
    try:
        main(
            [
                'finalize',
                '--run-dir',
                str(run_dir),
                '--executor-exit-code',
                '0',
                '--reviewer-exit-code',
                '0',
            ]
        )
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError('non-object result unexpectedly accepted')


def test_finalize_rejects_empty_result_object(tmp_path):
    run_dir = _prepare(tmp_path)
    (run_dir / 'executor/executor-log.md').write_text('PASS\n')
    (run_dir / 'reviewer/review-log.md').write_text('PASS\n')
    (run_dir / 'executor/executor-result.json').write_text('{}\n')
    (run_dir / 'reviewer/reviewer-result.json').write_text(
        '{"status":"PASS"}\n'
    )
    with __import__('pytest').raises(SystemExit) as error:
        main(
            [
                'finalize',
                '--run-dir',
                str(run_dir),
                '--executor-exit-code',
                '0',
                '--reviewer-exit-code',
                '0',
            ]
        )
    assert error.value.code == 2


def test_finalize_rejects_non_success_result(tmp_path):
    run_dir = _prepare(tmp_path)
    (run_dir / 'executor/executor-log.md').write_text('PASS\n')
    (run_dir / 'reviewer/review-log.md').write_text('PASS\n')
    (run_dir / 'executor/executor-result.json').write_text(
        '{"status":"FAIL"}\n'
    )
    (run_dir / 'reviewer/reviewer-result.json').write_text(
        '{"result":"PASS"}\n'
    )
    with __import__('pytest').raises(SystemExit) as error:
        main(
            [
                'finalize',
                '--run-dir',
                str(run_dir),
                '--executor-exit-code',
                '0',
                '--reviewer-exit-code',
                '0',
            ]
        )
    assert error.value.code == 2


def test_prepare_runs_environment_gate(tmp_path):
    target = tmp_path / 'target.json'
    target.write_text('{}\n', encoding='utf-8')
    try:
        main(
            [
                'prepare',
                '--project-root',
                str(tmp_path),
                '--mode',
                'file',
                '--target',
                str(target),
            ]
        )
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError('prepare bypassed environment gate')
