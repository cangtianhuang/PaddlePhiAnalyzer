# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");

import importlib.util
import json
from pathlib import Path

_MODULE_SPEC = importlib.util.spec_from_file_location(
    'run_agent_acceptance_loop',
    Path('scripts/run-agent-acceptance-loop.py'),
)
assert _MODULE_SPEC is not None and _MODULE_SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_MODULE_SPEC)
_MODULE_SPEC.loader.exec_module(_MODULE)
main = _MODULE.main


def _manifest(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    assert main(['prepare', '--project-root', str(tmp_path)]) == 0
    manifests = list(
        (tmp_path / '.workspace/agent-acceptance').glob(
            '*/acceptance-manifest.json'
        )
    )
    path = manifests[0]
    return path.parent, json.loads(path.read_text())


def test_prepare_creates_explicit_child_agent_tasks(tmp_path):
    root, manifest = _manifest(tmp_path)

    assert manifest['status'] == 'WAITING_EXECUTOR'
    assert (root / 'executor/prompt.txt').is_file()
    assert (root / 'reviewer/prompt.txt').is_file()
    assert '主 Agent 必须明确创建' in manifest['child_agent_start']


def test_finalize_runs_only_from_child_results(tmp_path):
    root, _ = _manifest(tmp_path)
    (root / 'executor/executor-log.md').write_text('PASS\n')
    (root / 'reviewer/review-log.md').write_text('PASS\n')

    assert (
        main(
            [
                'finalize',
                '--run-dir',
                str(root),
                '--executor-exit-code',
                '0',
                '--reviewer-exit-code',
                '0',
            ]
        )
        == 0
    )
    payload = json.loads((root / 'leader-summary.json').read_text())
    assert payload['result'] == 'PASS'


def test_finalize_skips_reviewer_when_executor_failed(tmp_path):
    root, _ = _manifest(tmp_path)
    assert (
        main(
            [
                'finalize',
                '--run-dir',
                str(root),
                '--executor-exit-code',
                '3',
                '--reviewer-exit-code',
                '0',
            ]
        )
        == 1
    )
    payload = json.loads((root / 'leader-summary.json').read_text())
    assert payload['result'] == 'FAIL'
    assert payload['reviewer']['exit_code'] == 125
