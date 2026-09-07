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

from pathlib import Path

SKILL_ROOT = Path('plugins/paddle-phi-analyzer/skills/phi-dev-loop')
DISPATCH = SKILL_ROOT / 'references' / 'dispatch.md'
EXPERIMENT = SKILL_ROOT / 'references' / 'experiment.md'
TIPS = Path('docs/dev-loop/tips.md')


def _completion_criterion(text: str) -> str:
    for line in text.splitlines():
        if line.startswith('完成条件：'):
            return line
    raise AssertionError('missing 完成条件')


def _parse_task_tier_table(text: str) -> dict[str, str]:
    lines = text.splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.strip() == '## 任务 → 档':
            start = index + 1
            break
    assert start is not None, 'missing ## 任务 → 档'

    rows: dict[str, str] = {}
    seen_table = False
    for line in lines[start:]:
        if line.startswith('## '):
            break
        stripped = line.strip()
        if not stripped.startswith('|'):
            if seen_table:
                break
            continue
        cells = [cell.strip() for cell in stripped.strip('|').split('|')]
        if len(cells) < 2:
            continue
        if cells[0] in {'任务', ''} or set(cells[0]) <= {'-', ':'}:
            seen_table = True
            continue
        seen_table = True
        rows[cells[0]] = cells[1].strip('`')
    assert rows, 'empty 任务 → 档 table'
    return rows


def test_dispatch_task_tier_table():
    table = _parse_task_tier_table(DISPATCH.read_text(encoding='utf-8'))

    assert table['GUARD'] == 'low'
    assert table['SELECT'] == 'low'
    assert table['RECORD'] == 'low'
    assert table['EXPERIMENT'] == 'low'
    assert table['CLASSIFY'] == 'mid'
    assert table['ANALYZE'] == 'high'
    assert table['REPAIR'] == 'high'
    assert table['IMPLEMENT'] == 'high'
    assert table['HYGIENE 删除/文档'] == 'mid'
    assert table['HYGIENE 加深模块'] == 'high'
    assert 'REVIEW' not in table


def test_dispatch_prompt_must_name_tier():
    criterion = _completion_criterion(DISPATCH.read_text(encoding='utf-8'))

    assert 'prompt' in criterion
    assert '必须写出所用档位' in criterion
    assert '`low` / `mid` / `high`' in criterion


def test_experiment_halt_and_tip_are_checkable():
    criterion = _completion_criterion(EXPERIMENT.read_text(encoding='utf-8'))

    assert '`docs/dev-loop/state.json`' in criterion
    assert '`halt`' in criterion
    assert '非空字符串' in criterion
    assert '`STATE.md`' in criterion
    assert '以 `- ` 开头' in criterion


def test_tips_body_bullets_are_nonempty_oneliners():
    lines = TIPS.read_text(encoding='utf-8').splitlines()
    assert lines and lines[0].startswith('#')
    bullets = [line for line in lines[1:] if line.startswith('- ')]

    assert bullets
    for bullet in bullets:
        body = bullet[2:].strip()
        assert body
        assert '\n' not in body
    assert any('分析 cache' in bullet for bullet in bullets)
    implement = (SKILL_ROOT / 'references' / 'implement.md').read_text(
        encoding='utf-8'
    )
    criterion = _completion_criterion(implement)
    assert 'tips.md' in criterion
    assert '一次只实现一条' in implement
    assert '分析 cache' in implement
