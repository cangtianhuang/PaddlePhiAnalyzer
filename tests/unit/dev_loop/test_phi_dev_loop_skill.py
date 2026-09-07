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
from pathlib import Path

SKILL_ROOT = Path('plugins/paddle-phi-analyzer/skills/phi-dev-loop')
DOCS_ROOT = Path('docs/dev-loop')


def test_phi_dev_loop_skill_is_discoverable():
    skill = (SKILL_ROOT / 'SKILL.md').read_text(encoding='utf-8')
    agents = Path('AGENTS.md').read_text(encoding='utf-8')

    pointer = agents.split('## 分析任务', 1)[0]
    assert 'name: phi-dev-loop' in skill
    assert '继续开发循环' in skill
    assert 'UNKNOWN' in skill
    assert 'analyze-phi-kernel' in agents
    assert 'phi-dev-loop' in agents
    assert '继续开发循环' in pointer
    assert 'docs/dev-loop/STATE.md' in agents
    assert 'docs/agent-onboarding.md' in agents
    onboarding = Path('docs/agent-onboarding.md').read_text(encoding='utf-8')
    assert 'analyze-phi-kernel' in onboarding
    assert 'phi-dev-loop' in onboarding
    assert '完成条件' in onboarding


def test_phi_dev_loop_references_are_complete():
    names = {path.name for path in (SKILL_ROOT / 'references').glob('*.md')}
    assert names == {
        'analyze.md',
        'classify.md',
        'dispatch.md',
        'experiment.md',
        'guards.md',
        'hygiene.md',
        'implement.md',
        'record.md',
        'repair.md',
        'select.md',
    }
    assert not (SKILL_ROOT / 'references' / 'report.md').exists()


def test_select_skill_matches_resume_then_scan():
    select_md = (SKILL_ROOT / 'references' / 'select.md').read_text(
        encoding='utf-8'
    )

    assert '脚本先把 `next=select` 的开放卡片记为 `skipped`' in select_md
    assert '再恢复其余仍开放、修复次数未满的案例' in select_md
    assert '更新 `docs/dev-loop/corpus.json`' in select_md
    assert '共用形态 `kernels`' in select_md
    assert '目录穷尽后恢复' not in select_md


def test_guards_split_toolchain_halt_from_hygiene():
    guards = (SKILL_ROOT / 'references' / 'guards.md').read_text(
        encoding='utf-8'
    )
    hygiene = (SKILL_ROOT / 'references' / 'hygiene.md').read_text(
        encoding='utf-8'
    )

    assert 'halt' in guards
    assert 'clang++' in guards
    assert 'toolchain' in guards
    assert '任一为红 → `phase=HYGIENE`' not in guards
    assert 'phase=HYGIENE' in guards
    assert '工具链 / 环境失败是停止' in hygiene


def test_record_close_case_returns_to_guard_not_select():
    record = (SKILL_ROOT / 'references' / 'record.md').read_text(
        encoding='utf-8'
    )
    close_lines = [line for line in record.splitlines() if '关闭案例时' in line]

    assert close_lines
    close = '\n'.join(close_lines)
    assert 'analyze_rounds_since_hygiene' in close
    assert '`phase=GUARD`' in close
    assert (
        '关闭案例时 `analyze_rounds_since_hygiene` +1；`phase=SELECT`'
        not in record
    )
    assert '`phase=SELECT`' not in close


def test_dev_loop_state_files_exist():
    for relative in (
        'STATE.md',
        'state.json',
        'corpus.json',
        'tips.md',
        'card.schema.json',
        'README.md',
    ):
        assert (DOCS_ROOT / relative).is_file()
    assert '分析 cache' in (DOCS_ROOT / 'tips.md').read_text(encoding='utf-8')


def test_consecutive_repair_commits_stays_deleted():
    state = json.loads((DOCS_ROOT / 'state.json').read_text(encoding='utf-8'))
    repair = (SKILL_ROOT / 'references' / 'repair.md').read_text(
        encoding='utf-8'
    )

    assert 'consecutive_repair_commits' not in state
    assert 'consecutive_repair_commits' not in repair
    assert state['max_repair_attempts'] == 10
    assert 'analyze_rounds_since_hygiene' in state
    implement = (SKILL_ROOT / 'references' / 'implement.md').read_text(
        encoding='utf-8'
    )
    skill = (SKILL_ROOT / 'SKILL.md').read_text(encoding='utf-8')
    assert 'IMPLEMENT' in skill
    assert '一次只实现一条' in implement
    assert '分析 cache 默认不开发' in implement
