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
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from paddle_phi_analyzer.frontend.workspace import load_kernel_target

SCRIPT = Path('scripts/select_dev_loop_kernel.py')
OBJECTIVE = Path('examples/objectives/boundary-safety-v1.json')
CARD_SCHEMA = Path('docs/dev-loop/card.schema.json')


def load_select_module():
    spec = importlib.util.spec_from_file_location(
        'select_dev_loop_kernel', SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


select = load_select_module()


def _git(directory: Path, *arguments: str) -> str:
    result = subprocess.run(
        ['git', '-C', str(directory), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _write_kernel(path: Path, registration: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(registration + '\n', encoding='utf-8')


def _prepare_project(tmp_path: Path) -> tuple[Path, Path, str]:
    paddle = tmp_path / '.workspace' / 'paddle'
    _write_kernel(
        paddle / 'paddle/phi/kernels/gpu/alpha_kernel.cu',
        'PD_REGISTER_KERNEL('
        'alpha, GPU, ALL_LAYOUT, phi::AlphaKernel, float) {}',
    )
    _write_kernel(
        paddle / 'paddle/phi/kernels/impl/beta_kernel.cu',
        'PD_REGISTER_KERNEL(beta, GPU, ALL_LAYOUT, phi::BetaKernel, float) {}',
    )
    _write_kernel(
        paddle / 'paddle/phi/kernels/cpu/gamma_kernel.cc',
        'PD_REGISTER_KERNEL('
        'gamma, CPU, ALL_LAYOUT, phi::GammaKernel, float) {}',
    )
    _write_kernel(
        paddle / 'paddle/phi/kernels/delta_kernel.cc',
        'PD_REGISTER_KERNEL('
        'delta, GPU, ALL_LAYOUT, phi::DeltaKernel, float) {}',
    )
    _write_kernel(
        paddle / 'paddle/phi/kernels/epsilon_kernel.cc',
        'PD_REGISTER_KERNEL('
        'epsilon, GPU, ALL_LAYOUT, phi::EpsilonKernel, float) {}',
    )
    _git(paddle, 'init', '-b', 'develop')
    _git(paddle, 'add', '.')
    _git(
        paddle,
        '-c',
        'user.name=Test',
        '-c',
        'user.email=test@example.com',
        'commit',
        '-m',
        'fixture',
    )
    commit = _git(paddle, 'rev-parse', 'HEAD')
    configs = tmp_path / 'configs'
    configs.mkdir()
    lock_path = configs / 'paddle-source.lock.json'
    lock_path.write_text(
        json.dumps(
            {
                'schema_version': 2,
                'commit': commit,
                'workspace': '.workspace/paddle',
            }
        ),
        encoding='utf-8',
    )
    return paddle, lock_path, commit


def test_collect_candidates_keeps_objective_matches(tmp_path):
    _, lock_path, commit = _prepare_project(tmp_path)

    found_commit, candidates = select.collect_candidates(
        project_root=tmp_path,
        source_lock_path=lock_path,
        objective_lock_path=OBJECTIVE,
    )

    names = {item[0].kernel_name for item in candidates}
    kinds = {item[1] for item in candidates}
    assert found_commit == commit
    assert names == {'alpha', 'beta', 'delta', 'epsilon'}
    assert 'gamma' not in names
    assert kinds == {'gpu', 'impl', 'kernels'}
    root_kinds = {
        item[1]
        for item in candidates
        if item[0].kernel_name in {'delta', 'epsilon'}
    }
    assert root_kinds == {'kernels'}


def test_choose_candidate_prefers_unseen_implementation_kind(tmp_path):
    _, lock_path, _ = _prepare_project(tmp_path)
    _, candidates = select.collect_candidates(
        project_root=tmp_path,
        source_lock_path=lock_path,
        objective_lock_path=OBJECTIVE,
    )
    alpha = next(item for item in candidates if item[0].kernel_name == 'alpha')
    corpus = {
        'schema_version': 1,
        'cases': [
            {
                **{
                    'kernel_name': alpha[0].kernel_name,
                    'backend': alpha[0].backend,
                    'layout': alpha[0].layout,
                    'dtype': alpha[0].dtype,
                    'source': alpha[0].source.as_posix(),
                    'entry': alpha[0].entry,
                },
                'implementation_kind': 'gpu',
            }
        ],
    }

    chosen, kind = select.choose_candidate(candidates, corpus=corpus)

    assert chosen.kernel_name == 'delta'
    assert kind == 'kernels'


def test_choose_candidate_groups_kernels_root_files_as_one_kind(tmp_path):
    _, lock_path, _ = _prepare_project(tmp_path)
    _, candidates = select.collect_candidates(
        project_root=tmp_path,
        source_lock_path=lock_path,
        objective_lock_path=OBJECTIVE,
    )
    delta = next(item for item in candidates if item[0].kernel_name == 'delta')
    corpus = {
        'schema_version': 1,
        'cases': [
            {
                'kernel_name': delta[0].kernel_name,
                'backend': delta[0].backend,
                'layout': delta[0].layout,
                'dtype': delta[0].dtype,
                'source': delta[0].source.as_posix(),
                'entry': delta[0].entry,
                'implementation_kind': 'kernels',
            }
        ],
    }

    chosen, kind = select.choose_candidate(candidates, corpus=corpus)

    assert chosen.kernel_name != 'epsilon'
    assert kind in {'gpu', 'impl'}


def test_choose_candidate_rejects_exhausted_corpus(tmp_path):
    _, lock_path, _ = _prepare_project(tmp_path)
    _, candidates = select.collect_candidates(
        project_root=tmp_path,
        source_lock_path=lock_path,
        objective_lock_path=OBJECTIVE,
    )
    corpus = {
        'schema_version': 1,
        'cases': [
            {
                'kernel_name': item[0].kernel_name,
                'backend': item[0].backend,
                'layout': item[0].layout,
                'dtype': item[0].dtype,
                'source': item[0].source.as_posix(),
                'entry': item[0].entry,
                'implementation_kind': item[1],
            }
            for item in candidates
        ],
    }

    with pytest.raises(select.SelectError, match='没有尚未覆盖'):
        select.choose_candidate(candidates, corpus=corpus)


def test_write_selection_emits_session_target_and_card(tmp_path):
    _, lock_path, _ = _prepare_project(tmp_path)
    _, candidates = select.collect_candidates(
        project_root=tmp_path,
        source_lock_path=lock_path,
        objective_lock_path=OBJECTIVE,
    )
    target, kind = candidates[0]
    state_path = tmp_path / 'docs/dev-loop/state.json'
    corpus_path = tmp_path / 'docs/dev-loop/corpus.json'
    cases_dir = tmp_path / 'docs/dev-loop/cases'
    work_dir = tmp_path / 'docs/dev-loop/work'
    state_path.parent.mkdir(parents=True)
    state_path.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'phase': 'SELECT',
                'case_id': None,
                'max_repair_attempts': 10,
            }
        ),
        encoding='utf-8',
    )
    corpus_path.write_text(
        json.dumps({'schema_version': 1, 'source_commit': None, 'cases': []}),
        encoding='utf-8',
    )

    result = select.write_selection(
        target,
        kind,
        project_root=tmp_path,
        source_lock_path=lock_path,
        state_path=state_path,
        corpus_path=corpus_path,
        cases_dir=cases_dir,
        work_dir=work_dir,
    )

    loaded = load_kernel_target(tmp_path / result['target_path'])
    card = json.loads(
        (tmp_path / result['card_path']).read_text(encoding='utf-8')
    )
    state = json.loads(state_path.read_text(encoding='utf-8'))
    schema = json.loads(CARD_SCHEMA.read_text(encoding='utf-8'))
    Draft202012Validator(schema).validate(card)
    assert loaded.kernel_name == target.kernel_name
    assert loaded.entry == target.entry
    assert card['next'] == 'analyze'
    assert card['status'] == 'open'
    assert card['max_repair_attempts'] == 10
    assert state['phase'] == 'ANALYZE'
    assert state['case_id'] == result['case_id']
    assert select._identity(loaded) == select._identity(target)


def test_select_defaults_max_repair_attempts_to_ten(tmp_path):
    _, lock_path, _ = _prepare_project(tmp_path)
    _, candidates = select.collect_candidates(
        project_root=tmp_path,
        source_lock_path=lock_path,
        objective_lock_path=OBJECTIVE,
    )
    target, kind = candidates[0]
    state_path = tmp_path / 'docs/dev-loop/state.json'
    corpus_path = tmp_path / 'docs/dev-loop/corpus.json'
    cases_dir = tmp_path / 'docs/dev-loop/cases'
    work_dir = tmp_path / 'docs/dev-loop/work'
    state_path.parent.mkdir(parents=True)
    state_path.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'phase': 'SELECT',
                'case_id': None,
            }
        ),
        encoding='utf-8',
    )
    corpus_path.write_text(
        json.dumps({'schema_version': 1, 'source_commit': None, 'cases': []}),
        encoding='utf-8',
    )

    result = select.write_selection(
        target,
        kind,
        project_root=tmp_path,
        source_lock_path=lock_path,
        state_path=state_path,
        corpus_path=corpus_path,
        cases_dir=cases_dir,
        work_dir=work_dir,
    )

    card = json.loads(
        (tmp_path / result['card_path']).read_text(encoding='utf-8')
    )
    assert card['max_repair_attempts'] == 10


def test_build_selection_documents_does_not_write(tmp_path):
    _, lock_path, _ = _prepare_project(tmp_path)
    _, candidates = select.collect_candidates(
        project_root=tmp_path,
        source_lock_path=lock_path,
        objective_lock_path=OBJECTIVE,
    )
    target, kind = candidates[0]
    state_path = tmp_path / 'docs/dev-loop/state.json'
    corpus_path = tmp_path / 'docs/dev-loop/corpus.json'
    cases_dir = tmp_path / 'docs/dev-loop/cases'
    work_dir = tmp_path / 'docs/dev-loop/work'
    state_path.parent.mkdir(parents=True)
    state_path.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'phase': 'SELECT',
                'case_id': None,
                'max_repair_attempts': 3,
            }
        ),
        encoding='utf-8',
    )
    corpus_path.write_text(
        json.dumps({'schema_version': 1, 'source_commit': None, 'cases': []}),
        encoding='utf-8',
    )

    documents = select.build_selection_documents(
        target,
        kind,
        project_root=tmp_path,
        source_lock_path=lock_path,
        state_path=state_path,
        corpus_path=corpus_path,
        cases_dir=cases_dir,
        work_dir=work_dir,
    )

    assert documents.card['status'] == 'open'
    assert documents.state['phase'] == 'ANALYZE'
    assert documents.corpus is not None
    assert documents.target_payload['kernel_name'] == target.kernel_name
    assert not work_dir.exists()
    assert not cases_dir.exists()
    persist_state = json.loads(state_path.read_text(encoding='utf-8'))
    persist_corpus = json.loads(corpus_path.read_text(encoding='utf-8'))
    assert persist_state['phase'] == 'SELECT'
    assert persist_state['case_id'] is None
    assert persist_corpus['cases'] == []


def _prepare_open_case(tmp_path: Path, *, next_step: str | None):
    cases_dir = tmp_path / 'cases'
    cases_dir.mkdir()
    card = {
        'schema_version': 1,
        'case_id': 'alpha-open',
        'status': 'open',
        'kernel_name': 'alpha',
        'backend': 'GPU',
        'layout': 'ALL_LAYOUT',
        'dtype': 'float',
        'source': 'paddle/phi/kernels/gpu/alpha_kernel.cu',
        'entry': 'phi::AlphaKernel',
        'entry_type': None,
        'target_path': 'docs/dev-loop/work/alpha-open.json',
        'implementation_kind': 'gpu',
        'session_id': 'session-1',
        'acceptance': 'UNKNOWN',
        'gap_classes': ['function-model-missing'],
        'repair_attempts': 1,
        'max_repair_attempts': 3,
        'next': next_step,
        'notes': 'resume',
    }
    (cases_dir / 'alpha-open.json').write_text(
        json.dumps(card), encoding='utf-8'
    )
    state_path = tmp_path / 'state.json'
    state_path.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'phase': 'SELECT',
                'case_id': None,
                'max_repair_attempts': 3,
                'source_lock': 'configs/paddle-source.lock.json',
                'objective_lock': 'examples/objectives/boundary-safety-v1.json',
            }
        ),
        encoding='utf-8',
    )
    corpus_path = tmp_path / 'corpus.json'
    corpus_path.write_text(
        json.dumps({'schema_version': 1, 'cases': []}), encoding='utf-8'
    )
    return state_path, corpus_path, cases_dir


@pytest.mark.parametrize(
    ('card_next', 'expected_phase'),
    [
        ('repair', 'REPAIR'),
        ('analyze', 'ANALYZE'),
    ],
)
def test_select_resumes_open_case_before_scanning(
    tmp_path, card_next, expected_phase
):
    state_path, corpus_path, cases_dir = _prepare_open_case(
        tmp_path, next_step=card_next
    )

    result = select.select(
        project_root=tmp_path,
        state_path=state_path,
        corpus_path=corpus_path,
        cases_dir=cases_dir,
        work_dir=tmp_path / 'work',
        write=True,
    )

    state = json.loads(state_path.read_text(encoding='utf-8'))
    assert result['resumed'] is True
    assert result['case_id'] == 'alpha-open'
    assert state['case_id'] == 'alpha-open'
    assert state['phase'] == expected_phase


def _prepare_exhausted_select(tmp_path: Path):
    _, lock_path, commit = _prepare_project(tmp_path)
    _, candidates = select.collect_candidates(
        project_root=tmp_path,
        source_lock_path=lock_path,
        objective_lock_path=OBJECTIVE,
    )
    objective_path = tmp_path / OBJECTIVE
    objective_path.parent.mkdir(parents=True)
    objective_path.write_text(OBJECTIVE.read_text(encoding='utf-8'))
    docs = tmp_path / 'docs/dev-loop'
    cases_dir = docs / 'cases'
    work_dir = docs / 'work'
    cases_dir.mkdir(parents=True)
    state_path = docs / 'state.json'
    corpus_path = docs / 'corpus.json'
    state = {
        'schema_version': 1,
        'phase': 'SELECT',
        'case_id': None,
        'halt': None,
        'max_repair_attempts': 3,
        'source_lock': 'configs/paddle-source.lock.json',
        'objective_lock': OBJECTIVE.as_posix(),
    }
    state_path.write_text(json.dumps(state), encoding='utf-8')
    corpus_path.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'source_commit': commit,
                'cases': [
                    {
                        'kernel_name': item[0].kernel_name,
                        'backend': item[0].backend,
                        'layout': item[0].layout,
                        'dtype': item[0].dtype,
                        'source': item[0].source.as_posix(),
                        'entry': item[0].entry,
                        'implementation_kind': item[1],
                    }
                    for item in candidates
                ],
            }
        ),
        encoding='utf-8',
    )
    return state_path, corpus_path, cases_dir, work_dir, state


def test_select_exhausted_corpus_writes_halt_only_when_persisting(tmp_path):
    state_path, corpus_path, cases_dir, work_dir, original = (
        _prepare_exhausted_select(tmp_path)
    )

    with pytest.raises(select.SelectError, match='没有尚未覆盖'):
        select.select(
            project_root=tmp_path,
            state_path=state_path,
            corpus_path=corpus_path,
            cases_dir=cases_dir,
            work_dir=work_dir,
            write=False,
        )

    dry_state = json.loads(state_path.read_text(encoding='utf-8'))
    assert dry_state == original
    assert list(cases_dir.glob('*.json')) == []

    with pytest.raises(
        select.SelectError, match='符合 objective 的具体注册已全部覆盖'
    ):
        select.select(
            project_root=tmp_path,
            state_path=state_path,
            corpus_path=corpus_path,
            cases_dir=cases_dir,
            work_dir=work_dir,
            write=True,
        )

    persist_state = json.loads(state_path.read_text(encoding='utf-8'))
    assert persist_state['halt'] == select._EXHAUSTED_CORPUS_HALT
    assert persist_state['phase'] == 'GUARD'
    assert persist_state['case_id'] is None
    assert list(cases_dir.glob('*.json')) == []
    assert not work_dir.exists()


def test_select_skips_special_case_card_and_picks_next_kernel(tmp_path):
    _, lock_path, _ = _prepare_project(tmp_path)
    objective_path = tmp_path / OBJECTIVE
    objective_path.parent.mkdir(parents=True)
    objective_path.write_text(OBJECTIVE.read_text(encoding='utf-8'))
    docs = tmp_path / 'docs/dev-loop'
    cases_dir = docs / 'cases'
    work_dir = docs / 'work'
    cases_dir.mkdir(parents=True)
    state_path = docs / 'state.json'
    corpus_path = docs / 'corpus.json'
    card = {
        'schema_version': 1,
        'case_id': 'alpha-special',
        'status': 'open',
        'kernel_name': 'alpha',
        'backend': 'GPU',
        'layout': 'ALL_LAYOUT',
        'dtype': 'float',
        'source': 'paddle/phi/kernels/gpu/alpha_kernel.cu',
        'entry': 'phi::AlphaKernel',
        'entry_type': None,
        'target_path': 'docs/dev-loop/work/alpha-special.json',
        'implementation_kind': 'gpu',
        'session_id': 'session-1',
        'acceptance': 'UNKNOWN',
        'gap_classes': ['function-model-missing'],
        'repair_attempts': 1,
        'max_repair_attempts': 3,
        'next': 'select',
        'notes': 'kernel-name special case',
    }
    (cases_dir / 'alpha-special.json').write_text(
        json.dumps(card), encoding='utf-8'
    )
    state_path.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'phase': 'SELECT',
                'case_id': None,
                'max_repair_attempts': 3,
                'source_lock': 'configs/paddle-source.lock.json',
                'objective_lock': OBJECTIVE.as_posix(),
            }
        ),
        encoding='utf-8',
    )
    corpus_path.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'source_commit': None,
                'cases': [
                    {
                        'case_id': 'alpha-special',
                        'kernel_name': 'alpha',
                        'status': 'open',
                    }
                ],
            }
        ),
        encoding='utf-8',
    )

    dry = select.select(
        project_root=tmp_path,
        state_path=state_path,
        corpus_path=corpus_path,
        cases_dir=cases_dir,
        work_dir=work_dir,
        write=False,
    )
    dry_card = json.loads(
        (cases_dir / 'alpha-special.json').read_text(encoding='utf-8')
    )
    assert dry['resumed'] is False
    assert dry['kernel_name'] != 'alpha'
    assert dry_card['status'] == 'open'

    result = select.select(
        project_root=tmp_path,
        state_path=state_path,
        corpus_path=corpus_path,
        cases_dir=cases_dir,
        work_dir=work_dir,
        write=True,
    )
    skipped = json.loads(
        (cases_dir / 'alpha-special.json').read_text(encoding='utf-8')
    )
    corpus = json.loads(corpus_path.read_text(encoding='utf-8'))
    schema = json.loads(CARD_SCHEMA.read_text(encoding='utf-8'))
    Draft202012Validator(schema).validate(skipped)
    assert skipped['status'] == 'skipped'
    assert skipped['next'] == 'select'
    assert result.get('resumed') is not True
    assert result['kernel_name'] != 'alpha'
    assert any(
        item.get('case_id') == 'alpha-special'
        and item.get('status') == 'skipped'
        for item in corpus['cases']
    )
