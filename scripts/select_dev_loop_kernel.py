#!/usr/bin/env python3
"""Pick a KernelTarget for one phi-dev-loop round."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / 'src'
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from paddle_phi_analyzer.canonical_io import canonical_json  # noqa: E402
from paddle_phi_analyzer.frontend.inventory import (  # noqa: E402
    scan_registration_file,
)
from paddle_phi_analyzer.frontend.workspace import (  # noqa: E402
    KernelTarget,
    load_source_lock,
    resolve_kernel_target,
)
from paddle_phi_analyzer.runtime.objectives import (  # noqa: E402
    load_objective_contract,
)

_SAFE_ID = re.compile(r'^[a-zA-Z0-9][A-Za-z0-9._-]{0,127}$')
_KERNEL_SUFFIXES = {'.cu', '.cc', '.cpp', '.cuh', '.h', '.hpp'}
_DEFAULT_STATE = PROJECT_ROOT / 'docs/dev-loop/state.json'
_DEFAULT_CORPUS = PROJECT_ROOT / 'docs/dev-loop/corpus.json'
_DEFAULT_CASES = PROJECT_ROOT / 'docs/dev-loop/cases'
_DEFAULT_WORK = PROJECT_ROOT / 'docs/dev-loop/work'
_RESUME_PHASE_BY_NEXT = {
    None: 'ANALYZE',
    'analyze': 'ANALYZE',
    'repair': 'REPAIR',
    'record': 'RECORD',
    'halt': 'GUARD',
}
_EXHAUSTED_CORPUS = '没有尚未覆盖且符合 objective 的具体 Kernel 注册'
_EXHAUSTED_CORPUS_HALT = (
    '符合 objective 的具体注册已全部覆盖，扩大 objective 或更换 Paddle commit。'
)


class SelectError(ValueError):
    pass


class ExhaustedCorpusError(SelectError):
    pass


@dataclass(frozen=True)
class KernelIdentity:
    kernel_name: str
    backend: str
    layout: str
    dtype: str
    source: str
    entry: str

    @classmethod
    def from_mapping(cls, item: dict[str, object]) -> KernelIdentity:
        return cls(
            kernel_name=str(item.get('kernel_name', '')),
            backend=str(item.get('backend', '')),
            layout=str(item.get('layout', '')),
            dtype=str(item.get('dtype', '')),
            source=str(item.get('source', '')),
            entry=str(item.get('entry', '')),
        )


@dataclass(frozen=True)
class SelectionDocuments:
    target_path: Path
    target_payload: dict[str, object]
    card_path: Path
    card: dict[str, object]
    state_path: Path
    state: dict[str, object]
    corpus_path: Path | None
    corpus: dict[str, object] | None
    summary: dict[str, object]


def _load_json(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError as error:
        raise SelectError(f'文件不存在：{path}') from error
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise SelectError(f'无法读取 JSON：{path}') from error
    if not isinstance(payload, dict):
        raise SelectError(f'根节点必须是对象：{path}')
    return payload


def _implementation_kind(source: Path, workspace: Path) -> str:
    try:
        relative = source.resolve().relative_to(workspace.resolve())
    except ValueError as error:
        raise SelectError(f'源码不在 Paddle 工作区内：{source}') from error
    parts = relative.parts
    if 'kernels' in parts:
        index = parts.index('kernels')
        if index + 2 < len(parts):
            return parts[index + 1]
        return 'kernels'
    if len(parts) >= 2:
        return parts[-2]
    return 'root'


def _identity(target: KernelTarget) -> KernelIdentity:
    return KernelIdentity(
        kernel_name=target.kernel_name,
        backend=target.backend,
        layout=target.layout,
        dtype=target.dtype,
        source=target.source.as_posix(),
        entry=target.entry,
    )


def _case_id(target: KernelTarget) -> str:
    digest = hashlib.sha256(
        canonical_json(asdict(_identity(target)))
    ).hexdigest()[:12]
    slug = re.sub(r'[^A-Za-z0-9]+', '-', target.kernel_name).strip('-').lower()
    candidate = f'{slug}-{digest}'
    if _SAFE_ID.fullmatch(candidate) is None:
        return f'kernel-{digest}'
    return candidate


def _target_from_card(card: dict[str, object]) -> KernelTarget:
    identity = KernelIdentity.from_mapping(card)
    entry_type = card.get('entry_type')
    return KernelTarget(
        target_id=str(card.get('case_id', '')),
        kernel_name=identity.kernel_name,
        backend=identity.backend,
        layout=identity.layout,
        dtype=identity.dtype,
        source=Path(identity.source),
        entry=identity.entry,
        entry_type=str(entry_type) if entry_type else None,
    )


def _target_payload(target: KernelTarget, case_id: str) -> dict[str, object]:
    payload: dict[str, object] = {
        'schema_version': 2,
        'target_id': case_id,
        **asdict(_identity(target)),
    }
    if target.entry_type:
        payload['entry_type'] = target.entry_type
    return payload


def _card(
    target: KernelTarget,
    *,
    case_id: str,
    implementation_kind: str,
    target_path: str,
    max_repair_attempts: int,
) -> dict[str, object]:
    return {
        'schema_version': 1,
        'case_id': case_id,
        'status': 'open',
        **asdict(_identity(target)),
        'entry_type': target.entry_type,
        'target_path': target_path,
        'implementation_kind': implementation_kind,
        'session_id': None,
        'acceptance': None,
        'gap_classes': [],
        'repair_attempts': 0,
        'max_repair_attempts': max_repair_attempts,
        'next': 'analyze',
        'notes': f'按实现形态 {implementation_kind} 抽样',
    }


def _iter_kernel_files(workspace: Path) -> list[Path]:
    root = workspace / 'paddle' / 'phi'
    if not root.is_dir():
        raise SelectError(f'找不到 PHI 源码目录：{root}')
    files = [
        path
        for path in root.rglob('*')
        if path.is_file() and path.suffix.lower() in _KERNEL_SUFFIXES
    ]
    files.sort()
    return files


def collect_candidates(
    *,
    project_root: Path,
    source_lock_path: Path,
    objective_lock_path: Path,
) -> tuple[str, list[tuple[KernelTarget, str]]]:
    lock = load_source_lock(source_lock_path)
    workspace = (project_root / lock.workspace).resolve()
    if not workspace.is_dir():
        raise SelectError(f'Paddle clone 不存在：{workspace}')
    objective = load_objective_contract(objective_lock_path)
    seen: set[KernelIdentity] = set()
    candidates: list[tuple[KernelTarget, str]] = []
    for path in _iter_kernel_files(workspace):
        try:
            variants, _ = scan_registration_file(path)
        except (OSError, UnicodeError):
            continue
        for variant in variants:
            relative = variant.source.resolve().relative_to(workspace)
            target = KernelTarget(
                target_id='probe',
                kernel_name=variant.kernel_name,
                backend=variant.backend,
                layout=variant.layout,
                dtype=variant.dtype,
                source=relative,
                entry=variant.implementation,
            )
            if not objective.matches_target(target):
                continue
            key = _identity(target)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(
                (target, _implementation_kind(variant.source, workspace))
            )
    candidates.sort(key=lambda item: item[0].source.as_posix())
    return lock.commit, candidates


def _corpus_identities(corpus: dict[str, object]) -> set[KernelIdentity]:
    identities: set[KernelIdentity] = set()
    cases = corpus.get('cases', [])
    if not isinstance(cases, list):
        raise SelectError('corpus.cases 必须是数组')
    for item in cases:
        if not isinstance(item, dict):
            continue
        identities.add(KernelIdentity.from_mapping(item))
    return identities


def _covered_kinds(corpus: dict[str, object]) -> set[str]:
    cases = corpus.get('cases', [])
    if not isinstance(cases, list):
        return set()
    return {
        str(item.get('implementation_kind', ''))
        for item in cases
        if isinstance(item, dict) and item.get('implementation_kind')
    }


def _is_resumable(payload: dict[str, object], max_repair_attempts: int) -> bool:
    if payload.get('status') != 'open':
        return False
    if payload.get('next') == 'select':
        return False
    attempts = payload.get('repair_attempts', 0)
    if not isinstance(attempts, int):
        return False
    return attempts < max_repair_attempts


def _open_unfinished(cases_dir: Path, max_repair_attempts: int) -> Path | None:
    for path in sorted(cases_dir.glob('*.json')):
        payload = _load_json(path)
        if _is_resumable(payload, max_repair_attempts):
            return path
    return None


def _skip_special_case_cards(
    cases_dir: Path, corpus_path: Path, *, write: bool
) -> None:
    if not write:
        return
    skipped_ids: set[str] = set()
    for path in sorted(cases_dir.glob('*.json')):
        card = _load_json(path)
        if card.get('status') != 'open' or card.get('next') != 'select':
            continue
        card['status'] = 'skipped'
        path.write_text(
            json.dumps(card, indent=2, ensure_ascii=False) + '\n',
            encoding='utf-8',
        )
        skipped_ids.add(str(card.get('case_id', '')))
    if not skipped_ids:
        return
    try:
        corpus = _load_json(corpus_path)
    except SelectError:
        return
    cases = corpus.get('cases')
    if not isinstance(cases, list):
        return
    for item in cases:
        if isinstance(item, dict) and item.get('case_id') in skipped_ids:
            item['status'] = 'skipped'
    corpus_path.write_text(
        json.dumps(corpus, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )


def choose_candidate(
    candidates: list[tuple[KernelTarget, str]],
    *,
    corpus: dict[str, object],
) -> tuple[KernelTarget, str]:
    covered = _corpus_identities(corpus)
    fresh = [item for item in candidates if _identity(item[0]) not in covered]
    if not fresh:
        raise ExhaustedCorpusError(_EXHAUSTED_CORPUS)
    seen_kinds = _covered_kinds(corpus)
    unseen_kind = [item for item in fresh if item[1] not in seen_kinds]
    pool = unseen_kind or fresh
    return pool[0]


def build_selection_documents(
    target: KernelTarget,
    implementation_kind: str,
    *,
    project_root: Path,
    source_lock_path: Path,
    state_path: Path,
    corpus_path: Path,
    cases_dir: Path,
    work_dir: Path,
) -> SelectionDocuments:
    lock = load_source_lock(source_lock_path)
    case_id = _case_id(target)
    named = KernelTarget(
        target_id=case_id,
        kernel_name=target.kernel_name,
        backend=target.backend,
        layout=target.layout,
        dtype=target.dtype,
        source=target.source,
        entry=target.entry,
        entry_type=target.entry_type,
    )
    resolve_kernel_target(lock, named, project_root=project_root)
    state = dict(_load_json(state_path))
    max_attempts = state.get('max_repair_attempts', 10)
    if not isinstance(max_attempts, int) or max_attempts < 1:
        raise SelectError('state.max_repair_attempts 无效')
    target_path = work_dir / f'{case_id}.json'
    relative_target = target_path.relative_to(project_root).as_posix()
    card = _card(
        named,
        case_id=case_id,
        implementation_kind=implementation_kind,
        target_path=relative_target,
        max_repair_attempts=max_attempts,
    )
    card_path = cases_dir / f'{case_id}.json'
    state['phase'] = 'ANALYZE'
    state['case_id'] = case_id
    state['repair_gap_class'] = None
    state['halt'] = None
    corpus = dict(_load_json(corpus_path))
    corpus['source_commit'] = lock.commit
    cases = corpus.get('cases')
    if not isinstance(cases, list):
        cases = []
        corpus['cases'] = cases
    else:
        cases = list(cases)
        corpus['cases'] = cases
    record = {
        'case_id': case_id,
        **asdict(_identity(named)),
        'implementation_kind': implementation_kind,
        'status': 'open',
        'acceptance': None,
        'gap_classes': [],
    }
    cases[:] = [
        item
        for item in cases
        if not (isinstance(item, dict) and item.get('case_id') == case_id)
    ]
    cases.append(record)
    return SelectionDocuments(
        target_path=target_path,
        target_payload=_target_payload(named, case_id),
        card_path=card_path,
        card=card,
        state_path=state_path,
        state=state,
        corpus_path=corpus_path,
        corpus=corpus,
        summary={
            'case_id': case_id,
            'target_path': relative_target,
            'card_path': card_path.relative_to(project_root).as_posix(),
            'implementation_kind': implementation_kind,
            'kernel_name': named.kernel_name,
            'entry': named.entry,
        },
    )


def _apply_resume_phase(
    card: dict[str, object],
    patched_state: dict[str, object],
) -> None:
    nxt = card.get('next')
    if nxt not in _RESUME_PHASE_BY_NEXT:
        raise SelectError(f'无法恢复未知的 card.next：{nxt}')
    patched_state['phase'] = _RESUME_PHASE_BY_NEXT[nxt]
    if nxt == 'halt' and not patched_state.get('halt'):
        patched_state['halt'] = '恢复的案例已 halt'


def build_resume_documents(
    card: dict[str, object],
    *,
    project_root: Path,
    state: dict[str, object],
    state_path: Path,
    card_path: Path,
    work_dir: Path,
) -> SelectionDocuments:
    target_rel = str(card.get('target_path') or '')
    target_path = (
        project_root / target_rel
        if target_rel
        else work_dir / f'{card["case_id"]}.json'
    )
    payload = _target_payload(_target_from_card(card), str(card['case_id']))
    patched_card = dict(card)
    patched_card['target_path'] = target_path.relative_to(
        project_root
    ).as_posix()
    patched_state = dict(state)
    _apply_resume_phase(card, patched_state)
    patched_state['case_id'] = card['case_id']
    return SelectionDocuments(
        target_path=target_path,
        target_payload=payload,
        card_path=card_path,
        card=patched_card,
        state_path=state_path,
        state=patched_state,
        corpus_path=None,
        corpus=None,
        summary={
            'case_id': card['case_id'],
            'resumed': True,
            'card_path': card_path.relative_to(project_root).as_posix(),
            'target_path': patched_card.get('target_path'),
            'kernel_name': card.get('kernel_name'),
        },
    )


def _persist_exhausted_corpus_halt(
    state_path: Path, state: dict[str, object]
) -> None:
    patched = dict(state)
    patched['halt'] = _EXHAUSTED_CORPUS_HALT
    patched['phase'] = 'GUARD'
    state_path.write_text(
        json.dumps(patched, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )


def persist_selection_documents(documents: SelectionDocuments) -> None:
    documents.target_path.parent.mkdir(parents=True, exist_ok=True)
    documents.card_path.parent.mkdir(parents=True, exist_ok=True)
    documents.target_path.write_text(
        json.dumps(documents.target_payload, indent=2, ensure_ascii=False)
        + '\n',
        encoding='utf-8',
    )
    documents.card_path.write_text(
        json.dumps(documents.card, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    documents.state_path.write_text(
        json.dumps(documents.state, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    if documents.corpus_path is not None and documents.corpus is not None:
        documents.corpus_path.write_text(
            json.dumps(documents.corpus, indent=2, ensure_ascii=False) + '\n',
            encoding='utf-8',
        )


def write_selection(
    target: KernelTarget,
    implementation_kind: str,
    *,
    project_root: Path,
    source_lock_path: Path,
    state_path: Path,
    corpus_path: Path,
    cases_dir: Path,
    work_dir: Path,
) -> dict[str, object]:
    documents = build_selection_documents(
        target,
        implementation_kind,
        project_root=project_root,
        source_lock_path=source_lock_path,
        state_path=state_path,
        corpus_path=corpus_path,
        cases_dir=cases_dir,
        work_dir=work_dir,
    )
    persist_selection_documents(documents)
    return documents.summary


def select(
    *,
    project_root: Path,
    state_path: Path,
    corpus_path: Path,
    cases_dir: Path,
    work_dir: Path,
    write: bool,
) -> dict[str, object]:
    state = _load_json(state_path)
    source_lock = project_root / str(state.get('source_lock', ''))
    objective_lock = project_root / str(state.get('objective_lock', ''))
    max_attempts = state.get('max_repair_attempts', 10)
    if not isinstance(max_attempts, int):
        max_attempts = 10
    _skip_special_case_cards(cases_dir, corpus_path, write=write)
    unfinished = _open_unfinished(cases_dir, max_attempts)
    if unfinished is not None:
        card = _load_json(unfinished)
        if write:
            documents = build_resume_documents(
                card,
                project_root=project_root,
                state=state,
                state_path=state_path,
                card_path=unfinished,
                work_dir=work_dir,
            )
            persist_selection_documents(documents)
            return documents.summary
        return {
            'case_id': card['case_id'],
            'resumed': True,
            'card_path': unfinished.relative_to(project_root).as_posix(),
            'target_path': card.get('target_path'),
            'kernel_name': card.get('kernel_name'),
        }
    commit, candidates = collect_candidates(
        project_root=project_root,
        source_lock_path=source_lock,
        objective_lock_path=objective_lock,
    )
    corpus = _load_json(corpus_path)
    if corpus.get('source_commit') not in {None, commit}:
        raise SelectError('corpus 记录的 Paddle commit 与 source lock 不一致')
    try:
        target, implementation_kind = choose_candidate(
            candidates, corpus=corpus
        )
    except ExhaustedCorpusError:
        if write:
            _persist_exhausted_corpus_halt(state_path, state)
            raise SelectError(_EXHAUSTED_CORPUS_HALT) from None
        raise
    if not write:
        return {
            'case_id': _case_id(target),
            'resumed': False,
            'kernel_name': target.kernel_name,
            'entry': target.entry,
            'source': target.source.as_posix(),
            'implementation_kind': implementation_kind,
        }
    return write_selection(
        target,
        implementation_kind,
        project_root=project_root,
        source_lock_path=source_lock,
        state_path=state_path,
        corpus_path=corpus_path,
        cases_dir=cases_dir,
        work_dir=work_dir,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--state', type=Path, default=_DEFAULT_STATE)
    parser.add_argument('--corpus', type=Path, default=_DEFAULT_CORPUS)
    parser.add_argument('--cases-dir', type=Path, default=_DEFAULT_CASES)
    parser.add_argument('--work-dir', type=Path, default=_DEFAULT_WORK)
    parser.add_argument('--write', action='store_true')
    arguments = parser.parse_args(argv)
    try:
        result = select(
            project_root=arguments.project_root.resolve(),
            state_path=arguments.state.resolve(),
            corpus_path=arguments.corpus.resolve(),
            cases_dir=arguments.cases_dir.resolve(),
            work_dir=arguments.work_dir.resolve(),
            write=arguments.write,
        )
    except SelectError as error:
        print(json.dumps({'status': 'blocked', 'message': str(error)}))
        return 1
    print(json.dumps({'status': 'ok', 'data': result}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
