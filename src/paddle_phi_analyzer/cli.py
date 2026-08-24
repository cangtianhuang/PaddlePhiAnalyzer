"""CLI for the Explorer session and runtime execution seam."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .frontend.workspace import WorkspaceConfigError
from .runtime.execution import (
    ArtifactBinding,
    ExecutionError,
    ExecutionRequest,
    ExplorerRuntime,
)
from .runtime.session_store import (
    LegacySessionError,
    SessionError,
    SessionStore,
)


def _project(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        '--project-root', type=Path, default=Path('.'), help='项目根目录'
    )


def _envelope(tool: str, status: str, data: object, diagnostics=()) -> dict:
    return {
        'schema_version': 1,
        'tool': tool,
        'tool_version': __version__,
        'status': status,
        'data': data,
        'diagnostics': list(diagnostics),
    }


def _print(payload: dict) -> int:
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='PHI 边界静态分析器')
    sub = parser.add_subparsers(dest='command')

    session_create = sub.add_parser(
        'session-create', help='创建显式目标和 objective 的 Explorer session'
    )
    session_create.add_argument('--source-lock', required=True, type=Path)
    session_create.add_argument('--target', required=True, type=Path)
    session_create.add_argument('--profile-lock', required=True, type=Path)
    session_create.add_argument(
        '--objective-lock',
        required=True,
        action='append',
        type=Path,
        help='版本化 objective contract；可重复传入多个',
    )
    _project(session_create)

    session_status = sub.add_parser(
        'session-status', help='读取 Explorer session 状态'
    )
    session_status.add_argument('--session-id', required=True)
    _project(session_status)

    session_snapshot = sub.add_parser(
        'session-snapshot', help='读取 Explorer session 图快照'
    )
    session_snapshot.add_argument('--session-id', required=True)
    _project(session_snapshot)

    audit = sub.add_parser(
        'session-audit', help='校验 Explorer session 图完整性'
    )
    audit.add_argument('--session-id', required=True)
    _project(audit)

    capabilities = sub.add_parser(
        'capabilities', help='列出已注册的 Explorer capabilities'
    )
    _project(capabilities)
    invoke = sub.add_parser(
        'capability-invoke', help='调用一个已注册 capability'
    )
    invoke.add_argument('--session-id', required=True)
    invoke.add_argument('--capability-id', required=True)
    invoke.add_argument('--input', type=Path, help='JSON 输入对象')
    _project(invoke)

    finalize = sub.add_parser(
        'session-finalize', help='按 acceptance gate 尝试终结 session'
    )
    finalize.add_argument('--session-id', required=True)
    finalize.add_argument('--acceptance-artifact')
    _project(finalize)

    return parser


def _session_create(args: argparse.Namespace) -> int:
    store = SessionStore(args.project_root)
    record = store.create(
        args.source_lock,
        args.target,
        args.profile_lock,
        objective_lock_paths=tuple(args.objective_lock),
    )
    return _print(_envelope('session-create', 'ok', record.to_dict()))


def _session_status(args: argparse.Namespace) -> int:
    record = SessionStore(args.project_root).load(args.session_id)
    return _print(_envelope('session-status', 'ok', record.to_dict()))


def _session_snapshot(args: argparse.Namespace) -> int:
    snapshot = SessionStore(args.project_root).snapshot(args.session_id)
    return _print(_envelope('session-snapshot', 'ok', snapshot))


def _session_audit(args: argparse.Namespace) -> int:
    audit = SessionStore(args.project_root).audit(args.session_id)
    return _print(_envelope('session-audit', audit['status'], audit))


def _capabilities(args: argparse.Namespace) -> int:
    runtime = ExplorerRuntime(args.project_root)
    return _print(
        _envelope(
            'capabilities',
            'ok',
            {'capabilities': [item.to_dict() for item in runtime.catalog()]},
        )
    )


def _execution_document(
    path: Path | None, project_root: Path
) -> dict[str, object]:
    if path is None:
        document = {}
    else:
        input_path = path if path.is_absolute() else project_root / path
        try:
            document = json.loads(input_path.read_text(encoding='utf-8'))
        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            ValueError,
        ) as error:
            raise ValueError(f'cannot read execution input: {error}') from error
    if not isinstance(document, dict):
        raise ValueError('execution input root must be an object')
    allowed = {
        'parameters',
        'inputs',
        'actor_id',
        'parent_events',
        'decision',
        'attempt_id',
        'expected_revision',
        'expected_tip',
    }
    unknown = sorted(set(document) - allowed)
    if unknown:
        raise ValueError(
            'execution input contains unknown fields: ' + ', '.join(unknown)
        )
    parameters = document.get('parameters', {})
    if not isinstance(parameters, dict):
        raise ValueError('execution input parameters must be an object')
    inputs = document.get('inputs', {})
    if not isinstance(inputs, dict):
        raise ValueError('execution input inputs must be an object')
    decision = document.get('decision', {})
    if not isinstance(decision, dict):
        raise ValueError('execution input decision must be an object')
    parent_events = document.get('parent_events')
    if parent_events is not None and (
        not isinstance(parent_events, list)
        or not all(isinstance(item, str) and item for item in parent_events)
    ):
        raise ValueError('execution input parent_events must be a string array')
    actor_id = document.get('actor_id', 'explorer')
    if not isinstance(actor_id, str) or not actor_id:
        raise ValueError('execution input actor_id must be a non-empty string')
    attempt_id = document.get('attempt_id')
    if attempt_id is not None and not isinstance(attempt_id, str):
        raise ValueError('execution input attempt_id must be a string')
    expected_revision = document.get('expected_revision')
    if expected_revision is not None and (
        isinstance(expected_revision, bool)
        or not isinstance(expected_revision, int)
        or expected_revision < 0
    ):
        raise ValueError(
            'execution input expected_revision must be a non-negative integer'
        )
    expected_tip = document.get('expected_tip')
    if expected_tip is not None and not isinstance(expected_tip, str):
        raise ValueError('execution input expected_tip must be a string')
    normalized_inputs: dict[str, object] = {}
    for name, value in inputs.items():
        if (isinstance(value, str) and value) or (
            isinstance(value, list)
            and value
            and all(isinstance(item, str) and item for item in value)
        ):
            normalized_inputs[name] = value
        else:
            raise ValueError(
                f'execution input binding {name!r} must be an artifact ID '
                'or non-empty artifact ID array'
            )
    return {
        'parameters': parameters,
        'inputs': normalized_inputs,
        'actor_id': actor_id,
        'parent_events': parent_events,
        'decision': decision,
        'attempt_id': attempt_id,
        'expected_revision': expected_revision,
        'expected_tip': expected_tip,
    }


def _receipt_data(receipt) -> dict[str, object]:
    result = receipt.result
    data: dict[str, object] = {
        'capability_id': receipt.capability_id,
        'status': receipt.status,
        'event_id': receipt.event_id,
        'committed': receipt.committed,
        'retryable': receipt.retryable,
        'backend': receipt.backend,
        'attempt_id': receipt.attempt_id,
        'diagnostics': list(receipt.diagnostics),
    }
    if result is not None:
        data.update(result.to_dict())
    if receipt.session is not None:
        data['session'] = receipt.session.to_dict()
    return data


def _capability_invoke(args: argparse.Namespace) -> int:
    document = _execution_document(args.input, args.project_root.resolve())
    bindings = tuple(
        ArtifactBinding(
            name=name,
            artifact_ids=(value if isinstance(value, str) else tuple(value)),
        )
        for name, value in document['inputs'].items()
    )
    request = ExecutionRequest(
        session_id=args.session_id,
        capability_id=args.capability_id,
        inputs=bindings,
        parameters=document['parameters'],
        actor_id=document['actor_id'],
        parent_events=(
            tuple(document['parent_events'])
            if document['parent_events'] is not None
            else None
        ),
        decision={
            **document['decision'],
            'input': str(args.input) if args.input else None,
        },
        attempt_id=document['attempt_id'],
        expected_revision=document['expected_revision'],
        expected_tip=document['expected_tip'],
    )
    receipt = ExplorerRuntime(args.project_root).execute(request)
    return _print(
        _envelope('capability-invoke', receipt.status, _receipt_data(receipt))
    )


def _session_finalize(args: argparse.Namespace) -> int:
    store = SessionStore(args.project_root)
    audit = store.audit(args.session_id)
    if audit['status'] != 'ok':
        return _print(_envelope('session-finalize', 'blocked', audit))
    acceptance_artifact = args.acceptance_artifact
    if acceptance_artifact is None:
        record = store.load(args.session_id)
        for artifact_id in reversed(record.artifact_heads):
            try:
                if store.artifacts.ref(artifact_id).kind == 'acceptance':
                    acceptance_artifact = artifact_id
                    break
            except ValueError:
                continue
    if acceptance_artifact is None:
        return _print(
            _envelope(
                'session-finalize',
                'blocked',
                {'session_id': args.session_id},
                [
                    {
                        'code': 'acceptance-artifact-required',
                        'message': 'provide an acceptance artifact before finalization',
                    }
                ],
            )
        )
    try:
        record = store.finalize(args.session_id, acceptance_artifact)
    except (SessionError, ValueError) as error:
        return _print(
            _envelope(
                'session-finalize',
                'blocked',
                {'session_id': args.session_id},
                [{'code': 'finalize-invalid', 'message': str(error)}],
            )
        )
    return _print(_envelope('session-finalize', 'ok', record.to_dict()))


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    handlers = {
        'session-create': _session_create,
        'session-status': _session_status,
        'session-snapshot': _session_snapshot,
        'session-audit': _session_audit,
        'capabilities': _capabilities,
        'capability-invoke': _capability_invoke,
        'session-finalize': _session_finalize,
    }
    try:
        return handlers[args.command](args)
    except LegacySessionError as error:
        print(
            json.dumps(
                _envelope(
                    args.command,
                    'blocked',
                    {
                        'session_id': getattr(args, 'session_id', None),
                        'legacy': True,
                        'read_only': True,
                    },
                    [
                        {
                            'code': 'legacy-session-read-only',
                            'message': str(error),
                        }
                    ],
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    except (
        ValueError,
        SessionError,
        WorkspaceConfigError,
        ExecutionError,
    ) as error:
        print(
            json.dumps(
                _envelope(
                    args.command,
                    'error',
                    {},
                    [{'code': type(error).__name__, 'message': str(error)}],
                ),
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
