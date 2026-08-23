"""CLI for generic static analysis and the Explorer session seam."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .analysis.boundary_contracts import prepare_boundary_contracts
from .analysis.rules import rule_pack_metadata
from .frontend.ast_artifact import prepare_ast_artifact
from .frontend.file_inventory import build_inventory
from .frontend.kernel_discovery import discover_kernels
from .frontend.language_analysis import frontend_metadata
from .frontend.profile import load_locked_header_profile
from .frontend.semantic_analysis import load_ast_artifact
from .frontend.target import descriptor_from_path, load_target_descriptor
from .frontend.workspace import WorkspaceConfigError
from .modeling.contracts import ContractEvidenceError, load_contract_index
from .modeling.dependency_graph import prepare_dependency_graph
from .modeling.semantic_analysis import analyze_semantic_ast
from .modeling.semantic_artifact import prepare_semantic_artifact
from .reporting.generic_report import prepare_generic_report
from .runtime.execution import (
    ArtifactBinding,
    ExecutionError,
    ExecutionRequest,
    ExplorerRuntime,
)
from .runtime.session import SessionError, SessionStore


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
        'session-create', help='创建固定目标的 Explorer session'
    )
    session_create.add_argument('--source-lock', required=True, type=Path)
    session_create.add_argument('--target', required=True, type=Path)
    session_create.add_argument(
        '--profile-lock',
        type=Path,
        default=Path('configs/header-profile.lock.json'),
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

    scope = sub.add_parser(
        'scope-expand', help='追加一个经过理由和来源验证的源码文件'
    )
    scope.add_argument('--session-id', required=True)
    scope.add_argument('--path', required=True, type=Path)
    scope.add_argument('--reason', required=True)
    scope.add_argument('--source-artifact')
    scope.add_argument('--source-event')
    scope.add_argument('--budget', type=int, default=1)
    _project(scope)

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

    inventory = sub.add_parser('inventory', help='清单化任意项目文件或目录')
    inventory.add_argument('--path', required=True, type=Path)
    inventory.add_argument('--target-id')
    inventory.add_argument('--language', default='auto')
    inventory.add_argument('--max-files', type=int, default=10000)
    inventory.add_argument('--max-bytes', type=int, default=128 * 1024 * 1024)
    _project(inventory)

    analyze = sub.add_parser('analyze', help='分析任意项目文件或目录')
    group = analyze.add_mutually_exclusive_group(required=True)
    group.add_argument('--path', type=Path)
    group.add_argument('--target', type=Path)
    analyze.add_argument('--target-id')
    analyze.add_argument('--language', default='auto')
    analyze.add_argument('--ast', type=Path)
    analyze.add_argument('--entry')
    analyze.add_argument(
        '--contract-record', action='append', type=Path, default=[]
    )
    analyze.add_argument('--max-files', type=int, default=10000)
    analyze.add_argument('--max-bytes', type=int, default=128 * 1024 * 1024)
    _project(analyze)

    discover = sub.add_parser('kernel-discover', help='发现 Paddle Kernel 注册')
    discover.add_argument('--path', required=True, type=Path)
    discover.add_argument('--target-id')
    discover.add_argument('--max-files', type=int, default=10000)
    discover.add_argument('--max-bytes', type=int, default=128 * 1024 * 1024)
    _project(discover)
    sub.add_parser('rules', help='列出已注册分析规则包')
    sub.add_parser('frontends', help='列出已注册语言前端')

    semantic = sub.add_parser('semantic', help='分析 normalized Clang AST')
    semantic.add_argument('--ast', required=True, type=Path)
    semantic.add_argument('--entry')
    semantic.add_argument('--entry-type')
    semantic.add_argument('--target-dtype')
    semantic.add_argument(
        '--contract-record', action='append', type=Path, default=[]
    )
    _project(semantic)

    ast_build = sub.add_parser('ast-build', help='生成通用 AST artifact')
    ast_build.add_argument('--source', required=True, type=Path)
    command = ast_build.add_mutually_exclusive_group(required=True)
    command.add_argument('--compile-database', type=Path)
    command.add_argument('--normalized-command', type=Path)
    ast_build.add_argument('--entry')
    ast_build.add_argument(
        '--profile-lock',
        type=Path,
        default=Path('configs/header-profile.lock.json'),
    )
    _project(ast_build)

    semantic_build = sub.add_parser(
        'semantic-build', help='生成通用语义 artifact'
    )
    semantic_build.add_argument('--ast', required=True, type=Path)
    semantic_build.add_argument('--entry')
    semantic_build.add_argument('--entry-type')
    semantic_build.add_argument('--target-dtype')
    semantic_build.add_argument(
        '--contract-record', action='append', type=Path, default=[]
    )
    _project(semantic_build)

    graph = sub.add_parser('dependency-graph', help='生成通用依赖图')
    graph.add_argument('--candidate-record', required=True, type=Path)
    graph.add_argument('--model-record', action='append', type=Path, default=[])
    graph.add_argument(
        '--selection-record', action='append', type=Path, default=[]
    )
    _project(graph)

    contracts = sub.add_parser('boundary-contracts', help='生成边界契约')
    contracts.add_argument('--semantic', required=True, type=Path)
    _project(contracts)

    paths = sub.add_parser('symbolic-paths', help='生成符号路径')
    paths.add_argument('--semantic', required=True, type=Path)
    paths.add_argument('--contracts', required=True, type=Path)
    _project(paths)

    proof = sub.add_parser('generic-proof', help='生成通用证明 artifact')
    proof.add_argument('--semantic', required=True, type=Path)
    proof.add_argument('--contracts', required=True, type=Path)
    proof.add_argument('--paths', required=True, type=Path)
    _project(proof)

    report = sub.add_parser(
        'generic-report', help='生成通用 JSON/Markdown 报告'
    )
    report.add_argument('--contracts', required=True, type=Path)
    report.add_argument('--paths', required=True, type=Path)
    report.add_argument('--proof', required=True, type=Path)
    _project(report)
    return parser


def _session_create(args: argparse.Namespace) -> int:
    store = SessionStore(args.project_root)
    record = store.create(args.source_lock, args.target, args.profile_lock)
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


def _scope_expand(args: argparse.Namespace) -> int:
    store = SessionStore(args.project_root)
    record = store.expand_scope(
        args.session_id,
        args.path,
        reason=args.reason,
        source_artifact=args.source_artifact,
        source_event=args.source_event,
        budget=args.budget,
    )
    return _print(_envelope('scope-expand', 'ok', record.to_dict()))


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


def _inventory(args: argparse.Namespace) -> int:
    root = args.project_root.resolve()
    target = descriptor_from_path(
        args.path,
        project_root=root,
        target_id=args.target_id,
        language=args.language,
    )
    inventory = build_inventory(
        target,
        project_root=root,
        max_files=args.max_files,
        max_bytes=args.max_bytes,
    )
    return _print(
        _envelope(
            'inventory',
            'blocked' if inventory.truncated else 'ok',
            inventory.to_dict(root),
            inventory.diagnostics,
        )
    )


def _semantic_record(
    unit: object,
    *,
    ast_path: Path,
    project_root: Path,
    entry: str | None,
    entry_type: str | None = None,
    target_dtype: str | None = None,
    target: object | None = None,
    contract_records: tuple[Path, ...] = (),
) -> dict[str, object]:
    if not hasattr(unit, 'source') or not hasattr(unit, 'command'):
        raise ValueError('AST artifact 类型无效')
    source = unit.source
    try:
        source.resolve().relative_to(project_root.resolve())
        ast_sha256 = hashlib.sha256(ast_path.read_bytes()).hexdigest()
        source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    except (OSError, ValueError) as error:
        raise ValueError(
            'AST artifact 或 source 无法绑定到 project-root'
        ) from error
    artifact_source_sha256 = getattr(unit, 'source_sha256', None)
    if (
        artifact_source_sha256 is not None
        and artifact_source_sha256 != source_sha256
    ):
        raise ValueError('AST artifact 与当前 source 的 SHA256 不一致')
    try:
        contracts = load_contract_index(
            contract_records, project_root=project_root
        )
    except ContractEvidenceError as error:
        raise ValueError(str(error)) from error
    result = analyze_semantic_ast(
        unit,
        project_root=project_root,
        entry=entry,
        entry_type=entry_type,
        target_dtype=target_dtype,
        contracts=contracts,
    )
    result['contract_sources'] = [dict(item) for item in contracts.sources]
    result['ast_sha256'] = ast_sha256
    result['source_sha256'] = source_sha256
    result['command_sha256'] = hashlib.sha256(
        json.dumps(
            list(unit.command), ensure_ascii=False, separators=(',', ':')
        ).encode()
    ).hexdigest()
    if artifact_source_sha256 is None:
        result['gaps'].append(
            {
                'code': 'semantic-source-hash-missing',
                'message': 'AST artifact 没有携带生成时 source SHA256。',
            }
        )
        coverage = result.get('coverage')
        if isinstance(coverage, dict):
            coverage['complete'] = False
    if target is not None:
        result['target_id'] = target.target_id
        result['target_kind'] = target.kind
    return result


def _analyze(args: argparse.Namespace) -> int:
    root = args.project_root.resolve()
    target = (
        load_target_descriptor(args.target, project_root=root)
        if args.target is not None
        else descriptor_from_path(
            args.path,
            project_root=root,
            target_id=args.target_id,
            language=args.language,
        )
    )
    semantic = None
    if args.ast is not None:
        entry = args.entry or target.entry
        if not entry:
            raise ValueError('--ast 必须同时指定 --entry 或 target.entry')
        unit = load_ast_artifact(args.ast)
        semantic = _semantic_record(
            unit,
            ast_path=args.ast,
            project_root=root,
            entry=entry,
            target_dtype=getattr(target, 'dtype', None),
            target=target,
            contract_records=tuple(args.contract_record),
        )
    inventory = build_inventory(
        target,
        project_root=root,
        max_files=args.max_files,
        max_bytes=args.max_bytes,
    )
    bundle = prepare_generic_report(
        inventory, project_root=root, semantic=semantic
    )
    return _print(
        _envelope(
            'analyze',
            'blocked' if inventory.truncated else 'ok',
            bundle.to_dict(root),
            inventory.diagnostics,
        )
    )


def _kernel_discover(args: argparse.Namespace) -> int:
    root = args.project_root.resolve()
    target = descriptor_from_path(
        args.path, project_root=root, target_id=args.target_id
    )
    inventory = build_inventory(
        target,
        project_root=root,
        max_files=args.max_files,
        max_bytes=args.max_bytes,
    )
    discovery = discover_kernels(inventory, project_root=root)
    return _print(
        _envelope(
            'kernel-discover',
            'blocked' if inventory.truncated else 'ok',
            {**discovery.to_dict(root), 'inventory': inventory.to_dict(root)},
            inventory.diagnostics,
        )
    )


def _rules() -> int:
    return _print(
        _envelope('rules', 'ok', {'rule_packs': list(rule_pack_metadata())})
    )


def _frontends() -> int:
    return _print(
        _envelope('frontends', 'ok', {'frontends': list(frontend_metadata())})
    )


def _semantic(args: argparse.Namespace) -> int:
    root = args.project_root.resolve()
    data = _semantic_record(
        load_ast_artifact(args.ast),
        ast_path=args.ast,
        project_root=root,
        entry=args.entry,
        entry_type=args.entry_type,
        target_dtype=args.target_dtype,
        contract_records=tuple(args.contract_record),
    )
    return _print(
        _envelope(
            'semantic',
            'blocked' if data['gaps'] else 'ok',
            data,
            data['diagnostics'],
        )
    )


def _ast_build(args: argparse.Namespace) -> int:
    root = args.project_root.resolve()
    lock = (
        args.profile_lock
        if args.profile_lock.is_absolute()
        else root / args.profile_lock
    )
    bundle = prepare_ast_artifact(
        project_root=root,
        source=args.source,
        profile=load_locked_header_profile(lock),
        entry=args.entry,
        compile_database=args.compile_database,
        normalized_command=args.normalized_command,
    )
    return _print(_envelope('ast-build', 'ok', bundle.to_dict(root)))


def _semantic_build(args: argparse.Namespace) -> int:
    root = args.project_root.resolve()
    bundle = prepare_semantic_artifact(
        project_root=root,
        ast=args.ast,
        entry=args.entry,
        entry_type=args.entry_type,
        target_dtype=args.target_dtype,
        contract_records=tuple(args.contract_record),
    )
    return _print(
        _envelope(
            'semantic-build',
            'ok' if bundle.readiness == 'complete' else 'blocked',
            bundle.to_dict(root),
        )
    )


def _dependency_graph(args: argparse.Namespace) -> int:
    root = args.project_root.resolve()
    bundle = prepare_dependency_graph(
        project_root=root,
        candidate_record=args.candidate_record,
        model_records=tuple(args.model_record),
        selection_records=tuple(args.selection_record),
    )
    return _print(
        _envelope(
            'dependency-graph',
            'ok' if bundle.readiness == 'complete' else 'blocked',
            bundle.to_dict(root),
        )
    )


def _boundary_contracts(args: argparse.Namespace) -> int:
    root = args.project_root.resolve()
    bundle = prepare_boundary_contracts(
        project_root=root, semantic=args.semantic
    )
    return _print(
        _envelope(
            'boundary-contracts',
            'ok' if bundle.readiness == 'complete' else 'blocked',
            bundle.to_dict(root),
        )
    )


def _symbolic_paths(args: argparse.Namespace) -> int:
    from .analysis.symbolic_paths import prepare_symbolic_paths

    root = args.project_root.resolve()
    bundle = prepare_symbolic_paths(
        project_root=root, semantic=args.semantic, contracts=args.contracts
    )
    return _print(
        _envelope(
            'symbolic-paths',
            'ok' if bundle.readiness == 'complete' else 'blocked',
            bundle.to_dict(root),
        )
    )


def _generic_proof(args: argparse.Namespace) -> int:
    from .analysis.proof_bundle import prepare_generic_proof

    root = args.project_root.resolve()
    bundle = prepare_generic_proof(
        project_root=root,
        semantic=args.semantic,
        contracts=args.contracts,
        paths=args.paths,
    )
    return _print(
        _envelope(
            'generic-proof',
            'ok' if bundle.eligible else 'blocked',
            bundle.to_dict(root),
        )
    )


def _generic_report(args: argparse.Namespace) -> int:
    from .reporting.generic_artifact_report import (
        prepare_generic_artifact_report,
    )

    root = args.project_root.resolve()
    bundle = prepare_generic_artifact_report(
        project_root=root,
        contracts=args.contracts,
        paths=args.paths,
        proof=args.proof,
    )
    return _print(_envelope('generic-report', 'ok', bundle.to_dict(root)))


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
        'scope-expand': _scope_expand,
        'capabilities': _capabilities,
        'capability-invoke': _capability_invoke,
        'session-finalize': _session_finalize,
        'inventory': _inventory,
        'analyze': _analyze,
        'kernel-discover': _kernel_discover,
        'rules': lambda _: _rules(),
        'frontends': lambda _: _frontends(),
        'semantic': _semantic,
        'ast-build': _ast_build,
        'semantic-build': _semantic_build,
        'dependency-graph': _dependency_graph,
        'boundary-contracts': _boundary_contracts,
        'symbolic-paths': _symbolic_paths,
        'generic-proof': _generic_proof,
        'generic-report': _generic_report,
    }
    try:
        return handlers[args.command](args)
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
