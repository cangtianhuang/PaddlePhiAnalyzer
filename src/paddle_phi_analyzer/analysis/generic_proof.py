"""Kernel-independent proof obligations for generic static support.

This module intentionally knows nothing about a Kernel name, backend, dtype,
or Paddle registration.  It only decides whether the available, bound
semantic evidence is sufficient for a narrowly scoped entry-local claim.
"""

from __future__ import annotations

from typing import Any

from .evidence_coverage import (
    classify_unknown_blockers,
    obligation_coverage,
    recovery_recommendations,
)

GENERIC_PROOF_FORMAT = 'generic-static-proof-v1'


def _obligation(
    obligation_id: str,
    status: str,
    reason: str,
    *,
    evidence: list[str] | None = None,
) -> dict[str, object]:
    return {
        'id': obligation_id,
        'status': status,
        'reason': reason,
        'evidence': evidence or [],
    }


def _blocker(code: str, message: str) -> dict[str, str]:
    return {'code': code, 'message': message}


def assess_generic_static_proof(
    *,
    target: dict[str, object],
    files: list[dict[str, Any]],
    semantic: dict[str, Any] | None,
    inventory_truncated: bool,
    existing_gaps: list[dict[str, Any]],
) -> dict[str, object]:
    """Assess a conservative, entry-local generic proof.

    A passing proof means that the analyzed entry contains no operation whose
    safety depends on unmodeled input, control-flow, dependency, memory, cast,
    or launch semantics.  It is deliberately narrower than proving arbitrary
    Kernel correctness.
    """
    obligations: list[dict[str, object]] = []
    blockers: list[dict[str, object]] = []
    effective_gaps = [
        item
        for item in existing_gaps
        if not (
            semantic is not None
            and item.get('code') == 'compile-command-required'
        )
    ]
    stable_gap_ids = sorted(
        {
            item.get('gap_id')
            for item in effective_gaps
            if isinstance(item.get('gap_id'), str) and item.get('gap_id')
        }
    )
    if target.get('kind') != 'kernel':
        blockers.append(
            _blocker(
                'proof-target-not-kernel', '通用静态证明只适用于 Kernel 目标。'
            )
        )
    obligations.append(
        _obligation(
            'target-kind',
            'satisfied' if target.get('kind') == 'kernel' else 'blocked',
            '目标类型必须是 kernel。',
        )
    )
    if inventory_truncated:
        blockers.append(
            _blocker('proof-inventory-truncated', '文件清单被预算截断。')
        )
    obligations.append(
        _obligation(
            'inventory-complete',
            'blocked' if inventory_truncated else 'satisfied',
            '必须检查完整目标清单。',
        )
    )

    parse_blockers = [
        item
        for item in files
        if item.get('parse_status') in {'unsupported', 'error'}
    ]
    if parse_blockers:
        blockers.append(
            _blocker(
                'proof-file-frontend-incomplete',
                f'{len(parse_blockers)} 个文件没有完成语言前端解析。',
            )
        )
    obligations.append(
        _obligation(
            'file-frontends-complete',
            'blocked' if parse_blockers else 'satisfied',
            '目标文件必须由已注册前端完成解析。',
        )
    )

    if semantic is None:
        blockers.append(
            _blocker(
                'proof-semantic-missing',
                '没有提供 normalized Clang AST 语义资料。',
            )
        )
        obligations.append(
            _obligation(
                'semantic-evidence',
                'blocked',
                '必须提供绑定到当前源文件的语义资料。',
            )
        )
        return _record(obligations, blockers, gap_ids=stable_gap_ids)

    required_hashes = ('source_sha256', 'ast_sha256', 'command_sha256')
    missing_hashes = [
        name for name in required_hashes if not semantic.get(name)
    ]
    if missing_hashes:
        blockers.append(
            _blocker(
                'proof-artifact-binding-incomplete',
                f'语义资料缺少绑定 hash：{", ".join(missing_hashes)}。',
            )
        )
    semantic_coverage = semantic.get('coverage')
    semantic_complete = (
        isinstance(semantic_coverage, dict)
        and semantic_coverage.get('complete') is True
    )
    if not semantic_complete:
        blockers.append(
            _blocker(
                'proof-semantic-incomplete', '语义前端或 lowering 存在缺口。'
            )
        )
    obligations.append(
        _obligation(
            'semantic-complete-and-bound',
            'blocked'
            if missing_hashes or not semantic_complete
            else 'satisfied',
            'AST、源文件、命令和 lowering 必须同源且完整。',
        )
    )

    if effective_gaps:
        blockers.append(
            _blocker(
                'proof-upstream-gaps',
                f'存在 {len(effective_gaps)} 个未解决的上游缺口。',
            )
        )
    obligations.append(
        _obligation(
            'upstream-gaps-closed',
            'blocked' if effective_gaps else 'satisfied',
            '证明范围内不能有未解决缺口。',
        )
    )

    model = semantic.get('kernel_model')
    model_coverage = model.get('coverage') if isinstance(model, dict) else None
    model_complete = (
        isinstance(model_coverage, dict)
        and model_coverage.get('complete') is True
    )
    if not isinstance(model, dict) or not model_complete:
        blockers.append(
            _blocker(
                'proof-kernel-model-incomplete',
                'Kernel 语义模型不存在或不完整。',
            )
        )
    obligations.append(
        _obligation(
            'kernel-model-complete',
            'satisfied'
            if isinstance(model, dict) and model_complete
            else 'blocked',
            '必须存在完整的通用 Kernel 语义模型。',
        )
    )
    if not isinstance(model, dict):
        return _record(obligations, blockers, gap_ids=stable_gap_ids)

    dependencies = model.get('dependencies')
    dependency_blockers = (
        [
            item
            for item in dependencies
            if not isinstance(item, dict)
            or item.get('resolved') is not True
            or item.get('contract_status') != 'observed'
        ]
        if isinstance(dependencies, list)
        else [{'target': '<missing>'}]
    )
    if dependency_blockers:
        blockers.append(
            _blocker(
                'proof-dependency-unmodeled',
                '入口包含调用依赖，通用证明没有递归证明被调用实现。',
            )
        )
    obligations.append(
        _obligation(
            'dependencies-closed',
            'blocked' if dependency_blockers else 'satisfied',
            '入口不能依赖未递归建模的函数实现。',
        )
    )

    conditions = model.get('conditions')
    condition_blockers = conditions if isinstance(conditions, list) else []
    if condition_blockers:
        blockers.append(
            _blocker(
                'proof-control-flow-uncovered',
                '存在分支或循环，但通用模型没有完成全路径覆盖证明。',
            )
        )
    obligations.append(
        _obligation(
            'control-flow-covered',
            'blocked' if condition_blockers else 'satisfied',
            '入口不能包含未完成路径覆盖的分支或循环。',
        )
    )

    facts = semantic.get('facts')
    cast_count = facts.get('cast_count', 0) if isinstance(facts, dict) else 0
    if cast_count:
        blockers.append(
            _blocker(
                'proof-cast-unproven', '存在未由通用规则证明安全的类型转换。'
            )
        )
    obligations.append(
        _obligation(
            'casts-proven',
            'blocked' if cast_count else 'satisfied',
            '不能存在未证明的类型转换。',
        )
    )

    memory_operations = model.get('memory_operations')
    launches = model.get('launches')
    memory_blocked = bool(memory_operations)
    launch_blocked = bool(launches)
    if memory_blocked:
        blockers.append(
            _blocker(
                'proof-memory-boundary-unproven',
                '存在内存操作，但通用模型没有证明 bytes、offset 和 dtype 边界。',
            )
        )
    if launch_blocked:
        blockers.append(
            _blocker(
                'proof-launch-boundary-unproven',
                '存在 CUDA launch，但通用模型没有证明配置和参数边界。',
            )
        )
    obligations.extend(
        [
            _obligation(
                'memory-boundaries-proven',
                'blocked' if memory_blocked else 'satisfied',
                '内存操作必须具备完整边界证明。',
            ),
            _obligation(
                'launch-boundaries-proven',
                'blocked' if launch_blocked else 'satisfied',
                'CUDA launch 必须具备完整配置证明。',
            ),
        ]
    )
    return _record(obligations, blockers, gap_ids=stable_gap_ids)


def _record(
    obligations: list[dict[str, object]],
    blockers: list[dict[str, object]],
    *,
    gap_ids: list[str] | None = None,
) -> dict[str, object]:
    eligible = not blockers
    stable_gap_ids = sorted(set(gap_ids or []))
    for item in obligations:
        if item.get('status') == 'blocked' and stable_gap_ids:
            item['gap_ids'] = stable_gap_ids
    for item in blockers:
        if stable_gap_ids and 'gap_ids' not in item:
            item['gap_ids'] = stable_gap_ids
    return {
        'format': GENERIC_PROOF_FORMAT,
        'eligible': eligible,
        'scope': 'entry-local-no-unmodeled-boundary-operations',
        'claim': (
            '当前入口在完整 normalized AST/IR 中没有未建模的依赖、控制流、'
            '类型转换、内存或 launch 边界操作。'
        ),
        'obligations': obligations,
        'blockers': blockers,
        'gap_ids': stable_gap_ids,
        'obligation_coverage': obligation_coverage(obligations),
        'unknown_classification': classify_unknown_blockers(
            'supported_static' if eligible else 'unknown', blockers
        ),
        'recovery_recommendations': recovery_recommendations(blockers),
        'reason': (
            '所有通用证明义务已满足。'
            if eligible
            else f'仍有 {len(blockers)} 个通用证明义务未满足。'
        ),
    }
