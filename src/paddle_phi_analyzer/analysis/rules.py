"""Rule-pack registry shared by kernel analysis stages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..frontend.target import TargetDescriptor
from ..frontend.workspace import AnalysisTarget


class RulePackError(ValueError):
    pass


class RulePack(Protocol):
    rule_set: str
    classification_rule_set: str

    def supports_kernel(self, target: AnalysisTarget) -> bool: ...

    def supports_target(self, target: TargetDescriptor) -> bool: ...

    def validate_kernel(self, target: AnalysisTarget) -> None: ...

    def metadata(self) -> dict[str, object]: ...


@dataclass(frozen=True)
class KernelRulePack:
    rule_set: str
    classification_rule_set: str
    kernel_name: str
    backend: str
    layout: str
    dtype: str
    entry: str
    description: str
    supported_languages: tuple[str, ...] = ('cuda',)

    def supports_kernel(self, target: AnalysisTarget) -> bool:
        return (
            target.kernel_name == self.kernel_name
            and target.backend == self.backend
            and target.layout == self.layout
            and target.dtype == self.dtype
            and target.entry == self.entry
        )

    def supports_target(self, target: TargetDescriptor) -> bool:
        return (
            target.kind == 'kernel'
            and target.entry == self.entry
            and target.language in self.supported_languages
            and target.rule_set == self.rule_set
        )

    def validate_kernel(self, target: AnalysisTarget) -> None:
        if self.supports_kernel(target):
            return
        identity = (
            target.kernel_name,
            target.backend,
            target.layout,
            target.dtype,
            target.entry,
        )
        expected = (
            self.kernel_name,
            self.backend,
            self.layout,
            self.dtype,
            self.entry,
        )
        raise RulePackError(
            f'{self.rule_set} 不适用于目标 {identity}，期望 {expected}'
        )

    def metadata(self) -> dict[str, object]:
        return {
            'rule_set': self.rule_set,
            'classification_rule_set': self.classification_rule_set,
            'target_kind': 'kernel',
            'description': self.description,
            'kernel': {
                'name': self.kernel_name,
                'backend': self.backend,
                'layout': self.layout,
                'dtype': self.dtype,
                'entry': self.entry,
            },
            'supported_languages': list(self.supported_languages),
            'supported_static': False,
        }


@dataclass(frozen=True)
class GenericFileRulePack:
    rule_set: str = 'generic-file-v1'
    classification_rule_set: str = 'generic-classification-v1'
    description: str = '记录文件事实和解析缺口，不推断 Kernel 安全结论。'

    def supports_kernel(self, target: AnalysisTarget) -> bool:
        return False

    def supports_target(self, target: TargetDescriptor) -> bool:
        return (
            target.kind in {'file', 'directory'}
            and target.rule_set == self.rule_set
        )

    def validate_kernel(self, target: AnalysisTarget) -> None:
        raise RulePackError('generic-file-v1 不接受 Kernel 目标')

    def metadata(self) -> dict[str, object]:
        return {
            'rule_set': self.rule_set,
            'classification_rule_set': self.classification_rule_set,
            'target_kind': 'file-or-directory',
            'description': self.description,
            'supported_static': False,
        }


@dataclass(frozen=True)
class GenericKernelRulePack:
    rule_set: str = 'generic-kernel-v1'
    classification_rule_set: str = 'generic-classification-v1'
    description: str = (
        '记录显式 Kernel 目标的通用语义事实，并按 generic-static-proof-v1 '
        '证明门给出有限范围结论。'
    )

    def supports_kernel(self, target: AnalysisTarget) -> bool:
        return False

    def supports_target(self, target: TargetDescriptor) -> bool:
        return (
            target.kind == 'kernel'
            and target.kernel_name is not None
            and target.entry is not None
            and target.language in {'c', 'cpp', 'cpp-header', 'cuda'}
            and target.rule_set == self.rule_set
        )

    def validate_kernel(self, target: AnalysisTarget) -> None:
        raise RulePackError('generic-kernel-v1 不接受正式 Kernel 运行目标')

    def metadata(self) -> dict[str, object]:
        return {
            'rule_set': self.rule_set,
            'classification_rule_set': self.classification_rule_set,
            'target_kind': 'kernel',
            'description': self.description,
            'supported_static': 'conditional',
            'proof_format': 'generic-static-proof-v1',
        }


LOAD_KERNEL_RULE = KernelRulePack(
    rule_set='load-kernel-v1',
    classification_rule_set='path-classification-v1',
    kernel_name='load',
    backend='GPU',
    layout='ALL_LAYOUT',
    dtype='float',
    entry='phi::LoadKernel',
    description='LoadKernel 文件读取、偏移、shape 和类型转换边界路径。',
)
GENERIC_FILE_RULE = GenericFileRulePack()
GENERIC_KERNEL_RULE = GenericKernelRulePack()

_RULE_PACKS: dict[str, RulePack] = {
    LOAD_KERNEL_RULE.rule_set: LOAD_KERNEL_RULE,
    GENERIC_FILE_RULE.rule_set: GENERIC_FILE_RULE,
    GENERIC_KERNEL_RULE.rule_set: GENERIC_KERNEL_RULE,
}


def register_rule_pack(pack: RulePack) -> None:
    if not pack.rule_set or pack.rule_set in _RULE_PACKS:
        raise RulePackError(f'规则包编号重复或为空：{pack.rule_set}')
    _RULE_PACKS[pack.rule_set] = pack


def get_rule_pack(rule_set: str) -> RulePack:
    try:
        return _RULE_PACKS[rule_set]
    except KeyError as error:
        raise RulePackError(f'未注册的规则包：{rule_set}') from error


def rule_pack_for_kernel(target: AnalysisTarget) -> RulePack:
    matches = [
        pack for pack in _RULE_PACKS.values() if pack.supports_kernel(target)
    ]
    if len(matches) != 1:
        raise RulePackError(
            f'目标没有唯一适用规则包：{target.kernel_name}/{target.backend}/'
            f'{target.layout}/{target.dtype}/{target.entry}'
        )
    return matches[0]


def rule_pack_for_target(target: TargetDescriptor) -> RulePack:
    matches = [
        pack for pack in _RULE_PACKS.values() if pack.supports_target(target)
    ]
    if len(matches) != 1:
        raise RulePackError(f'目标没有唯一适用规则包：{target.target_id}')
    return matches[0]


def rule_pack_metadata() -> tuple[dict[str, object], ...]:
    return tuple(
        pack.metadata()
        for pack in sorted(_RULE_PACKS.values(), key=lambda item: item.rule_set)
    )
