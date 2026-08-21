from pathlib import Path

import pytest

from paddle_phi_analyzer.analysis.rules import (
    GENERIC_FILE_RULE,
    LOAD_KERNEL_RULE,
    RulePackError,
    get_rule_pack,
    rule_pack_for_kernel,
    rule_pack_for_target,
    rule_pack_metadata,
)
from paddle_phi_analyzer.frontend.target import descriptor_from_path
from paddle_phi_analyzer.frontend.workspace import AnalysisTarget


def _kernel() -> AnalysisTarget:
    return AnalysisTarget(
        target_id='load-gpu-float',
        paddle_commit='1' * 40,
        kernel_name='load',
        backend='GPU',
        layout='ALL_LAYOUT',
        dtype='float',
        source=Path('paddle/phi/kernels/gpu/load_kernel.cu'),
        entry='phi::LoadKernel',
    )


def test_load_rule_pack_is_selected_for_locked_kernel():
    pack = rule_pack_for_kernel(_kernel())

    assert pack is LOAD_KERNEL_RULE
    assert pack.metadata()['rule_set'] == 'load-kernel-v1'
    assert get_rule_pack('load-kernel-v1') is pack


def test_generic_rule_pack_is_selected_for_file_target(tmp_path):
    source = tmp_path / 'fixture.txt'
    source.write_text('data', encoding='utf-8')
    target = descriptor_from_path(source, project_root=tmp_path)

    assert rule_pack_for_target(target) is GENERIC_FILE_RULE


def test_unknown_kernel_is_rejected_without_fallback_to_generic_rule():
    target = _kernel()
    target = AnalysisTarget(
        target_id=target.target_id,
        paddle_commit=target.paddle_commit,
        kernel_name='other',
        backend=target.backend,
        layout=target.layout,
        dtype=target.dtype,
        source=target.source,
        entry='phi::OtherKernel',
    )

    with pytest.raises(RulePackError, match='没有唯一适用规则包'):
        rule_pack_for_kernel(target)


def test_rule_metadata_is_stable_and_sorted():
    metadata = rule_pack_metadata()

    assert [item['rule_set'] for item in metadata] == [
        'generic-file-v1',
        'generic-kernel-v1',
        'load-kernel-v1',
    ]
