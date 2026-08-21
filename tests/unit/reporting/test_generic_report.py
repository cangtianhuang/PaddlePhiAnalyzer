import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from paddle_phi_analyzer.analysis.generic_bundle import GenericAnalysisError
from paddle_phi_analyzer.frontend.file_inventory import build_inventory
from paddle_phi_analyzer.frontend.target import descriptor_from_path
from paddle_phi_analyzer.reporting.generic_report import (
    GenericReportError,
    prepare_generic_report,
)

PROJECT_ROOT = Path(__file__).parents[3]


def _inventory(tmp_path):
    source = tmp_path / 'src'
    source.mkdir()
    (source / 'module.py').write_text('print("ok")\n', encoding='utf-8')
    descriptor = descriptor_from_path(source, project_root=tmp_path)
    return build_inventory(descriptor, project_root=tmp_path)


def test_generic_report_is_persistent_idempotent_and_unknown(tmp_path):
    inventory = _inventory(tmp_path)

    first = prepare_generic_report(inventory, project_root=tmp_path)
    second = prepare_generic_report(inventory, project_root=tmp_path)

    assert first == second
    assert first.result == 'unknown'
    assert first.file_count == 1
    assert first.gap_count >= 1
    analysis = json.loads(
        (first.directory / 'analysis.json').read_text(encoding='utf-8')
    )
    report = json.loads(
        (first.directory / 'report.json').read_text(encoding='utf-8')
    )
    manifest = json.loads(first.manifest.read_text(encoding='utf-8'))
    assert analysis['supported_static_gate']['eligible'] is False
    assert '# 通用文件分析报告' in (first.directory / 'report.md').read_text(
        encoding='utf-8'
    )
    for group, name, value in (
        ('analysis', 'generic-analysis-v1.schema.json', analysis),
        ('reporting', 'generic-file-report-v1.schema.json', report),
        ('reporting', 'generic-inspection-manifest-v1.schema.json', manifest),
    ):
        schema = json.loads(
            (
                PROJECT_ROOT / 'schemas' / 'phi-boundary' / group / name
            ).read_text(encoding='utf-8')
        )
        Draft202012Validator(schema).validate(value)


def test_generic_report_rejects_tampered_artifact(tmp_path):
    inventory = _inventory(tmp_path)
    bundle = prepare_generic_report(inventory, project_root=tmp_path)
    (bundle.directory / 'analysis.json').write_text('{}\n', encoding='utf-8')

    with pytest.raises(GenericReportError, match='哈希不一致'):
        prepare_generic_report(inventory, project_root=tmp_path)


def test_generic_report_rejects_source_changed_after_inventory(tmp_path):
    inventory = _inventory(tmp_path)
    inventory.entries[0].path.write_text('changed\n', encoding='utf-8')

    with pytest.raises(GenericAnalysisError, match='发生变化'):
        prepare_generic_report(inventory, project_root=tmp_path)
