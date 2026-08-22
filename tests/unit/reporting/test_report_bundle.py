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
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from paddle_phi_analyzer.analysis.classification_bundle import (
    ClassificationBundle,
)
from paddle_phi_analyzer.frontend.workspace import AnalysisTarget
from paddle_phi_analyzer.reporting.report_bundle import (
    ReportBundleError,
    load_report_bundle,
    prepare_report_bundle,
)
from paddle_phi_analyzer.runtime.generic_artifacts import (
    prepare_generic_report_artifacts,
)
from paddle_phi_analyzer.runtime.schema_registry import schema_path

COMMIT = '1' * 40
EVIDENCE = '2' * 64


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def _context(tmp_path: Path):
    run = tmp_path / '.workspace/runs/load-gpu-float-test'
    directory = run / 'classification'
    directory.mkdir(parents=True)
    _write_json(
        directory / 'classification.json',
        {
            'schema_version': 1,
            'run_id': run.name,
            'target_id': 'load-gpu-float',
            'paddle_commit': COMMIT,
            'entry': 'phi::LoadKernel',
            'result': 'bug',
            'reasons': ['确认 1 项源码缺少边界检查。'],
            'findings': [
                {
                    'finding_id': 'finding-1111111111111111',
                    'kind': 'missing_boundary_check',
                    'title': '源码缺少边界检查',
                    'explanation': '读取后没有检查文件是否足够长。',
                    'scope_id': 'entry',
                    'condition_id': 'bcond-1111111111111111',
                    'evidence_id': '3' * 64,
                    'source_gap_id': 'gap-1111111111111111',
                }
            ],
            'path_assessments': [
                {
                    'path_id': 'path-1111111111111111',
                    'name': '文件打开失败',
                    'result': 'clean_reject',
                    'reason': '文件打开失败后立即拒绝。',
                    'blocking_gap_ids': [],
                    'finding_source_ids': [],
                    'unresolved_gap_ids': [],
                },
                {
                    'path_id': 'path-2222222222222222',
                    'name': '读取文件',
                    'result': 'bug',
                    'reason': '可以到达缺少检查的位置。',
                    'blocking_gap_ids': ['gap-1111111111111111'],
                    'finding_source_ids': ['gap-1111111111111111'],
                    'unresolved_gap_ids': [],
                },
            ],
            'gaps': [],
            'supported_static_gate': {
                'eligible': False,
                'reason': '当前规则不能产生通过结论。',
            },
        },
    )
    manifest = directory / 'classification-manifest.json'
    manifest.write_text('{}\n')
    classification = ClassificationBundle(
        directory=directory,
        manifest=manifest,
        manifest_sha256='4' * 64,
        record_sha256='5' * 64,
        result='bug',
        path_count=2,
        rejected_path_count=1,
        unknown_path_count=0,
        finding_count=1,
        gap_count=0,
        gap_group_count=0,
    )
    target = AnalysisTarget(
        target_id='load-gpu-float',
        paddle_commit=COMMIT,
        kernel_name='load',
        backend='GPU',
        layout='ALL_LAYOUT',
        dtype='float',
        source=Path('paddle/phi/kernels/gpu/load_kernel.cu'),
        entry='phi::LoadKernel',
    )
    return {
        'project_root': tmp_path,
        'run_directory': run,
        'target': target,
        'paddle_commit': COMMIT,
        'classification': classification,
        'classification_evidence_id': EVIDENCE,
    }


def test_report_builds_json_and_plain_markdown(tmp_path):
    arguments = _context(tmp_path)
    bundle = prepare_report_bundle(**arguments)
    report = json.loads((bundle.directory / 'report.json').read_text())
    markdown = (bundle.directory / 'report.md').read_text()

    assert bundle.result == 'bug'
    assert bundle.finding_count == 1
    assert report['summary']['rejected_path_count'] == 1
    assert report['evidence']['classification_evidence_id'] == EVIDENCE
    assert '**结论：发现问题**' in markdown
    assert '`bcond-1111111111111111`' in markdown
    assert f'`{"3" * 64}`' in markdown


def test_report_embeds_generic_proof_summary(tmp_path):
    arguments = _context(tmp_path)
    source = tmp_path / 'kernel.cc'
    source.write_text('void Kernel() {}\n', encoding='utf-8')
    ast_directory = tmp_path / '.workspace/runs/generic/source'
    ast_directory.mkdir(parents=True)
    node = {
        'kind': 'CompoundStmt',
        'name': None,
        'type_name': None,
        'value': None,
        'opcode': None,
        'cast_kind': None,
        'value_category': None,
        'referenced_name': None,
        'referenced_kind': None,
        'has_else': False,
        'location': None,
        'children': [],
    }
    function = {
        **node,
        'kind': 'FunctionDecl',
        'name': 'Kernel',
        'type_name': 'void ()',
        'children': [node],
    }
    ast = {
        'source': str(source),
        'command': ['clang++', '-fsyntax-only'],
        'root': {**node, 'kind': 'TranslationUnitDecl', 'children': [function]},
    }
    (ast_directory / 'ast.json').write_text(json.dumps(ast), encoding='utf-8')
    generic = prepare_generic_report_artifacts(
        project_root=tmp_path,
        source_bundle=SimpleNamespace(directory=ast_directory),
        entry='Kernel',
    )

    bundle = prepare_report_bundle(
        **arguments,
        generic_report=generic.report,
    )
    report = json.loads((bundle.directory / 'report.json').read_text())
    markdown = (bundle.directory / 'report.md').read_text()

    assert report['generic_analysis']['report_id'] == generic.report.report_id
    assert report['generic_analysis']['summary']['obligation_count'] > 0
    assert '## 通用证明资料' in markdown
    assert '### 通用路径' in markdown
    assert '### Proof obligations' in markdown
    assert '### 通用证明阻塞项' in markdown
    schema = json.loads(
        schema_path(Path('.'), 'reporting', 'report-v1.schema.json').read_text()
    )
    Draft202012Validator(schema).validate(report)


def test_report_rejects_modified_markdown(tmp_path):
    arguments = _context(tmp_path)
    bundle = prepare_report_bundle(**arguments)
    (bundle.directory / 'report.md').write_text('modified\n')

    with pytest.raises(ReportBundleError, match='与清单不一致'):
        load_report_bundle(directory=bundle.directory, **arguments)


def test_report_rejects_modified_json(tmp_path):
    arguments = _context(tmp_path)
    bundle = prepare_report_bundle(**arguments)
    report_path = bundle.directory / 'report.json'
    report = json.loads(report_path.read_text())
    report['result_text'] = '被篡改的结论'
    report_path.write_text(json.dumps(report) + '\n', encoding='utf-8')

    with pytest.raises(ReportBundleError, match='与清单不一致'):
        load_report_bundle(directory=bundle.directory, **arguments)


def test_report_rejects_modified_manifest(tmp_path):
    arguments = _context(tmp_path)
    bundle = prepare_report_bundle(**arguments)
    manifest_path = bundle.directory / 'report-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['classification_evidence_id'] = '9' * 64
    manifest_path.write_text(json.dumps(manifest) + '\n', encoding='utf-8')

    with pytest.raises(ReportBundleError, match='classification_evidence_id'):
        load_report_bundle(directory=bundle.directory, **arguments)


def test_report_rejects_wrong_classification_evidence(tmp_path):
    arguments = _context(tmp_path)
    bundle = prepare_report_bundle(**arguments)

    arguments['classification_evidence_id'] = '9' * 64
    with pytest.raises(ReportBundleError, match='classification_evidence_id'):
        load_report_bundle(directory=bundle.directory, **arguments)


def test_report_schemas_accept_generated_files(tmp_path):
    arguments = _context(tmp_path)
    bundle = prepare_report_bundle(**arguments)
    schemas = (
        ('report-manifest-v1.schema.json', bundle.manifest),
        ('report-v1.schema.json', bundle.directory / 'report.json'),
    )
    for schema_name, payload_path in schemas:
        schema = json.loads(
            schema_path(Path('.'), 'reporting', schema_name).read_text()
        )
        Draft202012Validator(schema).validate(
            json.loads(payload_path.read_text())
        )
