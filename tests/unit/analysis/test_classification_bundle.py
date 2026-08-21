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

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from paddle_phi_analyzer.analysis.classification_bundle import (
    _MANIFEST_FIELDS,
    ClassificationBundleError,
    load_classification_bundle,
    prepare_classification_bundle,
)
from paddle_phi_analyzer.frontend.workspace import AnalysisTarget

COMMIT = '1' * 40
EVIDENCE = '2' * 64


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _context(tmp_path: Path, *, all_rejected: bool = False):
    run = tmp_path / '.workspace/runs/test-run'
    directory = run / 'paths'
    gaps = []
    paths = [
        {
            'path_id': 'path-1111111111111111',
            'name': 'null-output',
            'solver_result': 'sat',
            'outcome': 'rejected',
            'blocking_gap_ids': [],
        }
    ]
    if not all_rejected:
        codes = [
            'model-call-lowering-incomplete',
            'call-argument-binding-incomplete',
            'boundary-condition-unresolved',
            'input-condition-unresolved',
            'model-call-nested-calls-not-reviewed',
            'external-source',
            'path-rule-input-missing',
        ]
        gaps = [
            {
                'gap_id': f'gap-{index:016x}',
                'scope_id': 'entry' if index else 'mcall-1',
                'code': code,
                'message': code,
            }
            for index, code in enumerate(codes)
        ]
        paths.extend(
            [
                {
                    'path_id': 'path-2222222222222222',
                    'name': 'full-record-no-conversion',
                    'solver_result': 'sat',
                    'outcome': 'unknown',
                    'blocking_gap_ids': [gaps[0]['gap_id']],
                },
                {
                    'path_id': 'path-3333333333333333',
                    'name': 'shaped-conversion',
                    'solver_result': 'sat',
                    'outcome': 'unknown',
                    'blocking_gap_ids': [item['gap_id'] for item in gaps],
                },
            ]
        )
    path_record = directory / 'paths.json'
    _write_json(
        path_record,
        {
            'classification': None,
            'paths': paths,
            'gaps': gaps,
        },
    )
    path_manifest = directory / 'paths-manifest.json'
    _write_json(path_manifest, {'schema_version': 1})
    path_bundle = SimpleNamespace(
        directory=directory,
        manifest_sha256=_sha256(path_manifest),
        record_sha256=_sha256(path_record),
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
        'path_bundle': path_bundle,
        'path_evidence_id': EVIDENCE,
    }


def test_classification_keeps_unknown_and_rejected_paths(tmp_path):
    arguments = _context(tmp_path)

    first = prepare_classification_bundle(**arguments)
    second = prepare_classification_bundle(**arguments)
    record = json.loads((first.directory / 'classification.json').read_text())

    assert first == second
    assert first.result == 'unknown'
    assert first.path_count == 3
    assert first.rejected_path_count == 1
    assert first.unknown_path_count == 2
    assert first.gap_count == 7
    assert first.gap_group_count == 7
    assert len(record['rejected_path_ids']) == 1
    assert len(record['unresolved_path_ids']) == 2
    assert record['findings'] == []
    assert record['supported_static_gate']['eligible'] is False
    assert (
        record['gaps']
        == json.loads(
            (arguments['path_bundle'].directory / 'paths.json').read_text()
        )['gaps']
    )
    schema = json.loads(
        Path(
            'schemas/phi-boundary/analysis/classification-manifest-v1.schema.json'
        ).read_text()
    )
    assert set(schema['required']) == _MANIFEST_FIELDS


def test_classification_reports_clean_reject_only_when_all_paths_reject(
    tmp_path,
):
    arguments = _context(tmp_path, all_rejected=True)

    bundle = prepare_classification_bundle(**arguments)
    record = json.loads((bundle.directory / 'classification.json').read_text())

    assert bundle.result == 'clean_reject'
    assert bundle.rejected_path_count == 1
    assert bundle.unknown_path_count == 0
    assert record['unresolved_path_ids'] == []
    assert record['supported_static_gate']['eligible'] is False


def test_classification_turns_missing_guard_into_finding(tmp_path):
    arguments = _context(tmp_path)
    path = arguments['path_bundle'].directory / 'paths.json'
    record = json.loads(path.read_text())
    record['gaps'][0]['code'] = 'boundary-condition-missing-guard'
    record['gaps'][0]['condition_id'] = 'bcond-1111111111111111'
    _write_json(path, record)
    arguments['path_bundle'].record_sha256 = _sha256(path)

    bundle = prepare_classification_bundle(**arguments)
    result = json.loads((bundle.directory / 'classification.json').read_text())

    assert bundle.result == 'bug'
    assert bundle.finding_count == 1
    assert bundle.gap_count == 6
    assert result['findings'][0]['kind'] == 'missing_boundary_check'
    assert result['finding_path_ids'] == ['path-2222222222222222']


def test_classification_rejects_unknown_path_without_gap(tmp_path):
    arguments = _context(tmp_path)
    path = arguments['path_bundle'].directory / 'paths.json'
    record = json.loads(path.read_text())
    record['paths'][1]['blocking_gap_ids'] = []
    _write_json(path, record)
    arguments['path_bundle'].record_sha256 = _sha256(path)

    with pytest.raises(ClassificationBundleError, match='必须引用阻塞缺口'):
        prepare_classification_bundle(**arguments)


def test_classification_rejects_modified_record(tmp_path):
    arguments = _context(tmp_path)
    bundle = prepare_classification_bundle(**arguments)
    (bundle.directory / 'classification.json').write_text('{}\n')

    with pytest.raises(ClassificationBundleError, match='不一致'):
        load_classification_bundle(directory=bundle.directory, **arguments)
