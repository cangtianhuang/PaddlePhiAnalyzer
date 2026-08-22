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

import pytest

from paddle_phi_analyzer.frontend.workspace import AnalysisTarget
from paddle_phi_analyzer.modeling.model_call_bundle import (
    _MANIFEST_FIELDS,
    _RECORD_SUMMARY_FIELDS,
    DependencyModelInput,
    ModelCallBundleError,
    load_model_call_bundle,
    model_call_candidate_ids,
    prepare_model_call_bundle,
)
from paddle_phi_analyzer.modeling.model_call_selection import (
    ModelCallSelectionError,
    prepare_model_call_selection,
)
from paddle_phi_analyzer.modeling.model_call_source_bundle import (
    _MANIFEST_FIELDS as SOURCE_MANIFEST_FIELDS,
)
from paddle_phi_analyzer.modeling.model_call_source_bundle import (
    _RECORD_SUMMARY_FIELDS as SOURCE_RECORD_SUMMARY_FIELDS,
)
from paddle_phi_analyzer.modeling.model_call_source_bundle import (
    ModelCallSourceBundleError,
    _record_payload,
    _source_matches,
    load_model_call_source_bundle,
    prepare_model_call_source_bundle,
)
from paddle_phi_analyzer.modeling.selection import SelectionError

COMMIT = '1' * 40
EVIDENCE_ID = '2' * 64


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding='utf-8')


def _fixture(tmp_path: Path):
    run = tmp_path / '.workspace/runs/test-run'
    model_directory = run / 'dependency-models/dep-1111111111111111'
    location = {
        'path': 'paddle/phi/core/helper.cc',
        'line': 10,
        'column': 3,
    }
    calls = [
        ('Nested', 'CallExpr', True, 10),
        ('operator=', 'CXXOperatorCallExpr', True, 11),
        ('__builtin_expect', 'CallExpr', True, 13),
        ('InvalidArgument', 'CallExpr', False, 13),
    ]
    direct_calls = [
        {
            'function': function,
            'kind': kind,
            'resolved': resolved,
            'location': {**location, 'line': line},
        }
        for function, kind, resolved, line in calls
    ]
    nested = [
        {
            'candidate_id': f'nested-{index:016x}',
            'function': function,
            'reason': '需要决定是否继续。',
            'location': {**location, 'line': line},
        }
        for index, (function, _, _, line) in enumerate(calls, start=1)
    ]
    record = {
        'schema_version': 1,
        'run_id': run.name,
        'target_id': 'load-gpu-float',
        'paddle_commit': COMMIT,
        'candidate': {
            'candidate_id': 'dep-1111111111111111',
            'function': 'Helper',
            'kind': 'call',
        },
        'resolution': 'modeled',
        'parse': {},
        'functions': [
            {
                'model_id': 'model-1111111111111111',
                'direct_calls': direct_calls,
                'new_dependency_candidates': nested,
            }
        ],
        'new_dependency_candidates': nested,
        'gaps': [],
    }
    record_path = model_directory / 'dependency-model.json'
    _write_json(record_path, record)
    manifest = {
        'schema_version': 1,
        'run_id': run.name,
        'target_id': 'load-gpu-float',
        'paddle_commit': COMMIT,
        'candidate_id': 'dep-1111111111111111',
        'record': {'sha256': _sha256(record_path)},
    }
    manifest_path = model_directory / 'dependency-model-manifest.json'
    _write_json(manifest_path, manifest)
    model_input = DependencyModelInput(
        candidate_id='dep-1111111111111111',
        evidence_id=EVIDENCE_ID,
        directory=model_directory,
        manifest_sha256=_sha256(manifest_path),
        record_sha256=_sha256(record_path),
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
    return run, target, model_input


def test_model_call_bundle_groups_candidates_and_records_filters(tmp_path):
    run, target, model_input = _fixture(tmp_path)

    first = prepare_model_call_bundle(
        project_root=tmp_path,
        run_directory=run,
        target=target,
        paddle_commit=COMMIT,
        model_inputs=(model_input,),
    )
    second = prepare_model_call_bundle(
        project_root=tmp_path,
        run_directory=run,
        target=target,
        paddle_commit=COMMIT,
        model_inputs=(model_input,),
    )
    payload = json.loads(
        (first.directory / 'model-call-candidates.json').read_text(
            encoding='utf-8'
        )
    )

    assert first == second
    assert first.raw_call_count == 4
    assert first.candidate_count == 1
    assert first.filtered_group_count == 3
    assert first.filtered_call_count == 3
    assert payload['candidates'][0]['function'] == 'Nested'
    assert payload['candidates'][0]['relevance'] == 'unreviewed'
    assert {item['filter_category'] for item in payload['filtered_calls']} == {
        'compiler_builtin',
        'diagnostic_helper',
        'language_operator',
    }


def test_model_call_schema_matches_manifest_fields():
    schema = json.loads(
        Path(
            'schemas/phi-boundary/modeling/model-call-manifest-v1.schema.json'
        ).read_text(encoding='utf-8')
    )

    assert set(schema['required']) == _MANIFEST_FIELDS
    assert set(schema['properties']['record']['required']) == (
        _RECORD_SUMMARY_FIELDS
    )


def test_model_call_bundle_rejects_modified_model_input(tmp_path):
    run, target, model_input = _fixture(tmp_path)
    bundle = prepare_model_call_bundle(
        project_root=tmp_path,
        run_directory=run,
        target=target,
        paddle_commit=COMMIT,
        model_inputs=(model_input,),
    )
    (model_input.directory / 'dependency-model.json').write_text(
        '{}\n', encoding='utf-8'
    )

    with pytest.raises(ModelCallBundleError, match='依赖模型记录'):
        load_model_call_bundle(
            project_root=tmp_path,
            directory=bundle.directory,
            run_directory=run,
            target=target,
            paddle_commit=COMMIT,
            model_inputs=(model_input,),
        )


def test_model_call_selection_requires_all_candidates_and_is_idempotent(
    tmp_path,
):
    run, target, model_input = _fixture(tmp_path)
    bundle = prepare_model_call_bundle(
        project_root=tmp_path,
        run_directory=run,
        target=target,
        paddle_commit=COMMIT,
        model_inputs=(model_input,),
    )
    candidates = json.loads(
        (bundle.directory / 'model-call-candidates.json').read_text(
            encoding='utf-8'
        )
    )['candidates']
    request = tmp_path / '.workspace/requests/model-call-selection.json'
    _write_json(
        request,
        {
            'schema_version': 1,
            'run_id': run.name,
            'target_id': target.target_id,
            'paddle_commit': COMMIT,
            'model_call_evidence_id': '3' * 64,
            'model_call_manifest_sha256': bundle.manifest_sha256,
            'decisions': [
                {
                    'candidate_id': candidates[0]['candidate_id'],
                    'decision': 'follow',
                    'reason': '该调用接收父函数的边界数据。',
                }
            ],
        },
    )

    first = prepare_model_call_selection(
        project_root=tmp_path,
        run_directory=run,
        request_path=request,
        target=target,
        paddle_commit=COMMIT,
        model_call_bundle=bundle,
        model_call_evidence_id='3' * 64,
    )
    second = prepare_model_call_selection(
        project_root=tmp_path,
        run_directory=run,
        request_path=request,
        target=target,
        paddle_commit=COMMIT,
        model_call_bundle=bundle,
        model_call_evidence_id='3' * 64,
    )

    assert first == second
    assert first.decision_count == 1
    assert first.follow_count == 1
    schema = json.loads(
        Path(
            'schemas/phi-boundary/modeling/model-call-selection-manifest-v1.schema.json'
        ).read_text(encoding='utf-8')
    )
    manifest = json.loads(first.manifest.read_text(encoding='utf-8'))
    assert set(manifest) == set(schema['required'])


def test_model_call_selection_rejects_missing_candidate(tmp_path):
    run, target, model_input = _fixture(tmp_path)
    bundle = prepare_model_call_bundle(
        project_root=tmp_path,
        run_directory=run,
        target=target,
        paddle_commit=COMMIT,
        model_inputs=(model_input,),
    )
    request = tmp_path / 'selection.json'
    _write_json(
        request,
        {
            'schema_version': 1,
            'run_id': run.name,
            'target_id': target.target_id,
            'paddle_commit': COMMIT,
            'model_call_evidence_id': '3' * 64,
            'model_call_manifest_sha256': bundle.manifest_sha256,
            'decisions': [],
        },
    )

    with pytest.raises(ModelCallSelectionError, match='覆盖全部候选') as error:
        prepare_model_call_selection(
            project_root=tmp_path,
            run_directory=run,
            request_path=request,
            target=target,
            paddle_commit=COMMIT,
            model_call_bundle=bundle,
            model_call_evidence_id='3' * 64,
        )
    assert isinstance(error.value.__cause__, SelectionError)


def test_model_call_source_is_repeatable_and_checks_saved_excerpt(tmp_path):
    run, target, model_input = _fixture(tmp_path)
    model_calls = prepare_model_call_bundle(
        project_root=tmp_path,
        run_directory=run,
        target=target,
        paddle_commit=COMMIT,
        model_inputs=(model_input,),
    )
    candidate_id = model_call_candidate_ids(model_calls)[0]
    request = tmp_path / '.workspace/requests/model-call-source.json'
    _write_json(
        request,
        {
            'schema_version': 1,
            'run_id': run.name,
            'target_id': target.target_id,
            'paddle_commit': COMMIT,
            'model_call_evidence_id': '3' * 64,
            'model_call_manifest_sha256': model_calls.manifest_sha256,
            'decisions': [
                {
                    'candidate_id': candidate_id,
                    'decision': 'follow',
                    'reason': '该调用接收父函数中的边界数据。',
                }
            ],
        },
    )
    selection = prepare_model_call_selection(
        project_root=tmp_path,
        run_directory=run,
        request_path=request,
        target=target,
        paddle_commit=COMMIT,
        model_call_bundle=model_calls,
        model_call_evidence_id='3' * 64,
    )
    paddle_root = tmp_path / '.workspace/paddle'
    source = paddle_root / 'paddle/phi/core/helper.cc'
    source.parent.mkdir(parents=True)
    source.write_text('void Nested() {\n}\n', encoding='utf-8')

    first = prepare_model_call_source_bundle(
        project_root=tmp_path,
        run_directory=run,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        candidate_id=candidate_id,
        model_call_bundle=model_calls,
        selection_bundle=selection,
    )
    second = prepare_model_call_source_bundle(
        project_root=tmp_path,
        run_directory=run,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        candidate_id=candidate_id,
        model_call_bundle=model_calls,
        selection_bundle=selection,
    )

    assert first == second
    assert first.resolution == 'source_captured'
    assert first.definition_count == 1
    schema = json.loads(
        Path(
            'schemas/phi-boundary/modeling/model-call-source-manifest-v1.schema.json'
        ).read_text(encoding='utf-8')
    )
    manifest = json.loads(first.manifest.read_text(encoding='utf-8'))
    assert set(manifest) == SOURCE_MANIFEST_FIELDS == set(schema['required'])
    assert set(manifest['record']) == SOURCE_RECORD_SUMMARY_FIELDS

    (first.directory / 'source-01.txt').write_text(
        'changed\n', encoding='utf-8'
    )
    with pytest.raises(ModelCallSourceBundleError, match='片段缺失或发生变化'):
        load_model_call_source_bundle(
            project_root=tmp_path,
            directory=first.directory,
            run_directory=run,
            paddle_root=paddle_root,
            target=target,
            paddle_commit=COMMIT,
            candidate_id=candidate_id,
            model_call_bundle=model_calls,
            selection_bundle=selection,
        )


def test_member_without_receiver_type_stays_external(tmp_path):
    run, target, _ = _fixture(tmp_path)
    paddle_root = tmp_path / '.workspace/paddle'
    source = paddle_root / 'paddle/phi/core/helper.cc'
    source.parent.mkdir(parents=True)
    source.write_text('void resize() {\n}\n', encoding='utf-8')
    output = tmp_path / 'output'
    output.mkdir()

    record = _record_payload(
        run_directory=run,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        candidate={
            'candidate_id': 'mcall-1111111111111111',
            'function': 'resize',
            'parent_candidate_id': 'dep-1111111111111111',
            'parent_function': 'Helper',
            'kinds': ['CXXMemberCallExpr'],
            'locations': [
                {
                    'path': 'paddle/phi/core/helper.cc',
                    'line': 1,
                    'column': 1,
                }
            ],
        },
        selection_reason='该调用接收父函数中的边界数据。',
        output_directory=output,
    )

    assert record['resolution'] == 'external_contract'
    assert record['sources'] == []
    assert record['expansion']['mode'] == 'public_contract'
    assert record['gaps'] == []
    assert list(output.iterdir()) == []


def test_standard_vector_data_uses_public_contract(tmp_path):
    run, target, _ = _fixture(tmp_path)
    paddle_root = tmp_path / '.workspace/paddle'
    source = paddle_root / 'paddle/phi/core/helper.cc'
    source.parent.mkdir(parents=True)
    source.write_text('void data() {}\n', encoding='utf-8')
    output = tmp_path / 'output'
    output.mkdir()

    record = _record_payload(
        run_directory=run,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=COMMIT,
        candidate={
            'candidate_id': 'mcall-2222222222222222',
            'function': 'data',
            'parent_candidate_id': 'dep-1111111111111111',
            'parent_function': 'Helper',
            'kinds': ['CXXMemberCallExpr'],
            'receiver_types': ['std::vector<size_t>'],
            'argument_type_sets': [[]],
            'locations': [
                {
                    'path': 'paddle/phi/core/helper.cc',
                    'line': 1,
                    'column': 1,
                }
            ],
        },
        selection_reason='该调用读取标准容器存储边界。',
        output_directory=output,
    )

    assert record['resolution'] == 'external_contract'
    assert record['candidate']['argument_type_sets'] == [[]]
    assert record['expansion']['mode'] == 'public_contract'
    assert record['gaps'] == []
    assert list(output.iterdir()) == []


def test_member_source_lookup_filters_out_of_line_owner(tmp_path):
    run, target, _ = _fixture(tmp_path)
    paddle_root = tmp_path / '.workspace/paddle'
    source = paddle_root / 'paddle/phi/backends/gpu/gpu_context.cc'
    source.parent.mkdir(parents=True)
    source.write_text(
        'const Place& GPUContext::GetPlace() const { return place_; }\n'
        'const Place& GPUPinnedContext::GetPlace() const { return place_; }\n',
        encoding='utf-8',
    )
    output = tmp_path / 'output'
    output.mkdir()

    matches = _source_matches(
        paddle_root=paddle_root,
        candidate={
            'function': 'GetPlace',
            'receiver_types': ['const phi::GPUContext'],
        },
        search_paths=(Path('paddle/phi/backends/gpu/gpu_context.cc'),),
        output_directory=output,
    )

    assert [(item['start_line'], item['end_line']) for item in matches] == [
        (1, 1)
    ]
