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
import os
import shutil
from pathlib import Path

import pytest

from paddle_phi_analyzer.frontend.build_bundle import BuildBundle
from paddle_phi_analyzer.frontend.compile_db import NormalizedCommand
from paddle_phi_analyzer.frontend.profile import HeaderProfile
from paddle_phi_analyzer.frontend.workspace import AnalysisTarget
from paddle_phi_analyzer.modeling.dependency_model_bundle import (
    _MANIFEST_FIELDS,
    _RECORD_SUMMARY_FIELDS,
    DependencyModelBundleError,
    load_dependency_model_bundle,
    prepare_dependency_model_bundle,
)
from paddle_phi_analyzer.modeling.dependency_source_bundle import (
    DependencySourceBundle,
)
from paddle_phi_analyzer.modeling.function_model import (
    FunctionModelError,
    _derive_command,
)
from paddle_phi_analyzer.modeling.model_call_model_bundle import (
    _MANIFEST_FIELDS as MODEL_CALL_MANIFEST_FIELDS,
)
from paddle_phi_analyzer.modeling.model_call_model_bundle import (
    _RECORD_SUMMARY_FIELDS as MODEL_CALL_RECORD_SUMMARY_FIELDS,
)
from paddle_phi_analyzer.modeling.model_call_model_bundle import (
    ModelCallModelBundleError,
    load_model_call_model_bundle,
    prepare_model_call_model_bundle,
)
from paddle_phi_analyzer.modeling.model_call_source_bundle import (
    ModelCallSourceBundle,
)

COMMIT = '1' * 40
EVIDENCE_ID = '2' * 64


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding='utf-8')


def _fail_function_model(_context) -> dict[str, object]:
    raise FunctionModelError('函数建模失败')


def _context(tmp_path: Path, *, external: bool = False):
    project = tmp_path
    paddle = project / '.workspace/paddle'
    run = project / '.workspace/runs/test-run'
    build_directory = run / 'build'
    source = paddle / 'paddle/phi/kernels/gpu/load_kernel.cu'
    helper = paddle / 'paddle/phi/core/helper.cc'
    source.parent.mkdir(parents=True)
    source.write_text('void LoadKernel() {}\n', encoding='utf-8')
    helper.parent.mkdir(parents=True)
    helper.write_text(
        'void Nested(int);\n'
        'void Helper(int value) { if (value == 0) return; Nested(value); }\n'
        'void Helper(float value, int* out) { if (value > 0) *out = 1; }\n',
        encoding='utf-8',
    )
    _write_json(
        build_directory / 'compile_commands.json',
        [
            {
                'directory': str(build_directory),
                'arguments': [
                    'nvcc',
                    '-std=c++17',
                    f'-I{paddle}',
                    '-c',
                    str(source),
                ],
                'file': str(source),
            }
        ],
    )
    (build_directory / 'build-manifest.json').write_text('{}', encoding='utf-8')
    build = BuildBundle(
        directory=build_directory,
        manifest=build_directory / 'build-manifest.json',
        manifest_sha256='3' * 64,
        compdb_fingerprint='4' * 64,
        normalized_command_sha256='5' * 64,
        generated_header_sha256='6' * 64,
        protoc_version='libprotoc 1',
        profile_id='test-profile',
        profile_fingerprint='7' * 64,
    )
    source_directory = run / 'dependency-sources/dep-1111111111111111'
    source_directory.mkdir(parents=True)
    resolution = 'external_contract' if external else 'source_captured'
    record = {
        'schema_version': 1,
        'run_id': run.name,
        'target_id': 'load-gpu-float',
        'paddle_commit': COMMIT,
        'candidate': {
            'candidate_id': 'dep-1111111111111111',
            'function': 'std::ifstream::<constructor>'
            if external
            else 'Helper',
            'kind': 'constructor' if external else 'call',
            'argument_counts': [] if external else [1, 2],
            'argument_type_sets': (
                [] if external else [['int'], ['float', 'int *']]
            ),
        },
        'resolution': resolution,
        'sources': []
        if external
        else [
            {
                'role': 'definition',
                'path': 'paddle/phi/core/helper.cc',
                'start_line': 2,
                'end_line': 2,
            },
            {
                'role': 'definition',
                'path': 'paddle/phi/core/helper.cc',
                'start_line': 3,
                'end_line': 3,
            },
        ],
        'gaps': [],
    }
    _write_json(source_directory / 'dependency-source.json', record)
    (source_directory / 'dependency-source-manifest.json').write_text(
        '{}', encoding='utf-8'
    )
    source_bundle = DependencySourceBundle(
        directory=source_directory,
        manifest=source_directory / 'dependency-source-manifest.json',
        manifest_sha256='8' * 64,
        record_sha256=_sha256(source_directory / 'dependency-source.json'),
        candidate_id='dep-1111111111111111',
        resolution=resolution,
        source_count=0 if external else 2,
        definition_count=0 if external else 2,
        gap_count=1 if external else 0,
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
    profile = HeaderProfile(
        profile_id='test-profile',
        manifest_path=project / 'profile.json',
        clang=Path(
            os.environ.get('PADDLE_PHI_CLANG')
            or shutil.which('clang++')
            or 'clang++'
        ),
        clang_version='20.1.2',
        cuda_version='12.8.2',
        cuda_root=Path('/usr/local/cuda'),
        paddle_commit=COMMIT,
        parse_mode='clang-native-cuda-discovery',
        fingerprint='7' * 64,
        include_dirs=(),
    )
    return project, paddle, run, target, source_bundle, build, profile


def test_dependency_model_schema_matches_manifest_fields():
    schema = json.loads(
        Path(
            'schemas/phi-boundary/modeling/dependency-model-manifest-v1.schema.json'
        ).read_text(encoding='utf-8')
    )

    assert set(schema['required']) == _MANIFEST_FIELDS
    assert set(schema['properties']['record']['required']) == (
        _RECORD_SUMMARY_FIELDS
    )


def test_header_model_forces_definition_into_fixed_entry_command(tmp_path):
    _, paddle, _, _, _, _, profile = _context(tmp_path)
    entry = paddle / 'paddle/phi/kernels/gpu/load_kernel.cu'
    header = paddle / 'paddle/phi/kernels/gpu/cast_impl.h'
    header.write_text('template <typename T> void CastCUDAKernel();\n')
    base = NormalizedCommand(
        directory=tmp_path,
        source=entry,
        arguments=(
            str(profile.clang),
            '-x',
            'cuda',
            '--cuda-host-only',
            '-nocudalib',
            '-DPADDLE_WITH_CUDA',
            f'--cuda-path={profile.cuda_root}',
            str(entry),
        ),
        diagnostics=(),
        profile_id=profile.profile_id,
        profile_fingerprint=profile.fingerprint,
    )

    command, policy = _derive_command(
        base,
        source=entry,
        profile=profile,
        forced_include=header,
    )

    assert command.source == entry
    assert command.arguments[-3:] == ('-include', str(header), str(entry))
    assert policy == 'fixed-profile-cuda-source-forced-include-v1'


def test_host_model_preserves_cuda_profile_for_cuda_enabled_source(tmp_path):
    _, paddle, _, _, _, _, profile = _context(tmp_path)
    source = paddle / 'paddle/phi/backends/gpu/gpu_context.cc'
    base = NormalizedCommand(
        directory=tmp_path,
        source=source,
        arguments=(
            str(profile.clang),
            '-x',
            'cuda',
            '--cuda-host-only',
            '-nocudalib',
            '-DPADDLE_WITH_CUDA',
            f'--cuda-path={profile.cuda_root}',
            str(source),
        ),
        diagnostics=(),
        profile_id=profile.profile_id,
        profile_fingerprint=profile.fingerprint,
    )

    command, _ = _derive_command(base, source=source, profile=profile)

    assert '-DPADDLE_WITH_CUDA' in command.arguments
    assert f'-I{profile.cuda_root / "include"}' in command.arguments
    assert '--cuda-path=' not in ' '.join(command.arguments)


def test_dependency_model_keeps_overloads_conditions_calls_and_writes(tmp_path):
    project, paddle, run, target, source_bundle, build, profile = _context(
        tmp_path
    )

    bundle = prepare_dependency_model_bundle(
        project_root=project,
        run_directory=run,
        paddle_root=paddle,
        target=target,
        paddle_commit=COMMIT,
        candidate_id=source_bundle.candidate_id,
        source_bundle=source_bundle,
        source_evidence_id=EVIDENCE_ID,
        build_bundle=build,
        profile=profile,
    )
    record = json.loads(
        (bundle.directory / 'dependency-model.json').read_text(encoding='utf-8')
    )

    assert record['run_id'] == 'test-run'
    assert bundle.function_count == 2
    assert record['parse']['attempts'][0]['policy'] == (
        'fixed-profile-host-source-v1'
    )
    assert all(model['branches'] for model in record['functions'])
    assert any(
        call['function'] == 'Nested'
        for model in record['functions']
        for call in model['direct_calls']
    )
    pointer_model = next(
        model for model in record['functions'] if 'int *' in model['signature']
    )
    out_access = next(
        item
        for item in pointer_model['parameter_access']
        if item['name'] == 'out'
    )
    assert out_access['access'] == 'read_write'
    assert record['new_dependency_candidates']
    assert [item['status'] for item in record['call_bindings']] == [
        'bound',
        'bound',
    ]
    assert record['call_bindings'][0]['selected_model_id'].startswith('model-')


def test_dependency_model_uses_external_contract_without_parsing(tmp_path):
    project, paddle, run, target, source_bundle, build, profile = _context(
        tmp_path,
        external=True,
    )

    bundle = prepare_dependency_model_bundle(
        project_root=project,
        run_directory=run,
        paddle_root=paddle,
        target=target,
        paddle_commit=COMMIT,
        candidate_id=source_bundle.candidate_id,
        source_bundle=source_bundle,
        source_evidence_id=EVIDENCE_ID,
        build_bundle=build,
        profile=profile,
    )

    assert bundle.resolution == 'modeled'
    assert bundle.attempt_count == 0
    assert bundle.function_count == 1
    assert bundle.gap_count == 0


def test_dependency_model_translates_function_model_error(
    tmp_path,
    monkeypatch,
):
    project, paddle, run, target, source_bundle, build, profile = _context(
        tmp_path
    )
    monkeypatch.setattr(
        'paddle_phi_analyzer.modeling.dependency_model_bundle.build_function_model',
        _fail_function_model,
    )

    with pytest.raises(DependencyModelBundleError, match='函数建模失败'):
        prepare_dependency_model_bundle(
            project_root=project,
            run_directory=run,
            paddle_root=paddle,
            target=target,
            paddle_commit=COMMIT,
            candidate_id=source_bundle.candidate_id,
            source_bundle=source_bundle,
            source_evidence_id=EVIDENCE_ID,
            build_bundle=build,
            profile=profile,
        )


def test_dependency_model_rejects_modified_ast(tmp_path):
    project, paddle, run, target, source_bundle, build, profile = _context(
        tmp_path
    )
    bundle = prepare_dependency_model_bundle(
        project_root=project,
        run_directory=run,
        paddle_root=paddle,
        target=target,
        paddle_commit=COMMIT,
        candidate_id=source_bundle.candidate_id,
        source_bundle=source_bundle,
        source_evidence_id=EVIDENCE_ID,
        build_bundle=build,
        profile=profile,
    )
    (bundle.directory / 'ast-01.json').write_text('{}', encoding='utf-8')

    with pytest.raises(DependencyModelBundleError, match='AST 哈希'):
        load_dependency_model_bundle(
            project_root=project,
            directory=bundle.directory,
            paddle_root=paddle,
            target=target,
            paddle_commit=COMMIT,
            candidate_id=source_bundle.candidate_id,
            source_bundle=source_bundle,
            source_evidence_id=EVIDENCE_ID,
            build_bundle=build,
            profile=profile,
        )


def _model_call_source(
    run: Path,
    dependency_source: DependencySourceBundle,
) -> ModelCallSourceBundle:
    source_record = json.loads(
        (dependency_source.directory / 'dependency-source.json').read_text(
            encoding='utf-8'
        )
    )
    candidate_id = 'mcall-1111111111111111'
    source_record['candidate'] = {
        'candidate_id': candidate_id,
        'function': source_record['candidate']['function'],
        'parent_candidate_id': dependency_source.candidate_id,
        'parent_function': 'LoadKernel',
        'selection_reason': '该调用处理当前边界数据。',
        'sites': [],
    }
    directory = run / 'model-call-sources' / candidate_id
    _write_json(directory / 'model-call-source.json', source_record)
    _write_json(directory / 'model-call-source-manifest.json', {})
    return ModelCallSourceBundle(
        directory=directory,
        manifest=directory / 'model-call-source-manifest.json',
        manifest_sha256=_sha256(directory / 'model-call-source-manifest.json'),
        record_sha256=_sha256(directory / 'model-call-source.json'),
        candidate_id=candidate_id,
        resolution=str(source_record['resolution']),
        source_count=len(source_record['sources']),
        definition_count=sum(
            item.get('role') == 'definition'
            for item in source_record['sources']
        ),
        gap_count=len(source_record['gaps']),
    )


def test_model_call_model_reuses_function_parser_and_checks_ast(tmp_path):
    project, paddle, run, target, dependency_source, build, profile = _context(
        tmp_path
    )
    source = _model_call_source(run, dependency_source)

    first = prepare_model_call_model_bundle(
        project_root=project,
        run_directory=run,
        paddle_root=paddle,
        target=target,
        paddle_commit=COMMIT,
        candidate_id=source.candidate_id,
        source_bundle=source,
        source_evidence_id=EVIDENCE_ID,
        build_bundle=build,
        profile=profile,
    )
    second = prepare_model_call_model_bundle(
        project_root=project,
        run_directory=run,
        paddle_root=paddle,
        target=target,
        paddle_commit=COMMIT,
        candidate_id=source.candidate_id,
        source_bundle=source,
        source_evidence_id=EVIDENCE_ID,
        build_bundle=build,
        profile=profile,
    )

    assert first == second
    assert first.function_count == 2
    schema = json.loads(
        Path(
            'schemas/phi-boundary/modeling/model-call-model-manifest-v1.schema.json'
        ).read_text(encoding='utf-8')
    )
    manifest = json.loads(first.manifest.read_text(encoding='utf-8'))
    assert (
        set(manifest) == MODEL_CALL_MANIFEST_FIELDS == set(schema['required'])
    )
    assert set(manifest['record']) == MODEL_CALL_RECORD_SUMMARY_FIELDS

    (first.directory / 'ast-01.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ModelCallModelBundleError, match='AST 哈希'):
        load_model_call_model_bundle(
            project_root=project,
            directory=first.directory,
            paddle_root=paddle,
            target=target,
            paddle_commit=COMMIT,
            candidate_id=source.candidate_id,
            source_bundle=source,
            source_evidence_id=EVIDENCE_ID,
            build_bundle=build,
            profile=profile,
        )


def test_model_call_model_keeps_external_source_gap(tmp_path):
    project, paddle, run, target, dependency_source, build, profile = _context(
        tmp_path,
        external=True,
    )
    source = _model_call_source(run, dependency_source)

    bundle = prepare_model_call_model_bundle(
        project_root=project,
        run_directory=run,
        paddle_root=paddle,
        target=target,
        paddle_commit=COMMIT,
        candidate_id=source.candidate_id,
        source_bundle=source,
        source_evidence_id=EVIDENCE_ID,
        build_bundle=build,
        profile=profile,
    )

    assert bundle.resolution == 'modeled'
    assert bundle.attempt_count == 0
    assert bundle.function_count == 1
    assert bundle.gap_count == 0


def test_model_call_model_translates_function_model_error(
    tmp_path,
    monkeypatch,
):
    project, paddle, run, target, dependency_source, build, profile = _context(
        tmp_path
    )
    source = _model_call_source(run, dependency_source)
    monkeypatch.setattr(
        'paddle_phi_analyzer.modeling.model_call_model_bundle.build_function_model',
        _fail_function_model,
    )

    with pytest.raises(ModelCallModelBundleError, match='函数建模失败'):
        prepare_model_call_model_bundle(
            project_root=project,
            run_directory=run,
            paddle_root=paddle,
            target=target,
            paddle_commit=COMMIT,
            candidate_id=source.candidate_id,
            source_bundle=source,
            source_evidence_id=EVIDENCE_ID,
            build_bundle=build,
            profile=profile,
        )
