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

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..frontend.build_bundle import BuildBundle
from ..frontend.profile import HeaderProfile
from ..frontend.workspace import AnalysisTarget
from .function_model import (
    FunctionModelContext,
    FunctionModelError,
    FunctionModelProfile,
    build_function_model,
)
from .model_call_source_bundle import ModelCallSourceBundle

MODEL_CALL_MODEL_SCHEMA_VERSION = 1
_RECORD = Path('model-call-model.json')
_MANIFEST = Path('model-call-model-manifest.json')
_CANDIDATE_ID = re.compile(r'^mcall-[0-9a-f]{16}$')
_MODEL_ID = re.compile(r'^model-[0-9a-f]{16}$')
_MANIFEST_FIELDS = {
    'schema_version',
    'run_id',
    'target_id',
    'paddle_commit',
    'candidate_id',
    'source_evidence_id',
    'source_manifest_sha256',
    'build_manifest_sha256',
    'profile',
    'record',
}
_RECORD_SUMMARY_FIELDS = {
    'path',
    'sha256',
    'resolution',
    'attempt_count',
    'function_count',
    'new_candidate_count',
    'gap_count',
}


class ModelCallModelBundleError(ValueError):
    pass


def _function_model_profile(profile: HeaderProfile) -> FunctionModelProfile:
    return FunctionModelProfile(
        profile_id=profile.profile_id,
        fingerprint=profile.fingerprint,
        clang=profile.clang,
        clang_version=profile.clang_version,
        cuda_version=profile.cuda_version,
        cuda_root=profile.cuda_root,
        include_dirs=profile.include_dirs,
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload: Any = json.loads(path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        json.JSONDecodeError,
        OSError,
        UnicodeError,
    ) as error:
        raise ModelCallModelBundleError(f'无法读取{label}：{path}') from error
    if not isinstance(payload, dict):
        raise ModelCallModelBundleError(f'{label}根节点必须是对象')
    return payload


def completed_model_call_model_ids(directory: Path) -> tuple[str, ...]:
    if not directory.is_dir():
        return ()
    return tuple(
        sorted(
            item.name
            for item in directory.iterdir()
            if item.is_dir()
            and _CANDIDATE_ID.fullmatch(item.name)
            and (item / _MANIFEST).is_file()
        )
    )


def _source_record(bundle: ModelCallSourceBundle) -> dict[str, Any]:
    return _read_json(
        bundle.directory / 'model-call-source.json', '模型调用源码'
    )


def _prepare_record(
    *,
    project_root: Path,
    run_directory: Path,
    output_directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    candidate_id: str,
    source_bundle: ModelCallSourceBundle,
    source_evidence_id: str,
    build_bundle: BuildBundle,
    profile: HeaderProfile,
) -> dict[str, object]:
    source_record = _source_record(source_bundle)
    candidate = source_record.get('candidate')
    if (
        not isinstance(candidate, dict)
        or candidate.get('candidate_id') != candidate_id
    ):
        raise ModelCallModelBundleError('模型调用源码缺少正确的候选身份')
    function = candidate.get('function')
    if not isinstance(function, str) or not function:
        raise ModelCallModelBundleError('模型调用源码缺少函数名')
    try:
        details = build_function_model(
            FunctionModelContext(
                output_directory=output_directory,
                paddle_root=paddle_root,
                entry_source=target.source,
                build_directory=build_bundle.directory,
                source_record=source_record,
                candidate_id=candidate_id,
                function=function,
                profile=_function_model_profile(profile),
                gap_prefix='model-call',
                nested_reason='该调用位于已选模型调用的函数体内，尚未决定是否继续。',
            )
        )
    except FunctionModelError as error:
        raise ModelCallModelBundleError(str(error)) from error
    return {
        'schema_version': MODEL_CALL_MODEL_SCHEMA_VERSION,
        'run_id': run_directory.name,
        'target_id': target.target_id,
        'paddle_commit': paddle_commit,
        'candidate': candidate,
        'source_evidence': {
            'evidence_id': source_evidence_id,
            'directory': source_bundle.directory.relative_to(
                project_root
            ).as_posix(),
            'manifest_sha256': source_bundle.manifest_sha256,
            'record_sha256': source_bundle.record_sha256,
        },
        **details,
    }


@dataclass(frozen=True)
class ModelCallModelBundle:
    directory: Path
    manifest: Path
    manifest_sha256: str
    record_sha256: str
    candidate_id: str
    source_evidence_id: str
    resolution: str
    attempt_count: int
    function_count: int
    new_candidate_count: int
    gap_count: int

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'record_sha256': self.record_sha256,
            'candidate_id': self.candidate_id,
            'source_evidence_id': self.source_evidence_id,
            'resolution': self.resolution,
            'attempt_count': self.attempt_count,
            'function_count': self.function_count,
            'new_candidate_count': self.new_candidate_count,
            'gap_count': self.gap_count,
        }


def prepare_model_call_model_bundle(
    *,
    project_root: Path,
    run_directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    candidate_id: str,
    source_bundle: ModelCallSourceBundle,
    source_evidence_id: str,
    build_bundle: BuildBundle,
    profile: HeaderProfile,
) -> ModelCallModelBundle:
    if source_bundle.candidate_id != candidate_id:
        raise ModelCallModelBundleError('模型调用模型与源码候选编号不一致')
    directory = run_directory / 'model-call-models' / candidate_id
    if directory.exists():
        return load_model_call_model_bundle(
            project_root=project_root,
            directory=directory,
            paddle_root=paddle_root,
            target=target,
            paddle_commit=paddle_commit,
            candidate_id=candidate_id,
            source_bundle=source_bundle,
            source_evidence_id=source_evidence_id,
            build_bundle=build_bundle,
            profile=profile,
        )
    temporary = Path(
        tempfile.mkdtemp(prefix='.model-call-model.', dir=run_directory)
    )
    try:
        record = _prepare_record(
            project_root=project_root,
            run_directory=run_directory,
            output_directory=temporary,
            paddle_root=paddle_root,
            target=target,
            paddle_commit=paddle_commit,
            candidate_id=candidate_id,
            source_bundle=source_bundle,
            source_evidence_id=source_evidence_id,
            build_bundle=build_bundle,
            profile=profile,
        )
        shutil.rmtree(temporary / 'cache', ignore_errors=True)
        record_path = temporary / _RECORD
        _write_json(record_path, record)
        functions = record['functions']
        nested = record['new_dependency_candidates']
        gaps = record['gaps']
        parse = record['parse']
        assert isinstance(functions, list)
        assert isinstance(nested, list)
        assert isinstance(gaps, list)
        assert isinstance(parse, dict)
        attempts = parse['attempts']
        assert isinstance(attempts, list)
        manifest = {
            'schema_version': MODEL_CALL_MODEL_SCHEMA_VERSION,
            'run_id': run_directory.name,
            'target_id': target.target_id,
            'paddle_commit': paddle_commit,
            'candidate_id': candidate_id,
            'source_evidence_id': source_evidence_id,
            'source_manifest_sha256': source_bundle.manifest_sha256,
            'build_manifest_sha256': build_bundle.manifest_sha256,
            'profile': {
                'id': profile.profile_id,
                'fingerprint': profile.fingerprint,
            },
            'record': {
                'path': _RECORD.as_posix(),
                'sha256': _sha256(record_path),
                'resolution': record['resolution'],
                'attempt_count': len(attempts),
                'function_count': len(functions),
                'new_candidate_count': len(nested),
                'gap_count': len(gaps),
            },
        }
        _write_json(temporary / _MANIFEST, manifest)
        directory.parent.mkdir(parents=True, exist_ok=True)
        temporary.rename(directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return load_model_call_model_bundle(
        project_root=project_root,
        directory=directory,
        paddle_root=paddle_root,
        target=target,
        paddle_commit=paddle_commit,
        candidate_id=candidate_id,
        source_bundle=source_bundle,
        source_evidence_id=source_evidence_id,
        build_bundle=build_bundle,
        profile=profile,
    )


def load_model_call_model_bundle(
    *,
    project_root: Path,
    directory: Path,
    paddle_root: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    candidate_id: str,
    source_bundle: ModelCallSourceBundle,
    source_evidence_id: str,
    build_bundle: BuildBundle,
    profile: HeaderProfile,
) -> ModelCallModelBundle:
    del paddle_root
    manifest_path = directory / _MANIFEST
    record_path = directory / _RECORD
    manifest = _read_json(manifest_path, '模型调用模型 manifest')
    record = _read_json(record_path, '模型调用模型记录')
    if set(manifest) != _MANIFEST_FIELDS or manifest.get('schema_version') != 1:
        raise ModelCallModelBundleError('模型调用模型 manifest 字段或版本无效')
    expected = (
        ('run_id', directory.parent.parent.name),
        ('target_id', target.target_id),
        ('paddle_commit', paddle_commit),
        ('candidate_id', candidate_id),
        ('source_evidence_id', source_evidence_id),
        ('source_manifest_sha256', source_bundle.manifest_sha256),
        ('build_manifest_sha256', build_bundle.manifest_sha256),
    )
    for field, value in expected:
        if manifest.get(field) != value:
            raise ModelCallModelBundleError(
                f'模型调用模型 manifest 的 {field} 不一致'
            )
    if manifest.get('profile') != {
        'id': profile.profile_id,
        'fingerprint': profile.fingerprint,
    }:
        raise ModelCallModelBundleError('模型调用模型使用的固定 profile 不一致')
    summary = manifest.get('record')
    if not isinstance(summary, dict) or set(summary) != _RECORD_SUMMARY_FIELDS:
        raise ModelCallModelBundleError('模型调用模型记录摘要无效')
    if summary.get('path') != _RECORD.as_posix():
        raise ModelCallModelBundleError('模型调用模型记录路径无效')
    if not record_path.is_file() or _sha256(record_path) != summary.get(
        'sha256'
    ):
        raise ModelCallModelBundleError('模型调用模型记录缺失或发生变化')
    identity = (
        ('schema_version', MODEL_CALL_MODEL_SCHEMA_VERSION),
        ('run_id', directory.parent.parent.name),
        ('target_id', target.target_id),
        ('paddle_commit', paddle_commit),
    )
    for field, value in identity:
        if record.get(field) != value:
            raise ModelCallModelBundleError(f'模型调用模型的 {field} 不一致')
    candidate = record.get('candidate')
    if (
        not isinstance(candidate, dict)
        or candidate.get('candidate_id') != candidate_id
    ):
        raise ModelCallModelBundleError('模型调用模型的候选身份不一致')
    source_evidence = record.get('source_evidence')
    if not isinstance(source_evidence, dict) or source_evidence != {
        'evidence_id': source_evidence_id,
        'directory': source_bundle.directory.relative_to(
            project_root
        ).as_posix(),
        'manifest_sha256': source_bundle.manifest_sha256,
        'record_sha256': source_bundle.record_sha256,
    }:
        raise ModelCallModelBundleError('模型调用模型绑定的源码证据不一致')
    parse = record.get('parse')
    functions = record.get('functions')
    nested = record.get('new_dependency_candidates')
    gaps = record.get('gaps')
    if not isinstance(parse, dict) or not isinstance(
        parse.get('attempts'), list
    ):
        raise ModelCallModelBundleError('模型调用模型 parse 记录无效')
    if (
        not isinstance(functions, list)
        or not isinstance(nested, list)
        or not isinstance(gaps, list)
    ):
        raise ModelCallModelBundleError('模型调用模型数组字段无效')
    counts = {
        'attempt_count': len(parse['attempts']),
        'function_count': len(functions),
        'new_candidate_count': len(nested),
        'gap_count': len(gaps),
    }
    for field, value in counts.items():
        if summary.get(field) != value:
            raise ModelCallModelBundleError(
                f'模型调用模型摘要的 {field} 不一致'
            )
    for model in functions:
        if (
            not isinstance(model, dict)
            or _MODEL_ID.fullmatch(str(model.get('model_id'))) is None
        ):
            raise ModelCallModelBundleError('模型调用函数编号无效')
    for attempt in parse['attempts']:
        if not isinstance(attempt, dict):
            raise ModelCallModelBundleError('模型调用解析尝试无效')
        for field in ('command', 'diagnostics'):
            item = attempt.get(field)
            if not isinstance(item, dict):
                raise ModelCallModelBundleError(f'模型调用解析缺少 {field}')
            if _sha256(directory / str(item.get('path'))) != item.get('sha256'):
                raise ModelCallModelBundleError(
                    f'模型调用解析的 {field} 哈希不一致'
                )
        ast = attempt.get('ast')
        if ast is not None:
            if not isinstance(ast, dict):
                raise ModelCallModelBundleError('模型调用 AST 记录无效')
            if _sha256(directory / str(ast.get('path'))) != ast.get('sha256'):
                raise ModelCallModelBundleError('模型调用 AST 哈希不一致')
    resolution = summary.get('resolution')
    if resolution not in {'modeled', 'modeled_with_gaps', 'gap_recorded'}:
        raise ModelCallModelBundleError('模型调用模型结果无效')
    try:
        directory.relative_to(project_root)
    except ValueError as error:
        raise ModelCallModelBundleError('模型调用模型目录不在项目内') from error
    return ModelCallModelBundle(
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        record_sha256=_sha256(record_path),
        candidate_id=candidate_id,
        source_evidence_id=source_evidence_id,
        resolution=resolution,
        **counts,
    )
