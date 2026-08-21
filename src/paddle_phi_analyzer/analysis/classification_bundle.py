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

from ..domain import AnalysisResult
from ..frontend.workspace import AnalysisTarget
from .path_bundle import PathBundle
from .rules import rule_pack_for_kernel

CLASSIFICATION_SCHEMA_VERSION = 1
CLASSIFICATION_RULE_SET = 'generic-classification-v1'
_RECORD = Path('classification.json')
_MANIFEST = Path('classification-manifest.json')
_SHA256 = re.compile(r'^[0-9a-f]{64}$')
_MANIFEST_FIELDS = {
    'schema_version',
    'run_id',
    'target_id',
    'paddle_commit',
    'rule_set',
    'path_evidence_id',
    'path_manifest_sha256',
    'path_record_sha256',
    'record',
}
_SUMMARY_FIELDS = {
    'path',
    'sha256',
    'result',
    'path_count',
    'rejected_path_count',
    'unknown_path_count',
    'finding_count',
    'gap_count',
    'gap_group_count',
}
_SOURCE_MODEL_CODES = {
    'dependency-lowering-incomplete',
    'model-call-lowering-incomplete',
    'model-call-ast-parse-failed',
    'model-call-definition-model-missing',
    'definition-not-found',
}
_FINDING_CODES = {'boundary-condition-missing-guard'}
_GAP_FAMILIES = {
    'source_model_incomplete': {
        'title': '源码模型不完整',
        'explanation': '部分 C++ 语法、定义或固定解析结果还不能形成完整函数模型。',
    },
    'call_binding_incomplete': {
        'title': '调用参数未完全对应',
        'explanation': '部分调用只恢复到实参，或仍有歧义，不能可靠对应全部函数参数。',
    },
    'boundary_requirement_unresolved': {
        'title': '关键边界限制未确认',
        'explanation': '文件范围、大小计算、shape、分配或转换等必要限制尚未证明。',
    },
    'input_requirement_unresolved': {
        'title': '入口参数限制未确认',
        'explanation': '入口没有给出足够的直接条件，依赖函数中可能仍有限制。',
    },
    'scope_not_expanded': {
        'title': '分析范围按计划停止',
        'explanation': '已记录内部调用，但当前单 Kernel 流程没有自动继续递归。',
    },
    'external_source_boundary': {
        'title': '外部实现资料不足',
        'explanation': '标准库或外部成员实现不在当前 Paddle 源码资料中。',
    },
    'path_rule_input_missing': {
        'title': '路径规则缺少输入条件',
        'explanation': '路径规则需要的条件尚未由上游边界条件工具确认。',
    },
    'other': {
        'title': '其他未确认项',
        'explanation': '该缺口尚未归入更具体的稳定类别。',
    },
}


class ClassificationBundleError(ValueError):
    pass


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(',', ':'), sort_keys=True
    ).encode()


def _stable_id(prefix: str, value: object) -> str:
    return prefix + hashlib.sha256(_canonical_json(value)).hexdigest()[:16]


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise ClassificationBundleError(
            f'无法读取分类资料文件：{path}'
        ) from error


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
        raise ClassificationBundleError(f'无法读取{label}：{path}') from error
    if not isinstance(payload, dict):
        raise ClassificationBundleError(f'{label}根节点必须是对象')
    return payload


def _required_list(
    payload: dict[str, Any], field: str, label: str
) -> list[Any]:
    value = payload.get(field)
    if not isinstance(value, list):
        raise ClassificationBundleError(f'{label}缺少数组字段 {field}')
    return value


def _gap_family(code: str) -> str:
    if code in _SOURCE_MODEL_CODES:
        return 'source_model_incomplete'
    if code == 'call-argument-binding-incomplete':
        return 'call_binding_incomplete'
    if code == 'boundary-condition-unresolved':
        return 'boundary_requirement_unresolved'
    if code == 'input-condition-unresolved':
        return 'input_requirement_unresolved'
    if code == 'model-call-nested-calls-not-reviewed':
        return 'scope_not_expanded'
    if code in {'external-source', 'external-member-source'}:
        return 'external_source_boundary'
    if code == 'path-rule-input-missing':
        return 'path_rule_input_missing'
    return 'other'


def _group_gaps(gaps: list[dict[str, Any]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for gap in gaps:
        code = gap.get('code')
        gap_id = gap.get('gap_id')
        if not isinstance(code, str) or not isinstance(gap_id, str):
            raise ClassificationBundleError('分类输入中的缺口字段无效')
        grouped.setdefault(_gap_family(code), []).append(gap)
    result = []
    for family in sorted(grouped):
        items = grouped[family]
        gap_ids = sorted(str(item['gap_id']) for item in items)
        scope_ids = sorted(
            {
                str(item['scope_id'])
                for item in items
                if isinstance(item.get('scope_id'), str)
            }
        )
        codes = sorted({str(item['code']) for item in items})
        metadata = _GAP_FAMILIES[family]
        identity = {'family': family, 'gap_ids': gap_ids}
        result.append(
            {
                'group_id': _stable_id('gap-group-', identity),
                'family': family,
                'title': metadata['title'],
                'explanation': metadata['explanation'],
                'gap_count': len(gap_ids),
                'scope_count': len(scope_ids),
                'codes': codes,
                'scope_ids': scope_ids,
                'gap_ids': gap_ids,
            }
        )
    return result


def _assess_paths(
    paths: list[dict[str, Any]], gaps_by_id: dict[str, dict[str, Any]]
) -> list[dict[str, object]]:
    assessments = []
    for path in paths:
        values = {
            'path_id': path.get('path_id'),
            'name': path.get('name'),
            'solver_result': path.get('solver_result'),
            'outcome': path.get('outcome'),
            'blocking_gap_ids': path.get('blocking_gap_ids'),
        }
        if not isinstance(values['path_id'], str) or not isinstance(
            values['name'], str
        ):
            raise ClassificationBundleError('路径缺少稳定编号或名称')
        blockers = values['blocking_gap_ids']
        if not isinstance(blockers, list) or not all(
            isinstance(item, str) for item in blockers
        ):
            raise ClassificationBundleError('路径阻塞缺口字段无效')
        if not set(blockers).issubset(gaps_by_id):
            raise ClassificationBundleError('路径引用了不存在的阻塞缺口')
        finding_blockers = [
            item
            for item in blockers
            if gaps_by_id[item].get('code') in _FINDING_CODES
        ]
        unresolved_blockers = [
            item for item in blockers if item not in finding_blockers
        ]
        solver_result = values['solver_result']
        outcome = values['outcome']
        if solver_result != 'sat':
            result = AnalysisResult.UNKNOWN
            reason = '求解器没有确认该预设路径可满足。'
        elif outcome == 'rejected':
            if blockers:
                raise ClassificationBundleError('提前拒绝路径不能保留阻塞缺口')
            result = AnalysisResult.CLEAN_REJECT
            reason = '该路径在相关读取或转换前已由入口检查拒绝。'
        elif outcome == 'unknown':
            if not blockers:
                raise ClassificationBundleError('未知路径必须引用阻塞缺口')
            if finding_blockers and not unresolved_blockers:
                result = AnalysisResult.BUG
                reason = '该路径可到达，且源码明确缺少所需的边界检查。'
            else:
                result = AnalysisResult.UNKNOWN
                reason = '该路径仍有资料缺口，不能得到完整结论。'
        else:
            raise ClassificationBundleError(f'不支持的路径结果：{outcome}')
        assessments.append(
            {
                'path_id': values['path_id'],
                'name': values['name'],
                'solver_result': solver_result,
                'source_outcome': outcome,
                'result': result.value,
                'reason': reason,
                'blocking_gap_ids': blockers,
                'finding_source_ids': finding_blockers,
                'unresolved_gap_ids': unresolved_blockers,
            }
        )
    assessments.sort(key=lambda item: str(item['path_id']))
    return assessments


def _compose_record(
    *,
    run_directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    path_bundle: PathBundle,
) -> dict[str, object]:
    try:
        rule_pack = rule_pack_for_kernel(target)
    except ValueError as error:
        raise ClassificationBundleError(str(error)) from error
    if rule_pack.classification_rule_set != CLASSIFICATION_RULE_SET:
        raise ClassificationBundleError(
            '当前分类 bundle 不支持规则包的分类器：'
            f'{rule_pack.classification_rule_set}'
        )
    path_record = path_bundle.directory / 'paths.json'
    if _sha256(path_record) != path_bundle.record_sha256:
        raise ClassificationBundleError('路径记录发生变化')
    source = _read_json(path_record, '路径记录')
    if source.get('classification') is not None:
        raise ClassificationBundleError('路径资料不应提前包含分类')
    paths = _required_list(source, 'paths', '路径记录')
    gaps = _required_list(source, 'gaps', '路径记录')
    if not all(isinstance(item, dict) for item in paths):
        raise ClassificationBundleError('路径条目无效')
    if not all(isinstance(item, dict) for item in gaps):
        raise ClassificationBundleError('缺口条目无效')
    gaps_by_id = {
        str(item['gap_id']): item
        for item in gaps
        if isinstance(item.get('gap_id'), str)
    }
    if len(gaps_by_id) != len(gaps):
        raise ClassificationBundleError('缺口编号缺失或重复')
    finding_sources = [
        item for item in gaps if item.get('code') in _FINDING_CODES
    ]
    unresolved_gaps = [
        item for item in gaps if item.get('code') not in _FINDING_CODES
    ]
    findings = [
        {
            'finding_id': _stable_id(
                'finding-',
                {
                    'source_gap_id': item.get('gap_id'),
                    'condition_id': item.get('condition_id'),
                },
            ),
            'kind': 'missing_boundary_check',
            'title': '源码缺少边界检查',
            'explanation': item.get('message'),
            'scope_id': item.get('scope_id'),
            'condition_id': item.get('condition_id'),
            'evidence_id': item.get('evidence_id'),
            'source_gap_id': item.get('gap_id'),
        }
        for item in finding_sources
    ]
    assessments = _assess_paths(paths, gaps_by_id)
    gap_groups = _group_gaps(unresolved_gaps)
    rejected = [
        str(item['path_id'])
        for item in assessments
        if item['result'] == AnalysisResult.CLEAN_REJECT.value
    ]
    unresolved = [
        str(item['path_id'])
        for item in assessments
        if item['result'] == AnalysisResult.UNKNOWN.value
    ]
    affected = [
        str(item['path_id'])
        for item in assessments
        if item['result'] == AnalysisResult.BUG.value
    ]
    if findings:
        result = AnalysisResult.BUG
        reasons = [
            f'确认 {len(findings)} 项源码缺少边界检查。',
            f'{len(affected)} 条可到达路径会受到影响。',
        ]
        if unresolved_gaps:
            reasons.append(
                f'另有 {len(unresolved_gaps)} 项资料缺口保留，不影响已确认问题。'
            )
    elif unresolved:
        result = AnalysisResult.UNKNOWN
        reasons = [
            f'{len(unresolved)} 条路径仍有未确认项，不能形成通过或问题结论。',
            f'{len(gap_groups)} 类共 {len(unresolved_gaps)} 个资料缺口仍需保留。',
        ]
    elif assessments and len(rejected) == len(assessments):
        result = AnalysisResult.CLEAN_REJECT
        reasons = ['全部可满足的预设路径都在相关操作前被入口检查拒绝。']
    else:
        result = AnalysisResult.UNKNOWN
        reasons = ['现有路径资料没有提供可以形成通过或问题结论的路径结果。']
    return {
        'schema_version': CLASSIFICATION_SCHEMA_VERSION,
        'run_id': run_directory.name,
        'target_id': target.target_id,
        'paddle_commit': paddle_commit,
        'entry': target.entry,
        'rule_set': CLASSIFICATION_RULE_SET,
        'result': result.value,
        'reasons': reasons,
        'findings': findings,
        'path_assessments': assessments,
        'rejected_path_ids': rejected,
        'unresolved_path_ids': unresolved,
        'finding_path_ids': affected,
        'gap_groups': gap_groups,
        'gaps': unresolved_gaps,
        'supported_static_gate': {
            'eligible': False,
            'reason': (
                '当前路径格式只证明入口拒绝或保留未知路径，'
                '尚未提供全部适用规则均通过的证据。'
            ),
        },
    }


@dataclass(frozen=True)
class ClassificationBundle:
    directory: Path
    manifest: Path
    manifest_sha256: str
    record_sha256: str
    result: str
    path_count: int
    rejected_path_count: int
    unknown_path_count: int
    finding_count: int
    gap_count: int
    gap_group_count: int

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'manifest_sha256': self.manifest_sha256,
            'record_sha256': self.record_sha256,
            'result': self.result,
            'path_count': self.path_count,
            'rejected_path_count': self.rejected_path_count,
            'unknown_path_count': self.unknown_path_count,
            'finding_count': self.finding_count,
            'gap_count': self.gap_count,
            'gap_group_count': self.gap_group_count,
        }


def _summary(record: dict[str, Any], record_sha256: str) -> dict[str, object]:
    assessments = _required_list(record, 'path_assessments', '分类记录')
    findings = _required_list(record, 'findings', '分类记录')
    gaps = _required_list(record, 'gaps', '分类记录')
    groups = _required_list(record, 'gap_groups', '分类记录')
    return {
        'path': _RECORD.as_posix(),
        'sha256': record_sha256,
        'result': record.get('result'),
        'path_count': len(assessments),
        'rejected_path_count': sum(
            item.get('result') == AnalysisResult.CLEAN_REJECT.value
            for item in assessments
            if isinstance(item, dict)
        ),
        'unknown_path_count': sum(
            item.get('result') == AnalysisResult.UNKNOWN.value
            for item in assessments
            if isinstance(item, dict)
        ),
        'finding_count': len(findings),
        'gap_count': len(gaps),
        'gap_group_count': len(groups),
    }


def prepare_classification_bundle(
    *,
    project_root: Path,
    run_directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    path_bundle: PathBundle,
    path_evidence_id: str,
) -> ClassificationBundle:
    try:
        rule_pack = rule_pack_for_kernel(target)
    except ValueError as error:
        raise ClassificationBundleError(str(error)) from error
    directory = run_directory / 'classification'
    arguments = {
        'project_root': project_root,
        'run_directory': run_directory,
        'target': target,
        'paddle_commit': paddle_commit,
        'path_bundle': path_bundle,
        'path_evidence_id': path_evidence_id,
    }
    if directory.exists():
        return load_classification_bundle(directory=directory, **arguments)
    record = _compose_record(
        run_directory=run_directory,
        target=target,
        paddle_commit=paddle_commit,
        path_bundle=path_bundle,
    )
    temporary = Path(
        tempfile.mkdtemp(prefix='.classification.', dir=run_directory)
    )
    try:
        record_path = temporary / _RECORD
        _write_json(record_path, record)
        manifest = {
            'schema_version': CLASSIFICATION_SCHEMA_VERSION,
            'run_id': run_directory.name,
            'target_id': target.target_id,
            'paddle_commit': paddle_commit,
            'rule_set': rule_pack.classification_rule_set,
            'path_evidence_id': path_evidence_id,
            'path_manifest_sha256': path_bundle.manifest_sha256,
            'path_record_sha256': path_bundle.record_sha256,
            'record': _summary(record, _sha256(record_path)),
        }
        _write_json(temporary / _MANIFEST, manifest)
        temporary.rename(directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return load_classification_bundle(directory=directory, **arguments)


def load_classification_bundle(
    *,
    project_root: Path,
    directory: Path,
    run_directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    path_bundle: PathBundle,
    path_evidence_id: str,
) -> ClassificationBundle:
    try:
        rule_pack = rule_pack_for_kernel(target)
    except ValueError as error:
        raise ClassificationBundleError(str(error)) from error
    manifest_path = directory / _MANIFEST
    record_path = directory / _RECORD
    manifest = _read_json(manifest_path, '分类 manifest')
    record = _read_json(record_path, '分类记录')
    if set(manifest) != _MANIFEST_FIELDS or manifest.get('schema_version') != 1:
        raise ClassificationBundleError('分类 manifest 字段或版本无效')
    expected = {
        'run_id': run_directory.name,
        'target_id': target.target_id,
        'paddle_commit': paddle_commit,
        'rule_set': rule_pack.classification_rule_set,
        'path_evidence_id': path_evidence_id,
        'path_manifest_sha256': path_bundle.manifest_sha256,
        'path_record_sha256': path_bundle.record_sha256,
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise ClassificationBundleError(f'分类 manifest 的 {field} 不一致')
    if _SHA256.fullmatch(path_evidence_id) is None:
        raise ClassificationBundleError('路径证据编号无效')
    recomposed = _compose_record(
        run_directory=run_directory,
        target=target,
        paddle_commit=paddle_commit,
        path_bundle=path_bundle,
    )
    if record != recomposed:
        raise ClassificationBundleError('分类记录与路径资料不一致')
    summary = manifest.get('record')
    if not isinstance(summary, dict) or set(summary) != _SUMMARY_FIELDS:
        raise ClassificationBundleError('分类记录摘要无效')
    actual_summary = _summary(record, _sha256(record_path))
    if summary != actual_summary:
        raise ClassificationBundleError('分类记录或摘要发生变化')
    if record.get('result') not in {
        AnalysisResult.UNKNOWN.value,
        AnalysisResult.CLEAN_REJECT.value,
        AnalysisResult.BUG.value,
    }:
        raise ClassificationBundleError('当前分类规则产生了不允许的结果')
    return ClassificationBundle(
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        record_sha256=str(actual_summary['sha256']),
        result=str(actual_summary['result']),
        path_count=int(actual_summary['path_count']),
        rejected_path_count=int(actual_summary['rejected_path_count']),
        unknown_path_count=int(actual_summary['unknown_path_count']),
        finding_count=int(actual_summary['finding_count']),
        gap_count=int(actual_summary['gap_count']),
        gap_group_count=int(actual_summary['gap_group_count']),
    )
