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
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..analysis.classification_bundle import ClassificationBundle
from ..frontend.workspace import AnalysisTarget
from .generic_artifact_report import GenericArtifactReportBundle

REPORT_SCHEMA_VERSION = 1
REPORT_FORMAT = 'phi-kernel-report-v1'
_RECORD = Path('report.json')
_MARKDOWN = Path('report.md')
_MANIFEST = Path('report-manifest.json')
_SHA256 = re.compile(r'^[0-9a-f]{64}$')


class ReportBundleError(ValueError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f'.{path.name}.'
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    _atomic_text(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
    )


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError as error:
        raise ReportBundleError(f'{label}不存在：{path}') from error
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ReportBundleError(f'{label}无法读取：{path}') from error
    if not isinstance(payload, dict):
        raise ReportBundleError(f'{label}必须是 JSON 对象')
    return payload


def _project_path(project_root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError as error:
        raise ReportBundleError(f'报告路径不在项目内：{path}') from error


def _required_list(payload: dict[str, Any], field: str) -> list[Any]:
    value = payload.get(field)
    if not isinstance(value, list):
        raise ReportBundleError(f'分类记录缺少数组字段 {field}')
    return value


def _result_text(result: str) -> str:
    return {
        'bug': '发现问题',
        'unknown': '资料不足，暂时无法判断',
        'clean_reject': '相关输入会提前拒绝',
        'supported_static': '在当前规则内通过',
    }.get(result, result)


def _report_record(
    *,
    run_directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    classification: ClassificationBundle,
    classification_evidence_id: str,
    generic_report: GenericArtifactReportBundle | None = None,
) -> dict[str, object]:
    source = _read_json(
        classification.directory / 'classification.json', '分类记录'
    )
    identity = {
        'run_id': run_directory.name,
        'target_id': target.target_id,
        'paddle_commit': paddle_commit,
        'entry': target.entry,
    }
    for field, expected in identity.items():
        if source.get(field) != expected:
            raise ReportBundleError(f'分类记录的 {field} 与报告目标不一致')
    result = source.get('result')
    if result not in {'bug', 'unknown', 'clean_reject', 'supported_static'}:
        raise ReportBundleError('分类记录包含未知结果')
    findings = _required_list(source, 'findings')
    assessments = _required_list(source, 'path_assessments')
    gaps = _required_list(source, 'gaps')
    reasons = _required_list(source, 'reasons')
    rejected = [
        item
        for item in assessments
        if isinstance(item, dict) and item.get('result') == 'clean_reject'
    ]
    affected = [
        item
        for item in assessments
        if isinstance(item, dict) and item.get('result') == 'bug'
    ]
    evidence_ids = sorted(
        {
            classification_evidence_id,
            *(
                str(item['evidence_id'])
                for item in findings
                if isinstance(item, dict)
                and isinstance(item.get('evidence_id'), str)
            ),
        }
    )
    report = {
        'schema_version': REPORT_SCHEMA_VERSION,
        'report_format': REPORT_FORMAT,
        'run_id': run_directory.name,
        'target': {
            'target_id': target.target_id,
            'kernel_name': target.kernel_name,
            'backend': target.backend,
            'layout': target.layout,
            'dtype': target.dtype,
            'entry': target.entry,
            'source': target.source.as_posix(),
        },
        'paddle_commit': paddle_commit,
        'result': result,
        'result_text': _result_text(result),
        'reasons': reasons,
        'summary': {
            'path_count': len(assessments),
            'rejected_path_count': len(rejected),
            'affected_path_count': len(affected),
            'unknown_path_count': sum(
                1
                for item in assessments
                if isinstance(item, dict) and item.get('result') == 'unknown'
            ),
            'finding_count': len(findings),
            'gap_count': len(gaps),
        },
        'findings': findings,
        'rejected_paths': rejected,
        'affected_paths': affected,
        'remaining_gaps': gaps,
        'limits': [
            '这是静态分析结果，没有编译、运行或触发 GPU Kernel。',
            '结论只适用于报告中的 Paddle commit、Kernel 和工具规则。',
            str(source.get('supported_static_gate', {}).get('reason', '')),
        ],
        'evidence': {
            'classification_evidence_id': classification_evidence_id,
            'classification_manifest_sha256': classification.manifest_sha256,
            'classification_record_sha256': classification.record_sha256,
            'referenced_evidence_ids': evidence_ids,
        },
    }
    if generic_report is not None:
        generic = _read_json(generic_report.report_json, '通用报告 JSON')
        report['generic_analysis'] = {
            'report_id': generic_report.report_id,
            'result': generic.get('result'),
            'scope': generic.get('scope'),
            'summary': generic.get('summary'),
            'paths': generic.get('paths'),
            'obligations': generic.get('obligations'),
            'blockers': generic.get('blockers'),
            'artifacts': generic.get('artifacts'),
        }
    return report


def _markdown(record: dict[str, object]) -> str:
    target = record['target']
    summary = record['summary']
    evidence = record['evidence']
    assert isinstance(target, dict)
    assert isinstance(summary, dict)
    assert isinstance(evidence, dict)
    lines = [
        '# PHI Kernel 分析报告',
        '',
        f'**结论：{record["result_text"]}**',
        '',
        '## 分析对象',
        '',
        f'- Kernel：`{target["kernel_name"]}`',
        f'- 实现：`{target["entry"]}`',
        f'- 设备 / 布局 / 类型：`{target["backend"]}` / `{target["layout"]}` / `{target["dtype"]}`',
        f'- 源码：`{target["source"]}`',
        f'- Paddle commit：`{record["paddle_commit"]}`',
        f'- 运行号：`{record["run_id"]}`',
        '',
        '## 结果概览',
        '',
        f'- 共检查 {summary["path_count"]} 条主要路径。',
        f'- {summary["rejected_path_count"]} 条路径会在危险操作前拒绝输入。',
        f'- {summary["affected_path_count"]} 条路径会到达已确认的问题。',
        f'- 确认 {summary["finding_count"]} 项问题，剩余 {summary["gap_count"]} 项资料缺口。',
        '',
    ]
    findings = record['findings']
    assert isinstance(findings, list)
    if findings:
        lines.extend(['## 确认的问题', ''])
        for index, item in enumerate(findings, start=1):
            assert isinstance(item, dict)
            lines.extend(
                [
                    f'### {index}. {item["title"]}',
                    '',
                    str(item['explanation']),
                    '',
                    f'- 条件编号：`{item["condition_id"]}`',
                    f'- 证据编号：`{item["evidence_id"]}`',
                    '',
                ]
            )
    rejected = record['rejected_paths']
    assert isinstance(rejected, list)
    if rejected:
        lines.extend(['## 提前拒绝的路径', ''])
        for item in rejected:
            assert isinstance(item, dict)
            lines.append(f'- `{item["path_id"]}`：{item["reason"]}')
        lines.append('')
    gaps = record['remaining_gaps']
    assert isinstance(gaps, list)
    lines.extend(['## 仍有限制', ''])
    for item in record['limits']:
        if item:
            lines.append(f'- {item}')
    lines.extend(
        [
            '',
            '## 证据',
            '',
            f'- 分类证据：`{evidence["classification_evidence_id"]}`',
            f'- 分类记录哈希：`{evidence["classification_record_sha256"]}`',
            f'- 未确认资料：{len(gaps)} 项',
            '',
        ]
    )
    generic = record.get('generic_analysis')
    if isinstance(generic, dict):
        generic_summary = generic.get('summary')
        if isinstance(generic_summary, dict):
            lines.extend(
                [
                    '',
                    '## 通用证明资料',
                    '',
                    f'- 通用结果：`{generic.get("result")}`',
                    f'- 证明范围：`{generic.get("scope")}`',
                    f'- 契约：{generic_summary.get("contract_count", 0)}，路径：{generic_summary.get("path_count", 0)}',
                    f'- Proof obligations：{generic_summary.get("obligation_count", 0)}，blockers：{generic_summary.get("blocker_count", 0)}',
                ]
            )
        paths = generic.get('paths')
        if isinstance(paths, list):
            lines.extend(
                [
                    '',
                    '### 通用路径',
                    '',
                    '| Path | Solver | Safety | Blockers |',
                    '| --- | --- | --- | --- |',
                ]
            )
            for path in paths:
                if isinstance(path, dict):
                    blocker_ids = path.get('blocker_ids')
                    lines.append(
                        f'| `{path.get("path_id")}` | `{path.get("solver_result")}` | '
                        f'`{path.get("safety")}` | '
                        f'{len(blocker_ids) if isinstance(blocker_ids, list) else 0} |'
                    )
        obligations = generic.get('obligations')
        if isinstance(obligations, list):
            lines.extend(['', '### Proof obligations', ''])
            for obligation in obligations:
                if isinstance(obligation, dict):
                    lines.append(
                        f'- `{obligation.get("id")}`: `{obligation.get("status")}` - '
                        f'{obligation.get("reason")}'
                    )
        blockers = generic.get('blockers')
        if isinstance(blockers, list):
            lines.extend(['', '### 通用证明阻塞项', ''])
            if blockers:
                for blocker in blockers:
                    if isinstance(blocker, dict):
                        lines.append(
                            f'- `{blocker.get("code")}`：{blocker.get("message")}'
                        )
            else:
                lines.append('- None')
    return '\n'.join(lines)


@dataclass(frozen=True)
class ReportBundle:
    directory: Path
    manifest: Path
    manifest_sha256: str
    record_sha256: str
    markdown_sha256: str
    result: str
    path_count: int
    rejected_path_count: int
    affected_path_count: int
    unknown_path_count: int
    finding_count: int
    gap_count: int
    generic_report: GenericArtifactReportBundle | None = None

    def to_dict(self, project_root: Path) -> dict[str, object]:
        result = {
            'directory': _project_path(project_root, self.directory),
            'manifest': _project_path(project_root, self.manifest),
            'manifest_sha256': self.manifest_sha256,
            'record_sha256': self.record_sha256,
            'markdown_sha256': self.markdown_sha256,
            'result': self.result,
            'path_count': self.path_count,
            'rejected_path_count': self.rejected_path_count,
            'affected_path_count': self.affected_path_count,
            'unknown_path_count': self.unknown_path_count,
            'finding_count': self.finding_count,
            'gap_count': self.gap_count,
        }
        if self.generic_report is not None:
            result['generic_report'] = self.generic_report.to_dict(project_root)
        return result


def _load_summary(record: dict[str, Any]) -> dict[str, int | str]:
    summary = record.get('summary')
    if not isinstance(summary, dict):
        raise ReportBundleError('报告缺少 summary')
    result = record.get('result')
    if not isinstance(result, str):
        raise ReportBundleError('报告缺少 result')
    fields = (
        'path_count',
        'rejected_path_count',
        'affected_path_count',
        'unknown_path_count',
        'finding_count',
        'gap_count',
    )
    values: dict[str, int | str] = {'result': result}
    for field in fields:
        value = summary.get(field)
        if not isinstance(value, int) or value < 0:
            raise ReportBundleError(f'报告 summary.{field} 无效')
        values[field] = value
    return values


def prepare_report_bundle(
    *,
    project_root: Path,
    run_directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    classification: ClassificationBundle,
    classification_evidence_id: str,
    generic_report: GenericArtifactReportBundle | None = None,
) -> ReportBundle:
    directory = run_directory / 'report'
    arguments = {
        'run_directory': run_directory,
        'target': target,
        'paddle_commit': paddle_commit,
        'classification': classification,
        'classification_evidence_id': classification_evidence_id,
        'generic_report': generic_report,
    }
    if directory.exists():
        return load_report_bundle(
            project_root=project_root, directory=directory, **arguments
        )
    directory.mkdir(parents=True)
    record = _report_record(**arguments)
    record_path = directory / _RECORD
    markdown_path = directory / _MARKDOWN
    _atomic_json(record_path, record)
    _atomic_text(markdown_path, _markdown(record))
    manifest = {
        'schema_version': REPORT_SCHEMA_VERSION,
        'report_format': REPORT_FORMAT,
        'run_id': run_directory.name,
        'target_id': target.target_id,
        'paddle_commit': paddle_commit,
        'classification_evidence_id': classification_evidence_id,
        'classification_manifest_sha256': classification.manifest_sha256,
        'classification_record_sha256': classification.record_sha256,
        'record': {'path': _RECORD.as_posix(), 'sha256': _sha256(record_path)},
        'markdown': {
            'path': _MARKDOWN.as_posix(),
            'sha256': _sha256(markdown_path),
        },
    }
    _atomic_json(directory / _MANIFEST, manifest)
    return load_report_bundle(
        project_root=project_root, directory=directory, **arguments
    )


def load_report_bundle(
    *,
    project_root: Path,
    directory: Path,
    run_directory: Path,
    target: AnalysisTarget,
    paddle_commit: str,
    classification: ClassificationBundle,
    classification_evidence_id: str,
    generic_report: GenericArtifactReportBundle | None = None,
) -> ReportBundle:
    manifest_path = directory / _MANIFEST
    manifest = _read_json(manifest_path, '报告清单')
    expected = {
        'schema_version': REPORT_SCHEMA_VERSION,
        'report_format': REPORT_FORMAT,
        'run_id': run_directory.name,
        'target_id': target.target_id,
        'paddle_commit': paddle_commit,
        'classification_evidence_id': classification_evidence_id,
        'classification_manifest_sha256': classification.manifest_sha256,
        'classification_record_sha256': classification.record_sha256,
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise ReportBundleError(f'报告清单的 {field} 不一致')
    files: dict[str, tuple[Path, str]] = {}
    for field, expected_path in (
        ('record', _RECORD),
        ('markdown', _MARKDOWN),
    ):
        item = manifest.get(field)
        if not isinstance(item, dict):
            raise ReportBundleError(f'报告清单缺少 {field}')
        if item.get('path') != expected_path.as_posix():
            raise ReportBundleError(f'报告清单的 {field}.path 不一致')
        digest = item.get('sha256')
        if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
            raise ReportBundleError(f'报告清单的 {field}.sha256 无效')
        path = directory / expected_path
        if _sha256(path) != digest:
            raise ReportBundleError(f'报告文件 {expected_path} 与清单不一致')
        files[field] = (path, digest)
    record = _read_json(files['record'][0], '报告记录')
    rebuilt = _report_record(
        run_directory=run_directory,
        target=target,
        paddle_commit=paddle_commit,
        classification=classification,
        classification_evidence_id=classification_evidence_id,
        generic_report=generic_report,
    )
    if record != rebuilt:
        raise ReportBundleError('报告内容与分类资料不一致')
    markdown = files['markdown'][0].read_text(encoding='utf-8')
    if markdown != _markdown(record):
        raise ReportBundleError('通俗报告与 JSON 报告不一致')
    values = _load_summary(record)
    return ReportBundle(
        directory=directory,
        manifest=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        record_sha256=files['record'][1],
        markdown_sha256=files['markdown'][1],
        generic_report=generic_report,
        **values,
    )
