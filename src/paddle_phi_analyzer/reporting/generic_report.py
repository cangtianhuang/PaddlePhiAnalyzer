"""Persistent JSON and Markdown reports for generic file analysis."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..analysis.generic_bundle import compose_generic_analysis
from ..frontend.file_inventory import FileInventory

GENERIC_REPORT_SCHEMA_VERSION = 1


class GenericReportError(ValueError):
    pass


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(',', ':'), sort_keys=True
    ).encode('utf-8')


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (
        FileNotFoundError,
        OSError,
        UnicodeError,
        json.JSONDecodeError,
    ) as error:
        raise GenericReportError(f'无法读取通用分析报告：{path}') from error
    if not isinstance(value, dict):
        raise GenericReportError(f'通用分析报告必须是对象：{path}')
    return value


def _markdown(record: dict[str, object], inspection_id: str) -> str:
    target = record['target']
    summary = record['summary']
    coverage = record['coverage']
    assert isinstance(target, dict)
    assert isinstance(summary, dict)
    assert isinstance(coverage, dict)
    lines = [
        '# 通用文件分析报告',
        '',
        f'**结论：{record["result_text"]}**',
        '',
        '## 目标',
        '',
        f'- 编号：`{target["target_id"]}`',
        f'- 类型：`{target["kind"]}`',
        f'- 路径：`{target["path"]}`',
        f'- 规则：`{record["rule_set"]}`',
        f'- 检查号：`{inspection_id}`',
        '',
        '## 覆盖',
        '',
        f'- 文件：{summary["file_count"]}',
        f'- 已处理：{coverage["covered_file_count"]}',
        f'- 不支持：{coverage["unsupported_file_count"]}',
        f'- 解析错误：{coverage["error_file_count"]}',
        f'- 诊断：{summary["diagnostic_count"]}',
        f'- 缺口：{summary["gap_count"]}',
        '',
        '## 语言',
        '',
    ]
    language_counts = summary['language_counts']
    assert isinstance(language_counts, dict)
    lines.extend(
        f'- `{language}`：{count}'
        for language, count in sorted(language_counts.items())
    )
    lines.extend(
        [
            '',
            '## 语义前端',
            '',
        ]
    )
    semantic = record.get('semantic')
    if isinstance(semantic, dict):
        coverage = semantic.get('coverage')
        status = (
            coverage.get('complete') if isinstance(coverage, dict) else False
        )
        lines.append(
            f'- normalized Clang AST：`{"complete" if status else "partial"}`'
        )
        lines.append(f'- 语义缺口：{len(semantic.get("gaps", []))}')
        kernel_model = semantic.get('kernel_model')
        if isinstance(kernel_model, dict):
            model_summary = kernel_model.get('summary')
            if isinstance(model_summary, dict):
                lines.append(
                    '- Kernel 模型：'
                    f'{model_summary.get("dependency_count", 0)} 个依赖，'
                    f'{model_summary.get("condition_count", 0)} 个条件，'
                    f'{model_summary.get("launch_count", 0)} 个 launch'
                )
            else:
                lines.append('- Kernel 模型：已生成')
        else:
            lines.append('- Kernel 模型：未生成')
    else:
        lines.append('- normalized Clang AST：未提供')
    lines.extend(
        [
            '',
            '## 限制',
            '',
            f'- {record["supported_static_gate"]["reason"]}',
            (
                '- 这是入口局部的通用静态证明，没有编译、链接或运行目标代码。'
                if record.get('result') == 'supported_static'
                else '- 这是静态分析，没有编译、链接或运行目标代码。'
            ),
            '',
        ]
    )
    return '\n'.join(lines)


@dataclass(frozen=True)
class GenericReportBundle:
    inspection_id: str
    directory: Path
    manifest: Path
    inventory_sha256: str
    analysis_sha256: str
    report_sha256: str
    markdown_sha256: str
    semantic_sha256: str | None
    result: str
    file_count: int
    gap_count: int

    def to_dict(self, project_root: Path) -> dict[str, object]:
        return {
            'inspection_id': self.inspection_id,
            'directory': self.directory.relative_to(project_root).as_posix(),
            'manifest': self.manifest.relative_to(project_root).as_posix(),
            'inventory_sha256': self.inventory_sha256,
            'analysis_sha256': self.analysis_sha256,
            'report_sha256': self.report_sha256,
            'markdown_sha256': self.markdown_sha256,
            'semantic_sha256': self.semantic_sha256,
            'result': self.result,
            'file_count': self.file_count,
            'gap_count': self.gap_count,
        }


def _inspection_id(record: dict[str, object]) -> str:
    target = record['target']
    assert isinstance(target, dict)
    suffix = hashlib.sha256(_canonical_json(record)).hexdigest()[:16]
    return f'{target["target_id"]}-{suffix}'


def _load_bundle(directory: Path) -> GenericReportBundle:
    manifest_path = directory / 'manifest.json'
    manifest = _read_json(manifest_path)
    if manifest.get('schema_version') != GENERIC_REPORT_SCHEMA_VERSION:
        raise GenericReportError('通用分析 manifest 版本无效')
    if manifest.get('inspection_id') != directory.name:
        raise GenericReportError('通用分析 inspection_id 不一致')
    expected_files = {
        'inventory': directory / 'inventory.json',
        'analysis': directory / 'analysis.json',
        'report': directory / 'report.json',
        'markdown': directory / 'report.md',
    }
    files = manifest.get('files')
    if not isinstance(files, dict):
        raise GenericReportError('通用分析 manifest 缺少 files')
    for name, path in expected_files.items():
        record = files.get(name)
        try:
            actual_sha256 = _sha256(path)
        except OSError as error:
            raise GenericReportError(f'通用分析文件无法读取：{name}') from error
        if (
            not isinstance(record, dict)
            or record.get('path') != path.name
            or record.get('sha256') != actual_sha256
        ):
            raise GenericReportError(f'通用分析文件哈希不一致：{name}')
    inventory = _read_json(expected_files['inventory'])
    analysis = _read_json(expected_files['analysis'])
    semantic_sha256: str | None = None
    semantic_record = analysis.get('semantic')
    if semantic_record is not None:
        semantic_path = directory / 'semantic.json'
        semantic_file = files.get('semantic')
        try:
            actual_semantic_sha256 = _sha256(semantic_path)
        except OSError as error:
            raise GenericReportError('通用分析缺少 semantic.json') from error
        if (
            not isinstance(semantic_file, dict)
            or semantic_file.get('path') != semantic_path.name
            or semantic_file.get('sha256') != actual_semantic_sha256
        ):
            raise GenericReportError('通用分析 semantic 文件哈希不一致')
        semantic_payload = _read_json(semantic_path)
        if semantic_payload != semantic_record:
            raise GenericReportError('semantic.json 与分析记录不一致')
        semantic_sha256 = str(actual_semantic_sha256)
        if (
            analysis.get('semantic_sha256')
            != hashlib.sha256(_canonical_json(semantic_payload)).hexdigest()
        ):
            raise GenericReportError('通用分析引用的 semantic 哈希不一致')
    if _inspection_id(analysis) != directory.name:
        raise GenericReportError('通用分析内容与 inspection_id 不一致')
    if (
        analysis.get('inventory_sha256')
        != hashlib.sha256(_canonical_json(inventory)).hexdigest()
    ):
        raise GenericReportError('通用分析引用的 inventory 哈希不一致')
    report = _read_json(expected_files['report'])
    expected_report = {
        'schema_version': GENERIC_REPORT_SCHEMA_VERSION,
        'report_format': 'generic-file-report-v1',
        'inspection_id': directory.name,
        **analysis,
    }
    if report != expected_report:
        raise GenericReportError('通用 JSON 报告与分析记录不一致')
    try:
        markdown = expected_files['markdown'].read_text(encoding='utf-8')
    except (OSError, UnicodeError) as error:
        raise GenericReportError('通用 Markdown 报告无法读取') from error
    if markdown != _markdown(report, directory.name):
        raise GenericReportError('通用 Markdown 报告与分析记录不一致')
    target = analysis.get('target')
    if not isinstance(target, dict) or manifest.get('target_id') != target.get(
        'target_id'
    ):
        raise GenericReportError('通用分析 manifest 目标不一致')
    summary = analysis.get('summary')
    if not isinstance(summary, dict):
        raise GenericReportError('通用分析缺少 summary')
    return GenericReportBundle(
        inspection_id=directory.name,
        directory=directory,
        manifest=manifest_path,
        inventory_sha256=str(files['inventory']['sha256']),
        analysis_sha256=str(files['analysis']['sha256']),
        report_sha256=str(files['report']['sha256']),
        markdown_sha256=str(files['markdown']['sha256']),
        semantic_sha256=semantic_sha256,
        result=str(analysis.get('result')),
        file_count=int(summary.get('file_count', 0)),
        gap_count=int(summary.get('gap_count', 0)),
    )


def prepare_generic_report(
    inventory: FileInventory,
    *,
    project_root: Path,
    semantic: dict[str, object] | None = None,
) -> GenericReportBundle:
    root = project_root.resolve()
    inventory_record = inventory.to_dict(root)
    analysis = compose_generic_analysis(
        inventory, project_root=root, semantic=semantic
    )
    inspection_id = _inspection_id(analysis)
    directory = root / '.workspace' / 'inspections' / inspection_id
    if directory.exists():
        existing = _load_bundle(directory)
        if _read_json(directory / 'analysis.json') != analysis:
            raise GenericReportError('同一检查号的分析内容发生变化')
        return existing
    directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f'.{inspection_id}.', dir=directory.parent)
    )
    try:
        _write_json(temporary / 'inventory.json', inventory_record)
        _write_json(temporary / 'analysis.json', analysis)
        if semantic is not None:
            _write_json(temporary / 'semantic.json', analysis['semantic'])
        report = {
            'schema_version': GENERIC_REPORT_SCHEMA_VERSION,
            'report_format': 'generic-file-report-v1',
            'inspection_id': inspection_id,
            **analysis,
        }
        _write_json(temporary / 'report.json', report)
        (temporary / 'report.md').write_text(
            _markdown(report, inspection_id), encoding='utf-8'
        )
        file_paths = {
            'inventory': temporary / 'inventory.json',
            'analysis': temporary / 'analysis.json',
            'report': temporary / 'report.json',
            'markdown': temporary / 'report.md',
        }
        if semantic is not None:
            file_paths['semantic'] = temporary / 'semantic.json'
        files = {
            name: {'path': path.name, 'sha256': _sha256(path)}
            for name, path in file_paths.items()
        }
        _write_json(
            temporary / 'manifest.json',
            {
                'schema_version': GENERIC_REPORT_SCHEMA_VERSION,
                'inspection_id': inspection_id,
                'target_id': inventory.target.target_id,
                'files': files,
            },
        )
        os.replace(temporary, directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return _load_bundle(directory)
