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

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from time import monotonic

from .clang_ast import AstParseError, ClangAstFrontend
from .compile_db import (
    CompileCommand,
    load_compilation_database,
    normalize_nvcc_command,
    remap_compile_command,
)
from .inventory import scan_registration_file
from .profile import load_header_profile
from .recipe import ParseRecipeError, create_parse_recipe
from .run_state import RunStateError, RunStore, tool_error_result
from .workspace import (
    WorkspaceConfigError,
    load_analysis_target,
    load_source_lock,
    verify_analysis_target,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='PHI 边界静态分析器')
    subparsers = parser.add_subparsers(dest='command')
    inventory_parser = subparsers.add_parser(
        'inventory',
        help='检查一个明确的 Kernel 注册',
        description='只检查指定名称、后端、布局和数据类型的 Kernel 注册',
    )
    inventory_parser.add_argument(
        '--source',
        action='append',
        required=True,
        type=Path,
        help='待扫描的 C++ 或 CUDA 源文件，可重复指定',
    )
    inventory_parser.add_argument(
        '--kernel',
        required=True,
        help='本次只检查的 Kernel 注册名',
    )
    inventory_parser.add_argument(
        '--backend',
        required=True,
        help='本次只检查的运行后端',
    )
    inventory_parser.add_argument(
        '--layout',
        required=True,
        help='本次只检查的数据布局',
    )
    inventory_parser.add_argument(
        '--dtype',
        required=True,
        help='本次只检查的数据类型',
    )
    inventory_parser.add_argument(
        '--format',
        choices=('json',),
        default='json',
        help='输出格式',
    )
    parse_parser = subparsers.add_parser(
        'parse',
        help='重放一次 Clang 语义解析',
        description='使用固定 Header 和编译记录重放一次 Clang 语义解析',
    )
    parse_parser.add_argument(
        '--profile',
        required=True,
        type=Path,
        help='Header profile 的 manifest 文件',
    )
    parse_parser.add_argument(
        '--build-dir',
        required=True,
        type=Path,
        help='只读复用的 Paddle build 目录',
    )
    parse_parser.add_argument(
        '--source',
        required=True,
        type=Path,
        help='当前 worktree 中待解析的源码',
    )
    parse_parser.add_argument(
        '--entry',
        required=True,
        help='需要保留的函数名',
    )
    parse_parser.add_argument(
        '--source-root',
        required=True,
        type=Path,
        help='当前 worktree 根目录',
    )
    parse_parser.add_argument(
        '--cache-dir',
        required=True,
        type=Path,
        help='JSON AST 缓存目录',
    )
    target_parser = subparsers.add_parser(
        'target-check',
        help='检查固定版本和单 Kernel 目标',
        description='检查 Paddle 版本锁和本次唯一的 Kernel 目标',
    )
    target_parser.add_argument(
        '--source-lock',
        required=True,
        type=Path,
        help='Paddle 版本锁 JSON',
    )
    target_parser.add_argument(
        '--target',
        required=True,
        type=Path,
        help='单 Kernel 目标 JSON',
    )
    target_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_create_parser = subparsers.add_parser(
        'run-create',
        help='为外部 Agent 创建单 Kernel 分析运行',
        description='固定配置快照并创建可恢复的分析运行',
    )
    run_create_parser.add_argument(
        '--source-lock',
        required=True,
        type=Path,
        help='Paddle 版本锁 JSON',
    )
    run_create_parser.add_argument(
        '--target',
        required=True,
        type=Path,
        help='单 Kernel 目标 JSON',
    )
    run_create_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_revise_parser = subparsers.add_parser(
        'run-revise',
        help='用当前工具修订已有单 Kernel 运行',
        description='保留旧证据，为相同版本和目标创建可重复的修订运行',
    )
    run_revise_parser.add_argument('--run-id', required=True)
    run_revise_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_list_parser = subparsers.add_parser(
        'run-list',
        help='列出可恢复的单 Kernel 分析运行',
        description='列出项目中的运行编号、目标和当前状态',
    )
    run_list_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_status_parser = subparsers.add_parser(
        'run-status',
        help='查询分析运行状态和允许的下一工具',
        description='读取运行状态，不改变证据或状态',
    )
    run_status_parser.add_argument('--run-id', required=True)
    run_status_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_target_parser = subparsers.add_parser(
        'run-target-check',
        help='在分析运行中执行版本和目标门禁',
        description='只使用运行中固定的配置检查单 Kernel 目标',
    )
    run_target_parser.add_argument('--run-id', required=True)
    run_target_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_build_parser = subparsers.add_parser(
        'run-build-prepare',
        help='准备当前运行的最小编译信息',
        description='生成当前 Kernel 所需文件和只读 Clang 编译记录',
    )
    run_build_parser.add_argument('--run-id', required=True)
    run_build_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_source_parser = subparsers.add_parser(
        'run-source-read',
        help='读取当前 Kernel 的 Clang AST',
        description='使用固定编译资料读取当前入口的结构化源码信息',
    )
    run_source_parser.add_argument('--run-id', required=True)
    run_source_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_input_parser = subparsers.add_parser(
        'run-input-describe',
        help='描述当前 Kernel 的输入',
        description='从固定入口 AST 和源码检查生成参数与条件资料',
    )
    run_input_parser.add_argument('--run-id', required=True)
    run_input_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_dependency_parser = subparsers.add_parser(
        'run-dependency-list',
        help='列出当前 Kernel 的调用候选',
        description='列出入口中的直接调用，等待外部 Agent 选择相关项',
    )
    run_dependency_parser.add_argument('--run-id', required=True)
    run_dependency_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_selection_parser = subparsers.add_parser(
        'run-dependency-select',
        help='提交依赖候选的范围选择',
        description='校验每个调用候选的跟进决定和理由并保存证据',
    )
    run_selection_parser.add_argument('--run-id', required=True)
    run_selection_parser.add_argument(
        '--selection-file',
        required=True,
        type=Path,
        help='位于 .workspace/requests/ 的选择请求 JSON',
    )
    run_selection_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_dependency_source_parser = subparsers.add_parser(
        'run-dependency-source-read',
        help='读取一个已选依赖的受限源码',
        description='只沿受限 include 和当前后端实现路径保存依赖源码资料',
    )
    run_dependency_source_parser.add_argument('--run-id', required=True)
    run_dependency_source_parser.add_argument(
        '--candidate-id',
        required=True,
        help='依赖候选编号，例如 dep-0123456789abcdef',
    )
    run_dependency_source_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_dependency_model_parser = subparsers.add_parser(
        'run-dependency-model',
        help='建立一个已选依赖的函数模型',
        description='使用固定解析环境提取一个依赖的重载、条件、调用和缺口',
    )
    run_dependency_model_parser.add_argument('--run-id', required=True)
    run_dependency_model_parser.add_argument(
        '--candidate-id',
        required=True,
        help='已经完成源码读取的依赖候选编号',
    )
    run_dependency_model_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_model_call_parser = subparsers.add_parser(
        'run-model-call-list',
        help='列出依赖模型中的新调用候选',
        description='合并并过滤模型调用，等待外部 Agent 选择相关项',
    )
    run_model_call_parser.add_argument('--run-id', required=True)
    run_model_call_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_model_call_selection_parser = subparsers.add_parser(
        'run-model-call-select',
        help='提交模型调用候选的范围选择',
        description='校验每个模型调用的跟进决定和理由并保存证据',
    )
    run_model_call_selection_parser.add_argument('--run-id', required=True)
    run_model_call_selection_parser.add_argument(
        '--selection-file',
        required=True,
        type=Path,
        help='位于 .workspace/requests/ 的模型调用选择请求 JSON',
    )
    run_model_call_selection_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_model_call_source_parser = subparsers.add_parser(
        'run-model-call-source-read',
        help='读取一个已选择模型调用的源码',
        description='固定保存一个模型调用的源码片段和未确认项',
    )
    run_model_call_source_parser.add_argument('--run-id', required=True)
    run_model_call_source_parser.add_argument(
        '--candidate-id',
        required=True,
        help='已选择跟进的模型调用编号，例如 mcall-0123456789abcdef',
    )
    run_model_call_source_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_model_call_model_parser = subparsers.add_parser(
        'run-model-call-model',
        help='建立一个已选模型调用的函数模型',
        description='使用固定解析环境提取一个模型调用的条件、调用和缺口',
    )
    run_model_call_model_parser.add_argument('--run-id', required=True)
    run_model_call_model_parser.add_argument(
        '--candidate-id',
        required=True,
        help='已经完成源码读取的模型调用编号',
    )
    run_model_call_model_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_boundary_parser = subparsers.add_parser(
        'run-boundary-compose',
        help='连接入口、依赖和已选调用的边界资料',
        description='生成带来源和明确缺口的统一边界步骤，不执行分类',
    )
    run_boundary_parser.add_argument('--run-id', required=True)
    run_boundary_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_boundary_condition_parser = subparsers.add_parser(
        'run-boundary-condition-build',
        help='恢复调用参数并建立边界条件资料',
        description='逐项对应调用参数，整理已确认条件和未解决限制，不执行分类',
    )
    run_boundary_condition_parser.add_argument('--run-id', required=True)
    run_boundary_condition_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_path_parser = subparsers.add_parser(
        'run-path-check',
        help='检查 LoadKernel 的主要路径',
        description='用已有条件列出入口拒绝、读取和转换路径，保留未解决缺口',
    )
    run_path_parser.add_argument('--run-id', required=True)
    run_path_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_classify_parser = subparsers.add_parser(
        'run-classify',
        help='根据路径资料生成分类结果',
        description='保留逐条路径和全部缺口，生成当前证据允许的总体分类',
    )
    run_classify_parser.add_argument('--run-id', required=True)
    run_classify_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    run_report_parser = subparsers.add_parser(
        'run-report-build',
        help='从正式分类生成 JSON 和通俗 Markdown 报告',
    )
    run_report_parser.add_argument('--run-id', required=True)
    run_report_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    return parser


def _run_inventory(
    sources: Sequence[Path],
    *,
    kernel_name: str,
    backend: str,
    layout: str,
    dtype: str,
) -> int:
    variants = []
    diagnostics = []
    for source in sources:
        source_variants, source_diagnostics = scan_registration_file(source)
        variants.extend(
            item
            for item in source_variants
            if item.kernel_name == kernel_name
            and item.backend == backend
            and item.layout == layout
            and item.dtype == dtype
        )
        diagnostics.extend(source_diagnostics)

    if len(variants) != 1:
        reasons = '; '.join(item.reason for item in diagnostics)
        suffix = f'；扫描说明：{reasons}' if reasons else ''
        identity = f'{kernel_name}/{backend}/{layout}/{dtype}'
        raise ValueError(
            f'目标 Kernel 注册匹配数为 {len(variants)}，期望 1：'
            f'{identity}{suffix}'
        )

    variants.sort(key=lambda item: item.inventory_id)
    payload = {
        'kernels': [item.to_dict() for item in variants],
        'diagnostics': [],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _run_target_check(args: argparse.Namespace) -> int:
    result = verify_analysis_target(
        load_source_lock(args.source_lock),
        load_analysis_target(args.target),
        project_root=args.project_root,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_create(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).create(
        args.source_lock,
        args.target,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_revise(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).revise(args.run_id)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_status(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).status(args.run_id)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_list(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).list_runs()
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_target_from_run(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).verify_target(args.run_id)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_build_prepare(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).prepare_build(args.run_id)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_source_read(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).read_source(args.run_id)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_input_describe(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).describe_inputs(args.run_id)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_dependency_list(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).list_dependencies(args.run_id)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_dependency_select(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).select_dependencies(
        args.run_id,
        args.selection_file,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_dependency_source_read(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).read_dependency_source(
        args.run_id,
        args.candidate_id,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_dependency_model(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).model_dependency(
        args.run_id,
        args.candidate_id,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_model_call_list(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).list_model_calls(args.run_id)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_model_call_select(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).select_model_calls(
        args.run_id,
        args.selection_file,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_model_call_source_read(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).read_model_call_source(
        args.run_id,
        args.candidate_id,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_model_call_model(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).model_model_call(
        args.run_id,
        args.candidate_id,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_boundary_compose(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).compose_boundary(args.run_id)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_boundary_condition_build(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).build_boundary_conditions(args.run_id)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_path_check(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).check_paths(args.run_id)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_classify(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).classify_paths(args.run_id)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _run_report_build(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).build_report(args.run_id)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _select_compile_command(
    commands: dict[Path, CompileCommand],
    *,
    source: Path,
    source_root: Path,
) -> tuple[CompileCommand, Path]:
    source = source.resolve()
    source_root = source_root.resolve()
    try:
        relative_source = source.relative_to(source_root)
    except ValueError as error:
        raise ValueError(f'源码不在 --source-root 下：{source}') from error
    matches = [
        command
        for command in commands.values()
        if command.source.parts[-len(relative_source.parts) :]
        == relative_source.parts
    ]
    if not matches:
        raise ValueError(f'编译数据库中找不到源码：{relative_source}')
    if len(matches) != 1:
        raise ValueError(f'编译数据库中存在多个同路径源码：{relative_source}')
    command = matches[0]
    original_root = command.source.parents[len(relative_source.parts) - 1]
    return command, original_root


def _git_commit(source_root: Path) -> str:
    result = subprocess.run(
        ['git', '-C', str(source_root), 'rev-parse', 'HEAD'],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return 'unversioned'
    return result.stdout.strip()


def _build_commit(build_dir: Path) -> str | None:
    values = []
    sidecar = build_dir / '.phi-boundary-build-commit'
    if sidecar.is_file():
        value = sidecar.read_text(encoding='utf-8').strip()
        if value:
            values.append(value)

    pattern = re.compile(
        r'^GIT COMMIT ID:\s*([0-9a-fA-F]{40})\s*$', re.MULTILINE
    )
    for relative_path in (
        'paddle_inference_install_dir/version.txt',
        'paddle_inference_c_install_dir/version.txt',
    ):
        version_file = build_dir / relative_path
        if not version_file.is_file():
            continue
        match = pattern.search(version_file.read_text(encoding='utf-8'))
        if match is not None:
            values.append(match.group(1).lower())

    distinct_values = tuple(dict.fromkeys(values))
    if len(distinct_values) > 1:
        raise ValueError('build commit 证据不一致')
    return distinct_values[0] if distinct_values else None


def _run_parse(args: argparse.Namespace) -> int:
    started = monotonic()
    profile = load_header_profile(args.profile)
    database = load_compilation_database(args.build_dir.resolve())
    raw_command, original_source_root = _select_compile_command(
        database.commands,
        source=args.source,
        source_root=args.source_root,
    )
    mapped_command = remap_compile_command(
        raw_command,
        original_source_root=original_source_root,
        source_root=args.source_root,
    )
    normalized = normalize_nvcc_command(mapped_command, profile=profile)
    frontend = ClangAstFrontend(
        clang=profile.clang,
        cache_dir=args.cache_dir,
    )
    recipe = create_parse_recipe(
        raw_command=raw_command,
        normalized_command=normalized,
        profile=profile,
        clang_version=frontend.clang_version,
        build_dir=args.build_dir,
        compdb_fingerprint=database.fingerprint,
        compdb_origin=database.origin,
        entry=args.entry,
        original_source_root=original_source_root,
        source_root=args.source_root,
        source_commit=_git_commit(args.source_root),
        build_commit=_build_commit(args.build_dir),
        environment=frontend.environment,
    )
    unit = frontend.parse(
        normalized,
        filter_name=args.entry,
        recipe=recipe,
    )
    entry = unit.require_function(args.entry)
    payload = {
        'recipe': recipe.to_dict(),
        'parse': {
            'source': str(unit.source),
            'entry': args.entry,
            'entry_type': entry.type_name,
            'ast_nodes': len(unit.root.walk()),
            'from_cache': unit.from_cache,
            'elapsed_seconds': round(monotonic() - started, 6),
        },
        'diagnostics': [
            {
                'argument': diagnostic.argument,
                'reason': diagnostic.reason,
            }
            for diagnostic in normalized.diagnostics
        ],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        if args.command == 'inventory':
            return _run_inventory(
                args.source,
                kernel_name=args.kernel,
                backend=args.backend,
                layout=args.layout,
                dtype=args.dtype,
            )
        if args.command == 'parse':
            return _run_parse(args)
        if args.command == 'target-check':
            return _run_target_check(args)
        if args.command == 'run-create':
            return _run_create(args)
        if args.command == 'run-revise':
            return _run_revise(args)
        if args.command == 'run-list':
            return _run_list(args)
        if args.command == 'run-status':
            return _run_status(args)
        if args.command == 'run-target-check':
            return _run_target_from_run(args)
        if args.command == 'run-build-prepare':
            return _run_build_prepare(args)
        if args.command == 'run-source-read':
            return _run_source_read(args)
        if args.command == 'run-input-describe':
            return _run_input_describe(args)
        if args.command == 'run-dependency-list':
            return _run_dependency_list(args)
        if args.command == 'run-dependency-select':
            return _run_dependency_select(args)
        if args.command == 'run-dependency-source-read':
            return _run_dependency_source_read(args)
        if args.command == 'run-dependency-model':
            return _run_dependency_model(args)
        if args.command == 'run-model-call-list':
            return _run_model_call_list(args)
        if args.command == 'run-model-call-select':
            return _run_model_call_select(args)
        if args.command == 'run-model-call-source-read':
            return _run_model_call_source_read(args)
        if args.command == 'run-model-call-model':
            return _run_model_call_model(args)
        if args.command == 'run-boundary-compose':
            return _run_boundary_compose(args)
        if args.command == 'run-boundary-condition-build':
            return _run_boundary_condition_build(args)
        if args.command == 'run-path-check':
            return _run_path_check(args)
        if args.command == 'run-classify':
            return _run_classify(args)
        if args.command == 'run-report-build':
            return _run_report_build(args)
    except (
        AstParseError,
        ParseRecipeError,
        ValueError,
        RunStateError,
        WorkspaceConfigError,
    ) as error:
        if args.command.startswith('run-'):
            print(
                json.dumps(
                    tool_error_result(
                        tool=args.command,
                        error=error,
                        run_id=getattr(args, 'run_id', None),
                    ),
                    ensure_ascii=False,
                    indent=2,
                ),
                file=sys.stderr,
            )
            return 2
        print(
            json.dumps(
                {'error': str(error)},
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
