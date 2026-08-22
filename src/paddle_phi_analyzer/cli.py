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
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .analysis.boundary_contracts import prepare_boundary_contracts
from .analysis.proof_bundle import prepare_generic_proof
from .analysis.rules import rule_pack_metadata
from .analysis.symbolic_paths import prepare_symbolic_paths
from .frontend.ast_artifact import prepare_ast_artifact
from .frontend.file_inventory import build_inventory
from .frontend.kernel_discovery import discover_kernels
from .frontend.language_analysis import frontend_metadata
from .frontend.profile import load_locked_header_profile
from .frontend.semantic_analysis import load_ast_artifact
from .frontend.target import descriptor_from_path, load_target_descriptor
from .frontend.workspace import WorkspaceConfigError
from .modeling.contracts import ContractEvidenceError, load_contract_index
from .modeling.dependency_graph import prepare_dependency_graph
from .modeling.semantic_analysis import analyze_semantic_ast
from .modeling.semantic_artifact import prepare_semantic_artifact
from .reporting.generic_artifact_report import prepare_generic_artifact_report
from .reporting.generic_report import prepare_generic_report
from .runtime.store import RunStateError, RunStore, tool_error_result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='PHI 边界静态分析器')
    subparsers = parser.add_subparsers(dest='command')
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
        help='检查 Kernel 的通用入口路径',
        description='用已有条件建立通用路径资料并保留未解决缺口',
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
    inventory_parser = subparsers.add_parser(
        'inventory',
        help='清单化任意项目文件或目录',
        description='生成带哈希、语言和预算诊断的确定性文件清单',
    )
    inventory_parser.add_argument(
        '--path',
        required=True,
        type=Path,
        help='项目内文件或目录路径',
    )
    inventory_parser.add_argument(
        '--target-id',
        help='可选稳定目标编号，默认使用路径名称',
    )
    inventory_parser.add_argument(
        '--language',
        default='auto',
        help='目标语言标签，默认 auto',
    )
    inventory_parser.add_argument(
        '--max-files',
        type=int,
        default=10000,
        help='文件数量上限',
    )
    inventory_parser.add_argument(
        '--max-bytes',
        type=int,
        default=128 * 1024 * 1024,
        help='文件总大小上限',
    )
    inventory_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    analyze_parser = subparsers.add_parser(
        'analyze',
        help='分析任意项目文件或目录',
        description='清单化目标，调用语言前端并在 .workspace 中生成确定性报告',
    )
    analyze_target_group = analyze_parser.add_mutually_exclusive_group(
        required=True
    )
    analyze_target_group.add_argument(
        '--path', type=Path, help='项目内文件或目录路径'
    )
    analyze_target_group.add_argument(
        '--target', type=Path, help='通用目标描述 JSON'
    )
    analyze_parser.add_argument(
        '--target-id',
        help='可选稳定目标编号，默认使用路径名称',
    )
    analyze_parser.add_argument(
        '--language',
        default='auto',
        help='单文件的可选语言标签，默认按扩展名识别',
    )
    analyze_parser.add_argument(
        '--ast', type=Path, help='可选 normalized Clang AST JSON'
    )
    analyze_parser.add_argument('--entry', help='使用 --ast 时的入口函数名')
    analyze_parser.add_argument(
        '--contract-record',
        action='append',
        type=Path,
        default=[],
        help='函数模型或公开契约 JSON，可重复指定',
    )
    analyze_parser.add_argument(
        '--max-files',
        type=int,
        default=10000,
        help='文件数量上限',
    )
    analyze_parser.add_argument(
        '--max-bytes',
        type=int,
        default=128 * 1024 * 1024,
        help='文件总大小上限',
    )
    analyze_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    discover_parser = subparsers.add_parser(
        'kernel-discover',
        help='发现项目内的 Paddle Kernel 注册',
        description='扫描 C/C++/CUDA 注册宏并生成显式通用 Kernel 目标',
    )
    discover_parser.add_argument(
        '--path', required=True, type=Path, help='项目内文件或目录路径'
    )
    discover_parser.add_argument('--target-id', help='可选稳定清单目标编号')
    discover_parser.add_argument(
        '--max-files', type=int, default=10000, help='文件数量上限'
    )
    discover_parser.add_argument(
        '--max-bytes',
        type=int,
        default=128 * 1024 * 1024,
        help='文件总大小上限',
    )
    discover_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    subparsers.add_parser(
        'rules',
        help='列出已注册分析规则包',
        description='列出规则适用目标、分类器和能力门禁',
    )
    subparsers.add_parser(
        'frontends',
        help='列出已注册语言前端',
        description='列出语言标签、前端编号和静态分析能力',
    )
    semantic_parser = subparsers.add_parser(
        'semantic',
        help='分析 normalized Clang AST 的语义事实',
        description='提取函数、调用、分支、Tensor 查询、内存操作和 lowering 缺口',
    )
    semantic_parser.add_argument(
        '--ast', required=True, type=Path, help='normalized AST JSON'
    )
    semantic_parser.add_argument('--entry', help='可选入口函数名')
    semantic_parser.add_argument('--entry-type', help='可选入口完整函数类型')
    semantic_parser.add_argument('--target-dtype', help='可选目标 dtype')
    semantic_parser.add_argument(
        '--contract-record',
        action='append',
        type=Path,
        default=[],
        help='函数模型或公开契约 JSON，可重复指定',
    )
    semantic_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    ast_build_parser = subparsers.add_parser(
        'ast-build',
        help='为任意 C/C++/CUDA 文件生成通用 AST artifact',
        description='使用 workspace Clang 生成纯语法 AST，并绑定源码、命令、profile 和 revision',
    )
    ast_build_parser.add_argument(
        '--source', required=True, type=Path, help='project-root 内的源码文件'
    )
    command_group = ast_build_parser.add_mutually_exclusive_group(required=True)
    command_group.add_argument(
        '--compile-database',
        type=Path,
        help='compile_commands.json 或其所在目录',
    )
    command_group.add_argument(
        '--normalized-command',
        type=Path,
        help='normalized-command-v1 JSON',
    )
    ast_build_parser.add_argument('--entry', help='可选入口函数名')
    ast_build_parser.add_argument(
        '--profile-lock',
        type=Path,
        default=Path('configs/header-profile.lock.json'),
        help='固定 workspace header profile lock',
    )
    ast_build_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    semantic_build_parser = subparsers.add_parser(
        'semantic-build',
        help='将 normalized AST 持久化为通用语义 artifact',
        description='绑定 AST、源码、命令和语义 lowering，生成可恢复语义资料',
    )
    semantic_build_parser.add_argument(
        '--ast', required=True, type=Path, help='normalized AST JSON artifact'
    )
    semantic_build_parser.add_argument('--entry', help='可选入口函数名')
    semantic_build_parser.add_argument(
        '--entry-type', help='可选入口完整函数类型'
    )
    semantic_build_parser.add_argument('--target-dtype', help='可选目标 dtype')
    semantic_build_parser.add_argument(
        '--contract-record',
        action='append',
        type=Path,
        default=[],
        help='函数模型或公开契约 JSON，可重复指定',
    )
    semantic_build_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    graph_parser = subparsers.add_parser(
        'dependency-graph',
        help='从候选、函数模型和选择记录生成依赖闭包',
        description='建立可重放的通用依赖图，不隐式跟进新候选',
    )
    graph_parser.add_argument(
        '--candidate-record',
        required=True,
        type=Path,
        help='dependency-candidates.json',
    )
    graph_parser.add_argument(
        '--model-record',
        action='append',
        type=Path,
        default=[],
        help='函数模型 JSON，可重复指定',
    )
    graph_parser.add_argument(
        '--selection-record',
        action='append',
        type=Path,
        default=[],
        help='选择记录 JSON，可重复指定',
    )
    graph_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    contracts_parser = subparsers.add_parser(
        'boundary-contracts',
        help='从通用语义模型生成边界契约',
        description='提取输入、shape、bytes、offset、dtype、内存和 launch 契约并保留未知项',
    )
    contracts_parser.add_argument(
        '--semantic', required=True, type=Path, help='语义 JSON artifact'
    )
    contracts_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    paths_parser = subparsers.add_parser(
        'symbolic-paths',
        help='从边界契约生成通用符号路径和覆盖资料',
        description='枚举有限分支路径并记录 Z3 可满足性；sat 不代表安全结论',
    )
    paths_parser.add_argument(
        '--semantic', required=True, type=Path, help='语义 JSON artifact'
    )
    paths_parser.add_argument(
        '--contracts', required=True, type=Path, help='边界契约 artifact 目录'
    )
    paths_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    proof_parser = subparsers.add_parser(
        'generic-proof',
        help='根据契约和符号路径生成通用证明门 artifact',
        description='逐条检查通用证明义务；只有全部闭合才允许有限范围 supported_static',
    )
    proof_parser.add_argument(
        '--semantic', required=True, type=Path, help='语义 JSON artifact'
    )
    proof_parser.add_argument(
        '--contracts', required=True, type=Path, help='边界契约 artifact 目录'
    )
    proof_parser.add_argument(
        '--paths', required=True, type=Path, help='符号路径 artifact 目录'
    )
    proof_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    report_parser = subparsers.add_parser(
        'generic-report',
        help='汇总通用契约、路径和证明 artifact',
        description='生成确定性的 JSON/Markdown 通用分析报告并复用哈希缓存',
    )
    report_parser.add_argument(
        '--contracts', required=True, type=Path, help='边界契约 artifact 目录'
    )
    report_parser.add_argument(
        '--paths', required=True, type=Path, help='符号路径 artifact 目录'
    )
    report_parser.add_argument(
        '--proof', required=True, type=Path, help='通用证明 artifact 目录'
    )
    report_parser.add_argument(
        '--project-root',
        type=Path,
        default=Path('.'),
        help='分析器项目根目录',
    )
    return parser


def _run_create(args: argparse.Namespace) -> int:
    result = RunStore(args.project_root).create(
        args.source_lock,
        args.target,
    )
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


def _run_target_check(args: argparse.Namespace) -> int:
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
    result = RunStore(args.project_root).model_call_model(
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


def _inventory(args: argparse.Namespace) -> int:
    project_root = args.project_root.resolve()
    target = descriptor_from_path(
        args.path,
        project_root=project_root,
        target_id=args.target_id,
        language=args.language,
    )
    inventory = build_inventory(
        target,
        project_root=project_root,
        max_files=args.max_files,
        max_bytes=args.max_bytes,
    )
    payload = {
        'schema_version': 1,
        'tool': 'inventory',
        'tool_version': __version__,
        'status': 'blocked' if inventory.truncated else 'ok',
        'data': inventory.to_dict(project_root),
        'diagnostics': list(inventory.diagnostics),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _analyze(args: argparse.Namespace) -> int:
    project_root = args.project_root.resolve()
    if args.target is not None:
        target = load_target_descriptor(args.target, project_root=project_root)
    else:
        target = descriptor_from_path(
            args.path,
            project_root=project_root,
            target_id=args.target_id,
            language=args.language,
        )
    semantic = None
    if args.ast is not None:
        entry = args.entry or target.entry
        if (
            target.kind == 'kernel'
            and target.entry
            and args.entry
            and args.entry != target.entry
        ):
            raise ValueError('--entry 必须与 kernel 目标的 entry 一致')
        if not entry:
            raise ValueError('--ast 必须同时指定 --entry')
        unit = load_ast_artifact(args.ast)
        try:
            unit.source.resolve().relative_to(project_root)
        except ValueError as error:
            raise ValueError('AST source 必须位于 project-root 内') from error
        semantic = _semantic_record(
            unit,
            ast_path=args.ast,
            project_root=project_root,
            entry=entry,
            target_dtype=getattr(target, 'dtype', None),
            target=target,
            contract_records=tuple(args.contract_record),
        )
    inventory = build_inventory(
        target,
        project_root=project_root,
        max_files=args.max_files,
        max_bytes=args.max_bytes,
    )
    bundle = prepare_generic_report(
        inventory, project_root=project_root, semantic=semantic
    )
    payload = {
        'schema_version': 1,
        'tool': 'analyze',
        'tool_version': __version__,
        'status': 'blocked' if inventory.truncated else 'ok',
        'data': bundle.to_dict(project_root),
        'diagnostics': list(inventory.diagnostics),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _kernel_discover(args: argparse.Namespace) -> int:
    project_root = args.project_root.resolve()
    target = descriptor_from_path(
        args.path,
        project_root=project_root,
        target_id=args.target_id,
    )
    inventory = build_inventory(
        target,
        project_root=project_root,
        max_files=args.max_files,
        max_bytes=args.max_bytes,
    )
    discovery = discover_kernels(inventory, project_root=project_root)
    payload = {
        'schema_version': 1,
        'tool': 'kernel-discover',
        'tool_version': __version__,
        'status': 'blocked' if inventory.truncated else 'ok',
        'data': {
            **discovery.to_dict(project_root),
            'inventory': inventory.to_dict(project_root),
        },
        'diagnostics': list(inventory.diagnostics),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _semantic_record(
    unit: object,
    *,
    ast_path: Path,
    project_root: Path,
    entry: str | None,
    entry_type: str | None = None,
    target_dtype: str | None = None,
    target: object | None = None,
    contract_records: tuple[Path, ...] = (),
) -> dict[str, object]:
    if not hasattr(unit, 'source') or not hasattr(unit, 'command'):
        raise ValueError('AST artifact 类型无效')
    source = unit.source
    try:
        source.resolve().relative_to(project_root.resolve())
        ast_sha256 = hashlib.sha256(ast_path.read_bytes()).hexdigest()
        source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    except (OSError, ValueError) as error:
        raise ValueError(
            'AST artifact 或 source 无法绑定到 project-root'
        ) from error
    artifact_source_sha256 = getattr(unit, 'source_sha256', None)
    if (
        artifact_source_sha256 is not None
        and artifact_source_sha256 != source_sha256
    ):
        raise ValueError('AST artifact 与当前 source 的 SHA256 不一致')
    try:
        contracts = load_contract_index(
            contract_records, project_root=project_root
        )
    except ContractEvidenceError as error:
        raise ValueError(str(error)) from error
    result = analyze_semantic_ast(
        unit,
        project_root=project_root,
        entry=entry,
        entry_type=entry_type,
        target_dtype=target_dtype,
        contracts=contracts,
    )
    result['contract_sources'] = [dict(item) for item in contracts.sources]
    result['ast_sha256'] = ast_sha256
    result['source_sha256'] = source_sha256
    result['command_sha256'] = hashlib.sha256(
        json.dumps(
            list(unit.command),
            ensure_ascii=False,
            separators=(',', ':'),
        ).encode('utf-8')
    ).hexdigest()
    if artifact_source_sha256 is None:
        result['gaps'].append(
            {
                'code': 'semantic-source-hash-missing',
                'message': 'AST artifact 没有携带生成时 source SHA256，只能绑定当前文件。',
            }
        )
        coverage = result.get('coverage')
        if isinstance(coverage, dict):
            coverage['complete'] = False
    if target is not None:
        result['target_id'] = target.target_id
        result['target_kind'] = target.kind
    return result


def _rules() -> int:
    print(
        json.dumps(
            {
                'schema_version': 1,
                'tool': 'rules',
                'tool_version': __version__,
                'status': 'ok',
                'data': {'rule_packs': list(rule_pack_metadata())},
                'diagnostics': [],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _frontends() -> int:
    print(
        json.dumps(
            {
                'schema_version': 1,
                'tool': 'frontends',
                'tool_version': __version__,
                'status': 'ok',
                'data': {'frontends': list(frontend_metadata())},
                'diagnostics': [],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _semantic(args: argparse.Namespace) -> int:
    project_root = args.project_root.resolve()
    unit = load_ast_artifact(args.ast)
    data = _semantic_record(
        unit,
        ast_path=args.ast,
        project_root=project_root,
        entry=args.entry,
        entry_type=args.entry_type,
        target_dtype=args.target_dtype,
        contract_records=tuple(args.contract_record),
    )
    print(
        json.dumps(
            {
                'schema_version': 1,
                'tool': 'semantic',
                'tool_version': __version__,
                'status': 'blocked' if data['gaps'] else 'ok',
                'data': data,
                'diagnostics': data['diagnostics'],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _ast_build(args: argparse.Namespace) -> int:
    project_root = args.project_root.resolve()
    profile_lock = args.profile_lock
    if not profile_lock.is_absolute():
        profile_lock = project_root / profile_lock
    profile = load_locked_header_profile(profile_lock)
    bundle = prepare_ast_artifact(
        project_root=project_root,
        source=args.source,
        profile=profile,
        entry=args.entry,
        compile_database=args.compile_database,
        normalized_command=args.normalized_command,
    )
    print(
        json.dumps(
            {
                'schema_version': 1,
                'tool': 'ast-build',
                'tool_version': __version__,
                'status': 'ok',
                'data': bundle.to_dict(project_root),
                'diagnostics': [],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _semantic_build(args: argparse.Namespace) -> int:
    project_root = args.project_root.resolve()
    bundle = prepare_semantic_artifact(
        project_root=project_root,
        ast=args.ast,
        entry=args.entry,
        entry_type=args.entry_type,
        target_dtype=args.target_dtype,
        contract_records=tuple(args.contract_record),
    )
    print(
        json.dumps(
            {
                'schema_version': 1,
                'tool': 'semantic-build',
                'tool_version': __version__,
                'status': 'ok' if bundle.readiness == 'complete' else 'blocked',
                'data': bundle.to_dict(project_root),
                'diagnostics': [],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _dependency_graph(args: argparse.Namespace) -> int:
    project_root = args.project_root.resolve()
    bundle = prepare_dependency_graph(
        project_root=project_root,
        candidate_record=args.candidate_record,
        model_records=tuple(args.model_record),
        selection_records=tuple(args.selection_record),
    )
    print(
        json.dumps(
            {
                'schema_version': 1,
                'tool': 'dependency-graph',
                'tool_version': __version__,
                'status': 'ok' if bundle.readiness == 'complete' else 'blocked',
                'data': bundle.to_dict(project_root),
                'diagnostics': [],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _boundary_contracts(args: argparse.Namespace) -> int:
    project_root = args.project_root.resolve()
    bundle = prepare_boundary_contracts(
        project_root=project_root,
        semantic=args.semantic,
    )
    print(
        json.dumps(
            {
                'schema_version': 1,
                'tool': 'boundary-contracts',
                'tool_version': __version__,
                'status': 'ok' if bundle.readiness == 'complete' else 'blocked',
                'data': bundle.to_dict(project_root),
                'diagnostics': [],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _symbolic_paths(args: argparse.Namespace) -> int:
    project_root = args.project_root.resolve()
    bundle = prepare_symbolic_paths(
        project_root=project_root,
        semantic=args.semantic,
        contracts=args.contracts,
    )
    print(
        json.dumps(
            {
                'schema_version': 1,
                'tool': 'symbolic-paths',
                'tool_version': __version__,
                'status': 'ok' if bundle.readiness == 'complete' else 'blocked',
                'data': bundle.to_dict(project_root),
                'diagnostics': [],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _generic_proof(args: argparse.Namespace) -> int:
    project_root = args.project_root.resolve()
    bundle = prepare_generic_proof(
        project_root=project_root,
        semantic=args.semantic,
        contracts=args.contracts,
        paths=args.paths,
    )
    print(
        json.dumps(
            {
                'schema_version': 1,
                'tool': 'generic-proof',
                'tool_version': __version__,
                'status': 'ok' if bundle.eligible else 'blocked',
                'data': bundle.to_dict(project_root),
                'diagnostics': [],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _generic_report(args: argparse.Namespace) -> int:
    project_root = args.project_root.resolve()
    bundle = prepare_generic_artifact_report(
        project_root=project_root,
        contracts=args.contracts,
        paths=args.paths,
        proof=args.proof,
    )
    print(
        json.dumps(
            {
                'schema_version': 1,
                'tool': 'generic-report',
                'tool_version': __version__,
                'status': 'ok',
                'data': bundle.to_dict(project_root),
                'diagnostics': [],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        if args.command == 'run-create':
            return _run_create(args)
        if args.command == 'run-list':
            return _run_list(args)
        if args.command == 'run-status':
            return _run_status(args)
        if args.command == 'run-target-check':
            return _run_target_check(args)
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
        if args.command == 'inventory':
            return _inventory(args)
        if args.command == 'analyze':
            return _analyze(args)
        if args.command == 'kernel-discover':
            return _kernel_discover(args)
        if args.command == 'rules':
            return _rules()
        if args.command == 'frontends':
            return _frontends()
        if args.command == 'semantic':
            return _semantic(args)
        if args.command == 'ast-build':
            return _ast_build(args)
        if args.command == 'semantic-build':
            return _semantic_build(args)
        if args.command == 'dependency-graph':
            return _dependency_graph(args)
        if args.command == 'boundary-contracts':
            return _boundary_contracts(args)
        if args.command == 'symbolic-paths':
            return _symbolic_paths(args)
        if args.command == 'generic-proof':
            return _generic_proof(args)
        if args.command == 'generic-report':
            return _generic_report(args)
    except (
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
