# 统一 Agent 入口阶段 1 基线

**日期：** 2026-08-12  
**对应计划：** `docs/superpowers/plans/2026-08-12-unified-agent-entry.md`  
**状态：** 完成

## 1. 测试基线

在未修改代码、固定配置、`.workspace/paddle` 或正式运行的前提下执行：

| 检查 | 结果 |
| --- | --- |
| `scripts/bootstrap-analysis-environment.sh --check` | 通过，退出码 0 |
| `python -m pytest -q test/tools/phi_boundary_analyzer test/test_agent_acceptance_loop.py` | 197 passed，退出码 0 |
| `python -m compileall -q tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer` | 通过，退出码 0 |
| `python -m ruff check ...` | 无法执行，当前 Python 环境没有 `ruff` 模块 |
| `python -m ruff format --check ...` | 无法执行，当前 Python 环境没有 `ruff` 模块 |

Ruff 缺失是环境问题，不是代码诊断。阶段 2 的统一入口必须在 `check` 中将它作为必需依赖检查，并在依赖可用后重新记录质量基线。

## 2. 旧入口调用关系

### 2.1 Agent 编排入口

- `scripts/run-agent-acceptance-loop.sh` 只调用同目录 Python 脚本的 `prepare` 或其他子命令。
- `scripts/run-agent-acceptance-loop.py` 只被 `test/test_agent_acceptance_loop.py` 通过模块加载测试；没有 `tools`、Plugin 或正式分析流程消费者。
- 旧脚本功能是创建 Executor/Reviewer prompt、manifest、日志路径，以及按退出码和日志存在性生成 leader summary。

结论：旧入口可在统一根目录入口完成迁移后整体删除；其 3 个测试应迁移到统一入口测试，不能保留第二套编排入口。

### 2.2 ducX 引用

项目代码没有执行 ducX。有效引用仅存在于旧流程文档和历史开发记录：

- `AGENTS.md`
- `README.md`
- `docs/phi_boundary_analyzer/development-log.md`
- `docs/superpowers/plans/2026-08-12-agent-framework-acceptance.md`

结论：统一入口实施时删除这些启动说明，改为“主 Agent 直接创建子 Agent”；历史记录可以保留事实，但不得继续作为当前操作说明。

## 3. parse 相关边界

### 3.1 可删除的公开 CLI

`tools/phi_boundary_analyzer/cli.py` 中 `parse` 子命令（参数定义、`_run_parse` 和分发分支）只输出一次局部 Clang 解析摘要，不写正式运行 evidence。专用测试和夹具位于 `test/tools/phi_boundary_analyzer/test_cli.py` 的 parse 测试段。

统一入口实施后删除：

- 公开 `parse` 子命令及其 CLI 分支；
- 只服务该命令的测试和夹具；
- 工具契约中把该命令作为外部 Agent 可用入口的说明。

### 3.2 必须保留的底层解析能力

以下内容仍由正式运行使用，不得随公开 CLI 一并删除：

- `tools/phi_boundary_analyzer/clang_ast.py` 的 `ClangAstFrontend.parse` 和 AST 数据模型；
- `source_bundle.py` 的 AST、`parse-recipe.json` 和 SOURCE_READY 证据；
- `dependency_model_bundle.py`、`model_call_model_bundle.py` 中的 `record.parse` 尝试、诊断和校验；
- `profile.py` 中固定 Clang/CUDA profile 的 `parse.mode/codegen/link`；
- `compile_db.py` 的编译数据库解析。

这里的 `parse` 是内部资料或数据字段名称，不是旧 CLI 兼容层。

## 4. 兼容性代码判定

### 必须保留

- `dependency_model_bundle.py` 中的 `__NVCC__`、`__CUDACC_VER_*` 宏参数：它们是固定 CUDA 源解析 profile 的必要输入，不是旧兼容旁路。
- `run_state.py` 的 `_compatible_run`：它防止相同目标、commit 和配置重复创建运行，是确定性状态约束。

### 待阶段 4 删除

- `dependency_model_bundle.py` 中 `is_legacy_identity_bug` 对历史错误 `run_id == 'runs'` 目录的兼容处理；
- 只验证该历史旁路的 `test_dependency_model_bundle.py` 测试。

删除前提：项目明确不再读取历史错误目录；正式运行和报告不依赖该修复路径。删除后加载逻辑必须严格要求运行目录身份与记录一致。

## 5. 删除与迁移清单

| 项目 | 动作 | 阶段 |
| --- | --- | --- |
| 根目录 `paddle-phi-agent.sh` 和 Python 编排模块 | 新增 | 2 |
| Executor/Reviewer 通用 prompt 和 manifest | 从旧脚本迁移 | 2-3 |
| `scripts/run-agent-acceptance-loop.sh/.py` | 删除 | 4 |
| `test/test_agent_acceptance_loop.py` | 迁移后删除或重命名为统一入口测试 | 2、4 |
| 公开 `parse` CLI | 删除 | 4 |
| parse CLI 专用测试/夹具 | 删除 | 4 |
| ducX、`--username`、`--yolo` 文档 | 删除并改写当前流程 | 3 |
| `is_legacy_identity_bug` 旁路 | 删除 | 4 |
| 状态机、evidence、manifest、报告和底层解析 | 保留 | 全程 |

## 6. 阶段出口

- 旧入口、公开 parse 和兼容旁路均已完成消费者归类。
- 核心 `run-*`、状态、证据、报告和内部解析消费者已明确保留。
- 当前测试基线已记录；Ruff 依赖缺失被识别为阶段 2 的硬门禁问题。
- 本阶段未删除代码，未创建新 Kernel 运行，未读取新的 Paddle Kernel 源码，未修改正式运行数据。
