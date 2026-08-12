# 统一 Agent 入口设计

**日期：** 2026-08-12  
**状态：** 已确认，待分阶段实施

## 1. 目标与范围

PaddlePhiAnalyzer 面向外部 Agent 提供一个严格、确定、可追溯的工作流。项目根目录提供唯一编排入口 `./paddle-phi-agent.sh`，负责准备 Agent 任务、检查前置环境、汇总执行结果和生成主 Agent 使用的事实摘要。

本设计覆盖：

- Kernel 分析和文件检查两种工作模式；
- Executor、Reviewer 和主 Agent 的职责边界；
- 编排目录、日志和摘要格式；
- 严格失败和不可绕过的错误处理；
- 删除 ducX 启动方式、旧验收入口和公开旧 `parse` 命令的收敛边界。

本设计不改变 PHI 边界判定规则、固定 Paddle 版本、Clang/CUDA profile、运行状态机、evidence 计算方式或正式报告 schema。

## 2. 入口与工作流

根目录唯一入口：

```bash
./paddle-phi-agent.sh check
./paddle-phi-agent.sh prepare --mode kernel --target configs/analysis-target.json
./paddle-phi-agent.sh finalize --run-dir <run-dir> \
  --executor-exit-code <code> --reviewer-exit-code <code>
```

入口内部可以调用受测试的 Python 模块，但不得启动 Agent 进程，不得调用 ducX，不得替 Agent 选择工具或解释分析结果。

标准顺序由主 Agent 执行：

1. 调用 `check`，缺少必需依赖立即失败。
2. 调用 `prepare`，得到任务文件和 manifest。
3. 主 Agent 创建 Executor 子 Agent，并传入 Executor prompt 路径。
4. Executor 完成并确认 `executor-log.md` 后，主 Agent 创建 Reviewer 子 Agent。
5. Reviewer 读取 Executor 日志和工具产物，写入 `review-log.md`。
6. 主 Agent 调用 `finalize`，确认编排事实，然后根据工具 JSON、两份日志和正式报告编写最终说明。

入口只记录退出码、文件存在性和路径，不把自然语言日志改写成新的结论。Reviewer 日志是审查发现的权威来源；主 Agent 必须明确区分工具结论、审查发现、资料缺失和未验证范围。

## 3. 工作模式

### 3.1 Kernel 模式

Executor 分析一个固定目标。它必须从 `run-list` 开始，已有相同目标和 commit 的运行先执行 `run-status`，否则按配置创建运行。之后严格根据 `next_allowed_tools` 调用 `phi-tool run-*`，直到 `REPORTED` 停止。

Executor 不得：

- 创建第二个 Kernel 目标；
- 读取未被当前步骤授权的 Paddle 源码；
- 绕过状态机调用旧 `parse`；
- 手工写入或修补正式 evidence、manifest、报告；
- 在工具错误后重试、创建新运行或继续其他步骤。

### 3.2 File 模式

Executor 检查指定文件、配置、报告、schema 或测试行为。检查对象、允许的命令和输出文件在 prepare manifest 中固定。该模式可以使用临时 fixture，但不能修改正式运行目录、固定 Paddle checkout、CUDA 环境或项目代码，除非任务明确要求修改项目并由 Reviewer 复核。

## 4. 三个 Agent 的职责

### Executor

- 执行任务文件中的工作；
- 保存命令、退出码、结构化工具输出、run_id、evidence_id、路径和不确定项；
- 工具返回 `status=error` 或环境门禁失败时立即停止；
- 不自行改变任务范围，不把源码阅读当作正式证据。

### Reviewer

- 独立读取 Executor 日志、工具 JSON、manifest、evidence 和报告；
- 复现关键接口结果，核对状态转换、证据归属、哈希和报告一致性；
- 检查 Executor 是否误解结果或越过边界；
- 检查测试、工具契约和文档本身是否需要修复；
- 按阻断、重要、一般、建议分类，明确问题归属和最小复现方式。

### 主 Agent

- 创建并按顺序管理两个子 Agent；
- 不替子 Agent 补写日志或改写其结论；
- 结合 Reviewer 发现和工具事实作最终裁决；
- 输出面向用户的简明、翔实报告，包含执行内容、证据、限制、问题归属和后续行动。

## 5. 严格失败策略

统一入口和 Agent 工作流采用 fail-fast：

- 必需命令、配置、schema 或固定 profile 缺失时退出非零；
- 工具返回错误时停止，不自动重试；
- 运行完整性错误时停止，不创建新运行掩盖错误；
- 不自动修复运行目录或报告；
- 资料缺失保留为 gap，不能改成 `SUPPORTED_STATIC`；
- `REPORTED` 后 `next_allowed_tools` 为空，不能继续调用分析工具。

## 6. 保留与删除边界

保留：

- `plugins/paddle-phi-analyzer/scripts/phi-tool` 和全部正式 `run-*` 接口；
- 状态机、不可变 evidence、manifest、完整性校验和正式报告生成；
- 被正式运行使用的 AST/Clang 解析库和内部 `parse` 数据模型。

删除或迁移：

- ducX、`--username`、`--yolo` 等内置 Agent 启动说明和代码；
- `scripts/run-agent-acceptance-loop.sh/.py` 的旧验收专用入口；
- 公开旧 `parse` CLI 及只服务它的测试；
- 没有正式调用者的命令别名、兼容字段和过时文档；
- 生成的 `__pycache__`、临时验收缓存等非源文件。

删除前必须通过调用关系搜索和完整测试确认底层实现没有正式消费者。任何仍被 `run-source-read` 或依赖建模调用的解析实现不得删除。

## 7. 验收标准

设计实施完成后必须满足：

1. 根目录入口可以完成 `check`、`prepare`、`finalize`，且不启动任何 Agent 进程。
2. Executor 和 Reviewer 任务文件包含一致的边界、输出路径和停止条件。
3. 缺少依赖、非法状态、完整性错误和工具错误均以非零退出并停止。
4. Kernel 模式严格遵循 `next_allowed_tools`，File 模式不污染正式运行。
5. 最终摘要只记录编排事实；主 Agent 报告引用真实工具 JSON、evidence 和报告文件。
6. 仓库源码、文档和测试中不再残留 ducX 或已删除旧入口的有效引用。
7. pytest、ruff、格式检查和 compileall 全部通过。
