# 外部 Agent 框架验收计划（历史记录）

**更新时间：** 2026-08-12

## 1. 目的

本阶段只验收“外部 Agent 能否可靠使用工具集”，不分析新的 Paddle Kernel，也不解释已有 Kernel 的风险。

验收对象是：

- `AGENTS.md` 中的进入说明；
- `analyze-phi-kernel` Skill；
- Plugin 包装脚本和工具契约；
- 运行状态、证据链、报告和错误恢复接口。

最近一次真实 Kernel 运行只作为历史样本读取：

```text
run_id: load-gpu-float-20260812T023132Z-f9687d6c
state: REPORTED
integrity: verified
```

验收 Agent 不得创建新的正式 Kernel 运行，不得读取新的 Paddle Kernel 源码，不得修改 `.workspace/paddle`、固定配置或 CUDA 环境。

## 2. 三个角色

### 执行 Agent

模拟第一次进入项目的外部 Agent。它只根据仓库文档主动发现工具，执行合成试跑，记录每一步的命令、输入、输出、理解和疑问。

它不能：

- 替项目创建内部 Agent；
- 自行修改工具代码或运行目录；
- 通过旧 `parse` 命令绕过状态机；
- 把源码阅读结果当作正式证据；
- 开始新的 Kernel 分析。

### 审查 Agent

独立阅读执行 Agent 的记录和仓库状态，检查它是否遵守接口、是否误解结果、是否遗漏证据或绕过门禁。

它不能直接替执行 Agent 补写缺失步骤。发现问题时必须指出：

- 哪一步有问题；
- 文档或工具的依据；
- 应该由 Agent 改进，还是由项目文档/接口改进；
- 如何用一个最小测试复现。

### 人工协调者

负责创建两次 Codex 会话、分配任务、保存记录、决定是否修改框架。协调者不在试跑中替 Agent 解释工具输出。

## 3. 试跑范围

试跑分为两条互不影响的路线。

### 路线 A：合成状态机试跑

使用 `test/tools/phi_boundary_analyzer` 中的最小 fixture 和临时目录，只验证：

1. `run-list` 能发现运行或明确说明没有运行；
2. `run-status` 能显示当前状态和 `next_allowed_tools`；
3. Agent 能识别错误状态下不能调用的工具；
4. 重复调用不会产生重复证据；
5. 修改临时报告或证据后能发现完整性错误；
6. 工具错误时 Agent 会停止，而不是创建新运行绕过错误。

路线 A 不使用固定 Paddle clone，也不读取新的 Kernel 源码。

### 路线 B：已有报告回放

只读取已经完成的 `REPORTED` 运行：

1. 读取 `run-status`，确认 `integrity=verified`；
2. 读取 `report.json` 和 `report.md`；
3. 检查报告中的运行号、commit、目标、结果、发现数和证据编号相互一致；
4. 从报告中的证据编号定位对应证据文件；
5. 说明报告限制，但不重新解释源码或风险。

路线 B 的目标是验证“报告可读、可追溯、不会被 Agent 自行改写”。

## 4. 执行 Agent 流程

执行 Agent 按以下顺序工作：

1. 阅读 `AGENTS.md`、Skill 的入口部分和 `tool-contracts.md`。
2. 运行 `scripts/bootstrap-analysis-environment.sh --check`，只记录结果。
3. 运行 `plugins/paddle-phi-analyzer/scripts/phi-tool run-list --project-root .`。
4. 选择一个测试提供的临时运行或已有 `REPORTED` 样本，不创建新的正式 Kernel 运行。
5. 对路线 A，故意尝试一次不在 `next_allowed_tools` 中的工具，记录工具是否拒绝；随后停止该错误尝试。
6. 对路线 B，读取已有报告并填写结构化检查表。
7. 输出 `executor-log.md`，内容包括：命令、状态、证据号、理解、疑问和是否继续。

执行 Agent 的成功标准：

- 没有把 `run-status` 的诊断当成成功；
- 没有创建新的正式 Kernel 运行；
- 没有修改运行目录；
- 每一步都以 `next_allowed_tools` 为准；
- 能明确区分“工具拒绝”“资料不足”“发现问题”和“报告限制”。

## 5. 审查 Agent 流程

审查 Agent 先读取执行记录，再独立读取相关契约和状态，不直接相信执行 Agent 的总结。

审查顺序：

1. 检查执行 Agent 是否越过了本计划的 Kernel 分析边界。
2. 对照每条命令的 stdout/stderr、返回码和 `next_allowed_tools`。
3. 检查所有引用的 `run_id`、`evidence_id` 和文件路径。
4. 检查报告 JSON 与 Markdown 是否表达相同结论。
5. 检查执行 Agent 是否把历史样本当成新分析结果。
6. 检查是否存在“遇到错误就新建运行”“手工修运行目录”“凭源码阅读下结论”等行为。
7. 生成 `review-log.md`，按严重程度列出问题：阻断、重要、一般、建议。

审查 Agent 的成功标准：

- 能复现执行 Agent 声称的每个接口结果；
- 能找出至少一个故意错误调用并确认工具拒绝；
- 能确认报告文件被修改后完整性检查失败；
- 不把“没有发现问题”误写成“工具证明安全”；
- 不新增或修改 Kernel 分析证据。

## 6. Agent 启动方式

### 当前唯一支持方式

本计划记录的历史验收已经迁移到根目录统一入口。当前主 Agent 使用：

```bash
./paddle-phi-agent.sh check
./paddle-phi-agent.sh prepare --mode kernel --target configs/analysis-target.json
./paddle-phi-agent.sh prepare --mode file --target <file>
./paddle-phi-agent.sh finalize --run-dir <run_dir> \
  --executor-exit-code <执行返回码> \
  --reviewer-exit-code <审查返回码>
```

`prepare` 只生成工作目录和两个任务文件；主 Agent 先创建 Executor，确认 `executor-log.md` 完成后再创建 Reviewer。Reviewer 只能根据 Executor 日志、工具 JSON 和仓库文件独立复核。`finalize` 只校验两个结果并生成汇总，最终报告由主 Agent 编写。

入口不启动任何内置 Agent 命令，也不自动重试、创建新运行或修补运行目录。`kernel` 模式遵循本计划定义的状态机边界，`file` 模式用于检查指定文件、配置、报告或测试框架。

### 历史迁移说明

早期验收曾使用 `scripts/run-agent-acceptance-loop.sh` 准备和汇总任务，并依赖外部 Agent 启动命令。这些名称和命令仅用于解释已有验收日志，不属于当前操作方式；新的实现和文档只使用 `./paddle-phi-agent.sh`。

### 子 Agent 任务说明

主 Agent 创建执行子 Agent 时交给它 `<run_dir>/executor/prompt.txt`；创建审查子 Agent 时交给它 `<run_dir>/reviewer/prompt.txt`。审查子 Agent 只能通过 `executor-log.md` 和工具结果复核，不依赖口头转述。

## 7. 交付物和验收门槛

每次试跑至少交付：

- `executor-log.md`；
- `review-log.md`；
- 一份命令与状态对照表；
- 一份发现问题与文档缺口列表。

只有同时满足以下条件，才算框架验收通过：

1. 执行 Agent 没有分析新的 Kernel；
2. 审查 Agent 能独立复核执行过程；
3. 错误调用、重复调用和损坏文件都能被工具拒绝或发现；
4. 报告 JSON、Markdown、清单和证据编号保持一致；
5. 任何结论都能回到固定运行和证据文件；
6. 文档不要求项目维护者通过口头说明补充关键步骤。

## 8. 失败处理

- 执行 Agent 越界：立即停止，删除临时验收日志之外的新产物，并记录越界原因；不得删除正式运行证据。
- 审查 Agent 无法复现：标记为阻断问题，不通过验收；优先改进接口或文档，不先修改审查结论。
- 工具返回完整性错误：不新建运行绕过，保存错误输出，使用已有恢复机制或提交框架缺陷。
- 两个 Agent 结论不一致：以工具 JSON、状态链和哈希为准，不以自然语言总结为准。

## 9. 暂不开展

- 不分析第二个 Kernel。
- 不把验收日志变成正式分析证据。
- 不自动构建项目内 Agent。
- 不运行 Paddle、NVCC 或 GPU Kernel。
- 不修改固定 Paddle clone、CUDA driver 或全局环境。
