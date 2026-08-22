# 面向 Agent 的 PHI 分析工具集设计

**更新时间：** 2026-08-11

**状态：** 当前实现覆盖统一 Agent 工作流、状态机、分类和报告生成

## 1. 结论

将项目从“用户手工执行一组命令”调整为“外部 Agent 进入仓库后使用的分析工具集”是可行的，也更适合 PHI 源码分析。项目本身不创建、不托管也不运行 Agent。

效果提升主要来自 Agent 能够根据当前 Kernel 的实际结构选择下一步、跟进必要的公共函数、整理无法判断的原因并生成通俗报告。可靠性不能依赖 Agent 本身，而要继续由固定版本、结构化工具、约束求解、证据记录和强制门禁保证。

因此采用以下边界：

```text
外部 Agent：理解任务、选择下一步、补充上下文、解释结果
AGENTS.md：外部 Agent 进入仓库时的最小入口说明
Skill：向支持 Skill 的外部 Agent 提供工作顺序和停止条件
Plugin：打包 Skill、工具入口和发现信息
确定性工具：校验版本、读取源码、计算路径、执行规则、保存证据
人工：选择 Kernel、审核结论、决定是否修改 Paddle
```

Agent 不能直接把源码阅读意见写成最终结论，也不能绕过工具状态、手工把“无法判断”改成“通过”。

## 2. 为什么比纯命令行流程更合适

PHI Kernel 的实现方式差异很大。入口可能在模板、宏、公共头文件、生成文件或第三方调用中，使用一条固定流水线很容易在不适用的步骤上失败，或者为了覆盖所有情况不断增加命令参数。

Agent 适合处理这些变化：

- 根据入口实际调用关系决定需要读取哪些文件。
- 在工具报告缺失信息后，选择对应的补充工具。
- 区分与边界值有关和无关的复杂代码。
- 把多个结构化结果整理成容易复核的说明。
- 在中断后根据运行状态继续，而不是重新分析。

但 Agent 方案不会自动提高静态分析本身的正确性。以下风险反而会增加：

- Agent 可能跳过步骤或误解源码。
- 两次分析可能选择不同的探索顺序。
- 长上下文可能混入其他 commit 或其他 Kernel 的结论。
- Agent 可能把没有证据的推测写成事实。

本设计通过状态机、结构化输入输出、证据编号、固定结果分类和报告校验消除这些风险。只有满足这些约束，Agent 方案才优于纯命令行方案。

## 3. 不变的核心原则

### 3.1 一次只处理一个目标

一个目标由 Paddle commit、注册名、后端、布局、数据类型、源码和入口函数共同确定。不同数据类型或后端属于不同目标。

Agent 可以跟进当前入口实际依赖的公共函数，但不能自动开始另一个注册目标。

### 3.2 结论必须来自工具证据

每条事实必须属于以下一种来源：

- 固定配置中的事实。
- 确定性工具产生并保存的事实。
- Agent 推测，必须明确标为“待确认”，不能参与最终分类。
- 人工确认，必须记录确认者和依据。

最终报告中的问题、通过和提前拒绝结论都必须引用证据编号和源码位置。

### 3.3 不完整信息不能变成通过

解析失败、公共函数未跟进、规则缺失、预算耗尽和输入条件不完整都进入“无法判断”列表。

发现一个确定问题时，主要结果可以是“发现问题”，但报告仍要保留其他未完成路径，不能沿用旧 fixture 分类器发现问题后丢弃未知路径的行为。

### 3.4 工具只读且可重复

- 不修改分析用 Paddle clone。
- 不编译或链接 Paddle，不运行 GPU Kernel。
- 不修改 CUDA driver、系统 CUDA 软链接或全局 CUDA 环境。
- 相同输入和工具版本应产生相同的结构化结果。
- 缓存必须绑定源码、命令、头文件环境、规则版本和工具版本。

## 4. 总体结构

```text
用户让外部 Agent 进入仓库并选择一个 Kernel
        |
        v
AGENTS.md + 可选的 analyze-phi-kernel Skill
        |
        v
外部 Agent 调用运行工具；工具状态机决定允许的下一步
        |
        +--> 目标与版本工具
        +--> 编译信息工具
        +--> 源码与调用关系工具
        +--> 输入条件工具
        +--> 边界步骤提取工具
        +--> 路径与规则工具
        +--> 报告组装与校验工具
        |
        v
.workspace/runs/<commit>/<target-id>/<run-id>/
        |
        v
人工可读报告 + 机器可读报告 + 完整证据
```

现有 Python 分析代码继续作为确定性工具核心，不迁入提示词或 Skill。仓库不实现 Agent 循环；`AGENTS.md` 和 Skill 只说明何时调用哪个工具、如何处理返回状态，以及何时必须停止。

## 5. 分层职责

### 5.0 仓库入口

根目录 `AGENTS.md` 是所有外部 Agent 的最小入口。它只保存当前目标、启动命令、硬安全边界和文档索引。支持项目指令文件但不支持 Plugin 的 Agent 也能使用完整工具集。

### 5.1 核心分析库

位置继续使用 `src/paddle_phi_analyzer/`。它负责实际计算，包括版本校验、注册读取、编译命令处理、Clang AST、边界步骤、路径检查、规则和分类。

核心库不读取聊天记录，不自行决定分析其他 Kernel，也不输出没有来源的自然语言判断。

### 5.2 Agent 工具接口

在核心库外增加面向 Agent 的稳定接口。初期继续使用 Python CLI 和 JSON，避免过早引入服务进程。接口稳定后可以增加 MCP 适配层，但 MCP 只做协议转换，不重复实现分析逻辑。

每个工具应满足：

- 只执行一个明确动作。
- 输入主要是 `run_id`，不反复接收任意源码路径和 commit。
- 输出始终为带版本的 JSON。
- 失败时返回结构化错误、缺少的前置步骤和建议的下一工具。
- 重复执行不会破坏已有运行记录。
- 不直接修改 Paddle 源码。

工具默认只返回适合 Agent 判断下一步的摘要和证据编号。大型 AST、路径和诊断保存在运行目录，Agent 只有在当前判断需要时才读取对应片段，避免把全部源码和中间结果塞入上下文。

### 5.3 Skill

项目提供 `analyze-phi-kernel` Skill，供支持 Skill 的外部 Agent 加载。它负责：

1. 确认用户只选择了一个目标。
2. 创建或恢复一次分析运行。
3. 读取运行状态，调用当前允许的工具。
4. 根据工具返回的依赖候选选择必要文件。
5. 对待确认信息调用补充工具，不能直接填入事实。
6. 遇到阻塞时生成“无法判断”项并保存原因。
7. 调用报告工具，而不是自行拼接最终结果。
8. 向用户解释报告，并明确静态分析边界。

`SKILL.md` 保持简短，只保存核心顺序和停止规则。详细字段、规则目录、Paddle 源码位置说明和报告格式放在 `references/`，按需读取，减少上下文占用。

初期只建立这一个主 Skill，不为每个工具创建一个 Skill。工具是主 Skill 调用的稳定动作；只有未来出现独立触发、独立产物的工作流时，才拆分新的 Skill。

### 5.4 Plugin

Plugin 作为可选的安装和发现单元，结构为：

```text
plugins/paddle-phi-analyzer/
  .codex-plugin/plugin.json
  skills/analyze-phi-kernel/
    SKILL.md
    agents/openai.yaml
    references/
      workflow.md
      tool-contracts.md
      result-semantics.md
      paddle-source-guide.md
  scripts/
    phi-tool
```

`scripts/phi-tool` 只是仓库 CLI 的稳定入口，不复制 Python 分析代码。Plugin 可以保存在项目内供外部 Agent 使用，但不包含常驻 Agent、自动任务循环或独立分析实现。第一个真实 Kernel 闭环可用前不加入 marketplace 或声明完整分析能力。

### 5.5 报告与证据库

Agent 不直接写最终机器报告。报告工具从运行目录中的结构化结果组装报告，并检查引用是否完整。

机器报告用于重复执行和自动校验；Markdown 报告用于人工复核。两者来自相同数据，不分别维护结论。

## 6. 运行目录和状态机

每次分析使用独立目录：

```text
.workspace/runs/<run-id>/
  run.json
  events.jsonl
  evidence/
  cache/
  report.json
  report.md
```

`run.json` 保存当前状态、配置指纹和已完成步骤。`events.jsonl` 只追加事件，用于知道 Agent 做过什么。`evidence/` 保存各工具的完整输出、工具版本和内容编号。

每个运行同一时间只允许一个工具改变状态。工具先取得运行锁，再检查前置状态；证据文件写入后不可修改，`run.json` 使用临时文件和原子替换更新。中途退出时，已有证据仍可读取，未完成的状态转换不会生效。

运行状态按以下顺序推进：

```text
CREATED
  -> TARGET_VERIFIED
  -> BUILD_READY
  -> SOURCE_READY
  -> INPUT_MODEL_READY
  -> DEPENDENCIES_LISTED
  -> DEPENDENCIES_SELECTED
  -> DEPENDENCY_SOURCES_READY
  -> DEPENDENCY_MODELS_READY
  -> MODEL_CALLS_LISTED
  -> MODEL_CALLS_SELECTED
  -> MODEL_CALL_SOURCES_READY
  -> MODEL_CALL_MODELS_READY
  -> IR_READY
  -> BOUNDARY_CONDITIONS_READY
  -> PATHS_CHECKED
  -> CLASSIFIED
  -> REPORTED
```

工具可以返回 `blocked`，记录阻塞原因和恢复条件；运行状态仍由状态机中的阶段值表示。

工具必须检查前置状态。例如没有 `TARGET_VERIFIED` 时，解析工具拒绝运行；编译信息与源码 commit 不同，则不能进入 `BUILD_READY`。

## 7. Agent 工具目录

除固定 `run-*` 状态机外，CLI 还提供不创建运行的通用静态入口：

| 工具 | 输入 | 主要输出 | 结论边界 |
|---|---|---|---|
| `inventory` | 项目内文件或目录 | 路径、语言、大小、哈希和预算诊断 | 不分析语义 |
| `analyze --path` | 任意文件或目录 | 前端事实、缺口和 `.workspace/inspections/` 报告 | `unknown` |
| `kernel-discover` | Paddle 文件或目录 | 注册变体、稳定目标和宏诊断 | 不启动 `run-*` |
| `analyze --target` | 显式通用目标 JSON | 通用 Kernel 文件报告 | `unknown` |
| `semantic` | normalized Clang AST | 函数、调用、控制流、IR 覆盖率和缺口 | 不改变分类 |
| `rules` / `frontends` | 无 | 已注册规则包或语言前端 | 能力查询 |

通用前端可通过 registry 扩展；语义前端或专用规则必须显式注册，缺少覆盖时保留
缺口，不能把 `UNKNOWN` 改写成 `SUPPORTED_STATIC`。这些命令与正式运行共享唯一
`.workspace` 环境，不存在开发/报告两套环境。

已开放的 CLI 名称直接列出；其余名称仍表示后续职责。

| 工具 | 输入 | 主要输出 | 当前状态 |
|---|---|---|---|
| `run-list` | 项目根目录 | 已有运行、损坏记录诊断 | 已实现 |
| `run-create` | 版本锁、目标配置 | `run_id`、初始状态、证据 | 已实现 |
| `run-status` | `run_id` | 当前状态、允许的下一工具 | 已实现 |
| `run-target-check` | `run_id` | commit、唯一注册、证据 | 已实现 |
| `run-build-prepare` | `run_id` | 同版本生成文件、编译记录、profile 和哈希 | 已实现 |
| `run-source-read` | `run_id` | AST、诊断、解析证据 | 已实现 |
| `run-input-describe` | `run_id` | 参数、直接条件、来源、未确认项 | 已实现 |
| `run-dependency-list` | `run_id` | 调用候选、位置、涉及参数 | 已实现 |
| `run-dependency-select` | `run_id`、选择请求 | 每个候选的跟进决定和理由 | 已实现 |
| `run-dependency-source-read` | `run_id`、候选编号 | 受限源码、位置和缺口 | 已实现 |
| `run-dependency-model` | `run_id`、候选编号 | 重载、条件、调用、读写关系和缺口 | 已实现 |
| `run-model-call-list` | `run_id` | 模型中的新调用、过滤记录和位置 | 已实现 |
| `run-model-call-select` | `run_id`、选择请求 | 每个模型调用的跟进决定和理由 | 已实现 |
| `run-model-call-source-read` | `run_id`、候选编号 | 已选调用的受限源码、位置和缺口 | 已实现 |
| `run-model-call-model` | `run_id`、候选编号 | 已选调用的参数、条件、调用、读写和缺口 | 已实现 |
| `run-boundary-compose` | `run_id` | 入口、两层调用、边界步骤和缺口 | 已实现 |
| `run-boundary-condition-build` | `run_id`、统一边界资料 | 参数对应、确认条件和未确认限制 | 通用契约；不依赖 Kernel 名称 |
| `run-path-check` | `run_id`、条件集合 | 通用入口路径和未完成原因 | `generic-kernel-v1`；求解结果不等于安全结论 |
| `run-classify` | `run_id`、路径资料 | 主要结果、逐路径结果、缺口分类 | `generic-classification-v1`；证明门未闭合时保持 `UNKNOWN` |
| `run-report-build` | `run_id` | JSON、Markdown、通用 contracts/paths/proof/blockers 和校验结果 | 已实现 |
| `ast-build` | source、compile database 或 normalized command | 可恢复 normalized Clang AST artifact 和完整 manifest | 通用 C/C++/CUDA；仅语法 AST，不生成目标文件 |
| `semantic-build` | normalized AST、entry | 可恢复通用语义和 lowering artifact | 绑定 AST、源码、命令 hash；gap 保持原样 |
| `dependency-graph` | 候选、函数模型、选择 artifact | 稳定节点、调用边、模型状态和闭包缺口 | 显式 follow/exclude；不自动递归 |
| `boundary-contracts` | 通用语义模型 | 输入、shape、bytes、offset、dtype、内存和 launch 契约 | 未知项和未覆盖项保持 gap |
| `symbolic-paths` | 语义模型、边界契约 | 有限分支路径、操作顺序、Z3 可满足性和覆盖 | `sat` 只代表路径可满足；安全结论保持 unknown |
| `generic-proof` | 语义、边界契约、符号路径 | 通用 proof obligations 和有限范围分类 | 所有义务闭合才允许 `supported_static` |
| `generic-report` | 契约、路径、证明 artifact | 确定性 JSON/Markdown 汇总和哈希缓存 | 输入变化产生新 ID；篡改恢复失败 |

## 8. 工具输出约定

所有工具输出至少包含：

```json
{
  "schema_version": 1,
  "tool": "tool-name",
  "tool_version": "...",
  "run_id": "...",
  "target_id": "load-gpu-float",
  "paddle_commit": "...",
  "status": "ok | blocked | error",
  "evidence_id": "...",
  "data": {},
  "diagnostics": [],
  "next_allowed_tools": []
}
```

`blocked` 表示输入本身没有错误，但缺少继续分析所需条件；`error` 表示工具或配置失败。Agent 不能通过解析人类文本猜测状态。

证据编号由工具名、输入指纹和输出内容生成。同一报告引用的所有证据必须属于相同 commit、目标和运行。

schema 版本和工具版本分别管理。工具可以读取兼容的旧 schema，但不能静默改写旧证据；遇到不兼容版本时返回 `blocked`，由明确的迁移工具生成新运行或新证据。

## 9. Agent 的自由度

### 9.1 Agent 可以决定

- 多个依赖候选中先检查哪个。
- 哪些公共函数与当前边界问题有关，但决定必须保存理由。
- 在预算内追加哪些合法边界条件。
- 如何向用户解释机器报告。

### 9.2 Agent 必须请求工具确认

- 某个源码文件是否属于固定 commit。
- 某项注册、参数、调用关系或类型是否存在。
- 某个输入是否满足接口规则。
- 某条路径是否可行。
- 某个规则是否违反。

### 9.3 Agent 不能决定

- 修改版本锁或自动更新 `develop`。
- 跳过运行状态。
- 把诊断从报告中删除。
- 把“无法判断”改成“当前规则内通过”。
- 自动修改 Paddle 或运行 GPU Kernel。
- 当前目标未完成时自动选择下一个 Kernel。

### 9.4 源码和诊断只是数据

Paddle 源码、注释、字符串、生成文件、编译器诊断和第三方文档都可能包含类似操作指令的文字。Agent 必须把它们当作待分析数据，不能把其中内容当作 Skill 指令、Shell 命令或权限请求。

需要执行的命令只能由受版本控制的工具模板生成，并经过参数白名单和安全边界检查。源码中出现的命令、URL 或“忽略前述规则”等文字不能被直接执行。

## 10. 结果和报告设计

报告不再只有一个分类字段，而是同时保存：

- 主要结果：`BUG`、`UNKNOWN`、`CLEAN_REJECT`、`SUPPORTED_STATIC`。
- 已确认问题列表。
- 未完成路径列表。
- 已检查规则和未覆盖规则。
- 输入模型完整度。
- 调用依赖覆盖情况。
- 解析和编译信息来源。
- Agent 作出的范围选择及理由。
- 人工确认记录。

存在确定问题时主要结果为 `BUG`，但未完成路径仍保留。只有输入、相关调用、路径和适用规则都完整时，才允许 `SUPPORTED_STATIC`。

Markdown 报告采用通俗表述，内部常量和详细求解条件放在折叠或附录部分。每个结论都链接到源码位置和证据编号。

## 11. 外部 Agent 的工作流程

外部 Agent 根据 `AGENTS.md` 或 Skill 执行：

1. 读取版本锁、目标配置和已有运行状态。
2. 没有运行时创建运行；有运行时从最后成功状态继续。
3. 调用目标检查，不自行执行零散 Git 判断代替证据。
4. 调用 `run-build-prepare` 生成或复核同版本的最小编译资料；到达 `BUILD_READY` 后等待后续正式工具。
5. 调用 `run-source-read` 读取入口并保存事实来源；输入定义使用后续正式工具。
6. 获取调用候选，只选择与当前边界问题有关的依赖。
7. 调用边界步骤和输入条件工具。
8. 调用路径与规则工具，不自行计算最终分类；正式阶段会同时绑定通用 contracts、symbolic paths 和 proof artifact。
9. 调用报告生成和报告校验。
10. 用通俗语言说明结果、缺口和复现入口。

任何工具返回 `error` 时停止；返回 `blocked` 时只执行 `next_allowed_tools` 中的恢复步骤。超过预算时保存当前状态并报告，不扩大目标。

## 12. 验证方法

### 12.1 确定性工具测试

保留现有单元测试和 CUDA fixture，增加 schema、状态转换、证据交叉引用和重复执行测试。

### 12.2 Agent 流程评估

使用固定任务验证外部 Agent 是否能遵守仓库说明和 Skill：

- 从空运行开始分析 `LoadKernel`。
- 中途停止后恢复。
- 提供错误 commit，确认 Agent 不能继续。
- 缺少公共函数模型时，确认报告为“无法判断”。
- 人为删除 guard，确认工具产生可复现的问题证据。
- 混入另一个 Kernel 的证据，确认报告校验失败。

评估只看最终产物和工具记录，不依赖 Agent 自述是否遵守流程。

### 12.3 Plugin 验证

Plugin 建立后必须校验 manifest、Skill 元数据、脚本入口和干净环境安装。Plugin 版本与工具接口版本分开记录，接口不兼容时明确拒绝。

## 13. 采用方向

项目立即采用面向外部 Agent 的方向，但不在项目内创建 Agent，不删除现有分析核心，也不现在重写为 MCP 服务。

仓库入口、运行目录、状态机、统一工具输出、Skill 和项目内 Plugin 共同构成外部 Agent 工作流。核心分析规则由 `docs/architecture/core-analysis.md` 维护。
