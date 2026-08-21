# Agent 工具接口

## Agent 编排约束

根目录 `./paddle-phi-agent.sh` 是唯一 Agent 编排入口。它提供 `check`、`prepare` 和 `finalize`，只生成工作目录、Executor/Reviewer 任务文件和汇总输出；它不启动 Agent，也不解释 Kernel 结论。主 Agent 必须先创建 Executor，再创建 Reviewer，最后依据工具 JSON、证据和两份日志出具最终报告。

入口支持 `kernel` 和 `file` 两种模式。`kernel` 模式严格推进本文件定义的 `run-*` 状态机；`file` 模式检查指定文件、配置、报告或测试行为。两种模式都要求记录命令、返回码、状态和相关证据编号。

缺少必需依赖、工具返回错误、状态不允许或完整性校验失败时，Agent 必须立即停止并保留错误输出。不得自动重试、创建新运行掩盖问题、修改运行目录或用其他命令替代正式工具。

## 调用方式

在仓库根目录执行：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool <command> [arguments]
```

包装脚本调用仓库中的 Python 包。只有 Plugin 目录不在源码仓库内时，才设置 `PADDLE_PHI_ANALYZER_ROOT`。

成功时向 stdout 写一个 JSON 对象并返回 0。工具失败时向 stderr 写一个 JSON 错误对象并返回 2。参数格式本身错误时可能输出 argparse 文本，因为此时还没有形成有效的工具调用。

## 通用静态入口

通用入口与正式 `run-*` 状态机共享 workspace 环境，但不创建 Kernel 运行、不读取
`.workspace/paddle` 之外的新版本，也不执行编译或 GPU。它们适合检查任意项目内文件、
目录和显式 Kernel 目标：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool inventory \
  --project-root . --path <file-or-directory>
plugins/paddle-phi-analyzer/scripts/phi-tool analyze \
  --project-root . --path <file-or-directory>
plugins/paddle-phi-analyzer/scripts/phi-tool kernel-discover \
  --project-root . --path <paddle-directory-or-file>
plugins/paddle-phi-analyzer/scripts/phi-tool analyze \
  --project-root . --target <target-descriptor.json>
plugins/paddle-phi-analyzer/scripts/phi-tool rules
plugins/paddle-phi-analyzer/scripts/phi-tool frontends
plugins/paddle-phi-analyzer/scripts/phi-tool semantic \
  --project-root . --ast <normalized-ast.json> --entry <function>
plugins/paddle-phi-analyzer/scripts/phi-tool ast-build \
  --project-root . --source <file.cu> \
  --compile-database <build/compile_commands.json> --entry <function>
plugins/paddle-phi-analyzer/scripts/phi-tool semantic-build \
  --project-root . --ast <normalized-ast.json> --entry <function>
plugins/paddle-phi-analyzer/scripts/phi-tool dependency-graph \
  --project-root . --candidate-record <dependency-candidates.json> \
  --model-record <dependency-model.json> \
  --selection-record <selection.json>
plugins/paddle-phi-analyzer/scripts/phi-tool boundary-contracts \
  --project-root . --semantic <semantic.json>
plugins/paddle-phi-analyzer/scripts/phi-tool symbolic-paths \
  --project-root . --semantic <semantic.json> \
  --contracts .workspace/boundary-contracts/<contract-id>
plugins/paddle-phi-analyzer/scripts/phi-tool generic-proof \
  --project-root . --semantic <semantic.json> \
  --contracts .workspace/boundary-contracts/<contract-id> \
  --paths .workspace/symbolic-paths/<path-id>
plugins/paddle-phi-analyzer/scripts/phi-tool generic-report \
  --project-root . \
  --contracts .workspace/boundary-contracts/<contract-id> \
  --paths .workspace/symbolic-paths/<path-id> \
  --proof .workspace/generic-proofs/<proof-id>
```

`inventory` 返回路径、语言、大小、SHA256、行数和预算诊断。`kernel-discover` 扫描
直接 `PD_REGISTER_KERNEL` 注册并返回 `data.targets`；它不展开宏，也不启动正式运行。
`analyze` 把清单交给已注册语言前端，生成 `.workspace/inspections/<inspection-id>/`
下的 `inventory.json`、`analysis.json`、`report.json`、`report.md` 和 `manifest.json`。
报告会核对源文件 hash、artifact hash、manifest 和 Markdown 同源关系，源文件变化或
篡改都返回错误。通用规则的 `result` 固定为 `unknown`，`supported_static_gate.eligible`
固定为 `false`；词法事实、解析失败和未覆盖语义必须分别保留，不能解释为安全证明。
`semantic` 消费已经生成的 normalized Clang AST，提取函数定义、调用、控制流、cast、
Tensor 查询、内存操作、CUDA launch 和 IR lowering 覆盖率；它不重新编译源码，也不
改变分类结果。缺少入口、Opaque 或 unaccounted 节点会保留为 gap。

`ast-build` 只接受项目内 C/C++/CUDA 源码和 compile database，或者
`normalized-command-v1` JSON。它将命令归一化为 workspace Clang 的
`-fsyntax-only`/JSON AST 调用，拒绝代码生成、链接、未处理参数和项目外 include。产物
保存在 `.workspace/ast-artifacts/<artifact-id>/`，包含 `ast.json`、
`normalized-command.json`、诊断和 `generic-ast-manifest-v1`。manifest 绑定源码 SHA256、
Git commit、命令输入文件 SHA256、profile fingerprint、Clang 版本、AST 内容哈希和执行
命令哈希；恢复时任一输入或产物变化都会失败。

`semantic-build` 读取已经校验的 normalized AST，运行通用 AST/IR lowering，并输出
`.workspace/semantic-artifacts/<artifact-id>/semantic.json` 和 manifest。语义记录绑定 AST、
源码和命令 SHA256，保存 `generic-kernel-semantic-model-v1`、覆盖率和所有 gap；相同输入
复用稳定 artifact ID，AST 或源码变化会拒绝恢复。

`dependency-graph` 只读取显式候选、函数模型和选择记录，输出
`.workspace/dependency-graphs/<graph-id>/`。每个节点保留稳定 candidate ID、父子边、模型
resolution 和 follow/exclude/pending 状态；模型产生的新候选不会被隐式跟进。缺少选择、
缺少模型、外部边界或递归环都保留为 gap，输入文件和图内容哈希用于恢复校验。

`boundary-contracts` 只读取通用语义模型，输出
`.workspace/boundary-contracts/<contract-id>/`。契约按输入、shape、bytes、offset、dtype、
调用、控制流、内存和 launch 分类，保存 observed/unknown 状态、观察值、位置和稳定 ID；
未覆盖 lowering、未知输入、未解析依赖或未证明操作均产生 gap，不自动生成安全结论。

`symbolic-paths` 只读取语义模型和已校验的边界契约，输出
`.workspace/symbolic-paths/<path-id>/`。它按条件的笛卡尔积生成有限路径，记录条件、操作
顺序、源码位置、覆盖计数和 Z3 结果。`solver_result=sat` 只表示当前约束可满足，路径的
`safety` 固定为 `unknown`；循环上界、分支证据、契约 unknown、路径预算和上游 gap 都会
保留为 blocker。语义、契约 manifest/record、路径 record 和稳定 ID 在恢复时逐项校验。

`generic-proof` 读取三类 artifact，输出 `.workspace/generic-proofs/<proof-id>/`。它按语义
完整性、契约 observed 状态和路径覆盖逐条生成 `generic-static-proof-v1` obligations；
所有义务闭合时才会输出有限范围的 `supported_static`，否则输出 `unknown` 并列出 blocker。
该结论不代表任意输入下的完整功能正确性，也不依赖 Kernel 名称规则。

`generic-report` 读取三类已校验 artifact，输出 `.workspace/generic-reports/<report-id>/` 的
`report.json`、`report.md` 和 manifest。report ID 由输入内容和 Markdown 哈希决定；相同输入
会直接复用并重新校验已有目录，输入变化自然产生新 ID，篡改会失败。报告逐条展示契约、
路径、proof obligation、逐路径 `solver_result`/`safety` 和 blocker。

提供 `--entry` 时，`data` 还包含 `kernel_model`，格式为
`generic-kernel-semantic-model-v1`。该模型只汇总已 lowering 的 IR 事实：入口参数角色、
依赖调用、条件、内存操作和 launch 配置。未解析调用和无法结构化的节点进入模型及外层
`gaps`；模型的 `coverage.unknown_values_are_preserved` 固定为 true，不能据此生成
`SUPPORTED_STATIC`。对应契约为：

- `schemas/phi-boundary/analysis/generic-kernel-semantic-model-v1.schema.json`
- `schemas/phi-boundary/frontend/normalized-command-v1.schema.json`
- `schemas/phi-boundary/frontend/generic-ast-manifest-v1.schema.json`
- `schemas/phi-boundary/analysis/generic-semantic-manifest-v1.schema.json`
- `schemas/phi-boundary/analysis/generic-boundary-contract-manifest-v1.schema.json`
- `schemas/phi-boundary/analysis/generic-symbolic-path-manifest-v1.schema.json`
- `schemas/phi-boundary/analysis/generic-proof-manifest-v1.schema.json`
- `schemas/phi-boundary/reporting/generic-report-manifest-v1.schema.json`

依赖记录包含稳定 `candidate_id`，`inputs`/`observations` 记录 shape、bytes、offset 和
dtype 的 `observed`/`unknown` 状态，后续依赖阶段只能沿这些候选继续读取，不能把 unknown
转换为已证明条件。

通用 Kernel 的 `supported_static_gate` 由 `generic-static-proof-v1` 生成。它只证明
`entry-local-no-unmodeled-boundary-operations` 范围：所有 hash、语义覆盖、依赖、控制流、
cast、memory 和 launch 义务必须满足。该门不是特定 Kernel 规则；任一 blocker 存在时，
`result` 保持 `unknown`。契约文件为：

- `schemas/phi-boundary/analysis/generic-static-proof-v1.schema.json`

机器契约位于：

- `schemas/phi-boundary/frontend/target-descriptor-v1.schema.json`
- `schemas/phi-boundary/frontend/inventory-v1.schema.json`
- `schemas/phi-boundary/frontend/kernel-discovery-v1.schema.json`
- `schemas/phi-boundary/analysis/generic-analysis-v1.schema.json`
- `schemas/phi-boundary/reporting/generic-file-report-v1.schema.json`
- `schemas/phi-boundary/reporting/generic-inspection-manifest-v1.schema.json`
- `schemas/phi-boundary/analysis/clang-semantic-facts-v1.schema.json`
- `schemas/phi-boundary/analysis/generic-kernel-semantic-model-v1.schema.json`

## 通用外层结构

运行工具返回：

```json
{
  "schema_version": 1,
  "tool": "run-status",
  "tool_version": "0.1.19",
  "run_id": "...",
  "target_id": "load-gpu-float",
  "paddle_commit": "...",
  "status": "ok",
  "data": {},
  "diagnostics": [],
  "next_allowed_tools": [],
  "evidence_id": null
}
```

机器可读定义位于：

- `schemas/phi-boundary/runtime/tool-result-v1.schema.json`
- `schemas/phi-boundary/runtime/run-record-v1.schema.json`
- `schemas/phi-boundary/frontend/header-profile-lock-v1.schema.json`
- `schemas/phi-boundary/frontend/build-manifest-v1.schema.json`
- `schemas/phi-boundary/frontend/source-manifest-v1.schema.json`
- `schemas/phi-boundary/modeling/input-manifest-v1.schema.json`
- `schemas/phi-boundary/modeling/dependency-manifest-v1.schema.json`
- `schemas/phi-boundary/modeling/dependency-selection-request-v1.schema.json`
- `schemas/phi-boundary/modeling/dependency-selection-manifest-v1.schema.json`
- `schemas/phi-boundary/modeling/dependency-source-manifest-v1.schema.json`
- `schemas/phi-boundary/modeling/dependency-model-manifest-v1.schema.json`
- `schemas/phi-boundary/modeling/model-call-manifest-v1.schema.json`
- `schemas/phi-boundary/modeling/model-call-selection-request-v1.schema.json`
- `schemas/phi-boundary/modeling/model-call-selection-manifest-v1.schema.json`
- `schemas/phi-boundary/modeling/model-call-source-manifest-v1.schema.json`
- `schemas/phi-boundary/modeling/model-call-model-manifest-v1.schema.json`
- `schemas/phi-boundary/analysis/boundary-manifest-v1.schema.json`
- `schemas/phi-boundary/analysis/boundary-conditions-manifest-v1.schema.json`
- `schemas/phi-boundary/analysis/path-manifest-v1.schema.json`
- `schemas/phi-boundary/analysis/classification-manifest-v1.schema.json`
- `schemas/phi-boundary/reporting/report-manifest-v1.schema.json`
- `schemas/phi-boundary/reporting/report-v1.schema.json`

只有跨运行查询，或在读取运行前发生错误时，`run_id`、`target_id` 和 `paddle_commit` 才能为 null。

`evidence_id` 是证据内容按固定 JSON 格式计算出的 SHA256 编号，计算时不包含编号字段本身。只读发现、状态查询和错误没有证据，因此该字段为 null。不能编造证据编号，也不能把证据复制到另一个运行。

## 命令

### 列出运行

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-list --project-root .
```

返回按创建时间排列的 `data.runs`。必须先执行该命令，以便恢复已有运行。

损坏或未完成的运行目录会出现在 `diagnostics` 中，外层 `status` 为 `blocked`。此时 `run-create` 会拒绝继续，避免新运行掩盖旧上下文；应先检查该目录，而不是由 Agent 自动删除。

### 创建运行

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-create \
  --source-lock configs/paddle-source.lock.json \
  --target configs/analysis-target.json \
  --project-root .
```

该命令保存两个配置的哈希，并创建：

```text
.workspace/runs/<run-id>/
  run.json
  events.jsonl
  evidence/
```

初始状态为 `CREATED`。创建运行不代表 Paddle 工作区已经通过检查。

相同配置哈希、目标和 commit 已有运行时，命令拒绝重复创建并返回已有 `run_id`。先使用 `run-status` 恢复；并发创建也只会成功一次。

### 查询状态

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-status \
  --run-id <run-id> \
  --project-root .
```

该命令不修改状态。只能根据 `next_allowed_tools` 选择下一步，不能仅根据文档推测尚未开放的工具。

`data.integrity=verified` 表示当前配置哈希、目标和 commit、证据内容编号、证据归属、事件顺序及最终状态一致。`evidence_count` 和 `event_count` 应相同。任何一项不一致都会返回错误，不得绕过或自动修补。

运行工具返回错误时，当前工作流立即停止；`run-list` 仅可由主 Agent 或 Reviewer 在后续调查中显式调用，用于重新确认真实状态，不能据此继续原流程或绕过错误。

### 检查目标

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-target-check \
  --run-id <run-id> \
  --project-root .
```

该命令检查配置哈希、官方仓库地址、分支、commit、浅 clone 状态、Paddle 工作树、源码文件，以及唯一注册和入口匹配。成功后进入 `TARGET_VERIFIED` 并写入不可变证据。重复执行不会重复写状态事件，但会重新检查当前 Paddle 工作树。

### 准备编译资料

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-build-prepare \
  --run-id <run-id> \
  --project-root .
```

该命令在 `TARGET_VERIFIED` 之后的已开放状态运行。它从固定 commit 的 `framework.proto` 生成当前目标缺少的头文件，并在运行目录写入最小编译记录、profile 信息和输入/产物哈希。它不调用 Clang、NVCC、CMake 或 Ninja，不生成目标文件，也不修改 Paddle。复查不会让已经到达的后续状态倒退。

成功后进入 `BUILD_READY`。重复执行会重新核对已有资料；文件、源码、proto、profile 或 commit 发生变化时返回错误，不会覆盖旧资料。

生成目录：

```text
.workspace/runs/<run-id>/build/
  generated/
  compile_commands.json
  build.ninja
  .phi-boundary-build-commit
  build-manifest.json
```

### 读取入口源码

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-source-read \
  --run-id <run-id> \
  --project-root .
```

该命令在 `BUILD_READY` 之后的已开放状态运行。它使用构建资料中的规范化 Clang 命令，读取目标入口的结构化 AST；同时保存解析记录、Clang 诊断和所有输入/产物哈希。它不生成目标文件、不链接、不运行 GPU。复查不会让已经到达的后续状态倒退。

成功后进入 `SOURCE_READY`。源码读取只能通过该正式运行工具完成。

### 描述输入

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-input-describe \
  --run-id <run-id> \
  --project-root .
```

该命令在 `SOURCE_READY` 或 `INPUT_MODEL_READY` 状态运行。它只读取已经保存的入口 AST 和固定 Paddle 源码，记录参数名称、类型、用途、源码位置、直接条件和使用位置。条件来源分为接口定义、函数分支和函数检查；工具没有发现直接条件时会保留未确认项，不会自行补成合法输入。

成功后进入 `INPUT_MODEL_READY`，资料位于 `.workspace/runs/<run-id>/input-model/`。当前真实目标记录 6 个参数，其中 5 个与边界输入直接有关；`file_path`、`shape` 和 `load_as_fp16` 仍有未确认条件。

### 列出依赖候选

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-dependency-list \
  --run-id <run-id> \
  --project-root .
```

该命令只在 `INPUT_MODEL_READY` 状态运行。它从同一入口 AST 列出直接构造和调用，合并同名调用位置，并记录涉及的入口参数。宏展开产生的错误处理内部调用不会作为依赖候选。

输出中的候选一律为 `relevance=unreviewed`，并返回 `selection_status=awaiting_agent_selection`。成功后进入 `DEPENDENCIES_LISTED`。候选事实和范围选择分开保存，列出候选本身不表示已经决定相关性。

### 提交依赖范围

先在 `.workspace/requests/` 中准备符合 `dependency-selection-request-v1.schema.json` 的 JSON。请求必须绑定当前 `run_id`、目标、commit、最近一次 `run-dependency-list` 的 `evidence_id` 和依赖 manifest 哈希；`decisions` 必须恰好覆盖全部候选。每项使用 `follow` 或 `exclude`，并填写非空理由。

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-dependency-select \
  --run-id <run-id> \
  --selection-file .workspace/requests/<name>.json \
  --project-root .
```

工具拒绝其他目录中的请求、未知或重复候选、漏选、空理由、跨运行证据和变化后的 manifest。成功后进入 `DEPENDENCIES_SELECTED`，并在运行目录保存规范化选择及请求内容哈希。该状态只表示分析范围已经记录，不表示被选依赖已完成分析。

### 读取一个依赖的源码资料

从 `dependency-selection.json` 中取得选择为 `follow` 的候选编号，每次只提交一个：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-dependency-source-read \
  --run-id <run-id> \
  --candidate-id <dep-id> \
  --project-root .
```

工具只接受当前运行中已选择为 `follow` 的编号。它从调用位置开始，逐层检查本地 include；找到同名声明后停止扩大范围，再检查同名实现文件和当前后端目录。工具不会全仓库搜索、编译 Paddle 或读取其他 commit。

每项资料记录原文件路径、行号、完整文件哈希、保存片段哈希和查找方法。结果含义：

- `source_captured`：已保存声明或定义；是否允许有限展开由 `dependency-source.json` 的 `expansion.mode` 决定。
- `external_contract`：实现不在 Paddle 中，工具按稳定的公开接口记录参数和边界行为，不展开运行库内部实现。
- `external_boundary`：没有可用公开接口模型的外部实现，只记录边界职责和缺口。
- `unresolved`：受限范围内没有找到定义，必须保留明确缺口。

`inline_allowed` 只表示定义足够小，可以进入后续分析，不表示逻辑已通过。`separate_analysis_required` 是现有资料中的兼容名称，实际含义是“需要在当前运行中建立独立依赖节点”；它不允许创建另一个 Kernel 目标。所有 `follow` 候选完成后进入 `DEPENDENCY_SOURCES_READY`。

### 建立一个依赖模型

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-dependency-model \
  --run-id <run-id> \
  --candidate-id <dep-id> \
  --project-root .
```

工具只接受当前运行中已完成源码读取的 `follow` 候选。它使用固定 Clang、CUDA 头文件和入口编译资料；独立 `.cc` 与 `.cu` 会采用记录在资料中的受控语言模式，不修改 Paddle，也不生成目标文件。

每个结果绑定最近一次已审计的源码证据，并保存解析命令、命令指纹、AST、诊断和哈希。`functions` 分开记录重载或模板实例，包括参数、条件、返回、直接调用和对象读写关系。`new_dependency_candidates` 只是后续范围选择的输入，当前不能自动跟进。`gaps` 中的解析或降级缺口会继续阻止 `SUPPORTED_STATIC`。

结果含义：

- `modeled`：已建立模型，且当前降级器没有留下缺口。
- `modeled_with_gaps`：已建立可用模型，但仍有不支持的语法或其他明确缺口。
- `gap_recorded`：无法建立函数模型，例如未登记公开行为的外部实现；缺口已保存。

所有 `follow` 候选都有模型或明确缺口后进入 `DEPENDENCY_MODELS_READY`。该状态不是分析结论。

### 列出模型中的新调用

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-model-call-list \
  --run-id <run-id> \
  --project-root .
```

该命令汇总所有最新依赖模型的 `new_dependency_candidates`。同一父依赖中的同名调用合并为一个选择项，并保留全部源码位置、模型编号、调用次数和解析状态。编译器内建、错误文字处理、对象移动和语言运算符不会作为待选项，但会在 `filtered_calls` 中保存数量、分类和原因。

输出同时绑定每个依赖模型的证据编号、manifest 和记录哈希。成功后进入 `MODEL_CALLS_LISTED`。`selection_status=awaiting_agent_selection` 表示还没有决定后续范围，不表示候选相关或无关。

### 提交模型调用范围

先按 `model-call-selection-request-v1.schema.json` 在 `.workspace/requests/` 中准备请求。请求必须绑定当前 `run_id`、目标、commit、最近一次 `run-model-call-list` 的 `evidence_id` 和候选 manifest 哈希；`decisions` 必须恰好覆盖全部 `mcall-...` 候选，并为 `follow` 或 `exclude` 填写非空理由。

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-model-call-select \
  --run-id <run-id> \
  --selection-file .workspace/requests/<name>.json \
  --project-root .
```

工具拒绝漏选、未知或重复编号、空理由、跨运行证据和变化后的候选资料。成功后进入 `MODEL_CALLS_SELECTED`。该状态只保存允许后续跟进的范围，不会自动递归展开调用。

### 读取一个已选模型调用的源码

从模型调用选择文件中取得 `follow` 的 `mcall-...` 编号，每次只提交一个：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-model-call-source-read \
  --run-id <run-id> \
  --candidate-id <mcall-id> \
  --project-root .
```

工具拒绝排除项、未知编号和状态跳步。它从当前调用位置开始，只检查相关头文件、同名实现文件和当前后端目录；保存查找过的路径、原文件哈希、定义位置、源码片段和未确认项。一次调用只处理一个候选，重复执行会核对并复用相同资料。

`source_captured` 表示找到了 Paddle 中的定义，`external_contract` 表示使用已登记的标准库公开行为，`external_boundary` 表示实现不在当前 Paddle 范围，`unresolved` 表示仍需补充明确位置。这些结果都不是安全结论。所有 `follow` 项完成后进入 `MODEL_CALL_SOURCES_READY`。

### 建立一个模型调用的函数模型

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-model-call-model \
  --run-id <run-id> \
  --candidate-id <mcall-id> \
  --project-root .
```

工具只接受已有源码资料的 `follow` 候选，并绑定该候选最新的源码证据。找到定义时，它复用固定 Clang、CUDA 头文件和入口编译资料，保存参数、条件、返回、直接调用、对象读写、AST 和诊断；外部边界、只找到声明或解析失败时保存明确缺口。

`modeled`、`modeled_with_gaps` 和 `gap_recorded` 的含义与首轮依赖模型相同。模型中的 `new_dependency_candidates` 只是后续资料，不允许在当前阶段自动跟进。所有 `follow` 项完成后进入 `MODEL_CALL_MODELS_READY`。

### 连接统一边界资料

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-boundary-compose \
  --run-id <run-id> \
  --project-root .
```

工具只接受 `MODEL_CALL_MODELS_READY`。它连接入口、已选首轮依赖和已选模型调用，保存入口条件、函数条件、返回、参数读写、调用位置和全部已有缺口。每个范围节点及上游模型都绑定证据编号和文件哈希，重复执行会重新核对相同资料。

`readiness=with_gaps` 表示资料已连接，但仍有未解决项。当前工具不会根据函数名猜测调用实参与被调参数的对应关系，也不会继续展开模型中的新调用。输出的 `classification` 固定为 `null`；到达 `IR_READY` 只表示统一资料就绪，不表示路径已检查或结果安全。

### 建立边界条件资料

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-boundary-condition-build \
  --run-id <run-id> \
  --project-root .
```

工具只接受 `IR_READY`。它按函数名、文件、行、列和参数数量在已经固定的 AST 中定位调用，分别保存成员调用的接收对象和普通实参，再与函数模型参数逐项对应。同一位置仍有不同解释时保存 `ambiguous`；缺少函数模型时保存 `arguments_only`，两者都不会被当作完整对应。

产物位于 `.workspace/runs/<run-id>/boundary-conditions/`。`confirmed` 表示源码中的数据流、检查或函数模型已确认；`unresolved` 表示资料仍不足；`missing_guard` 表示固定源码明确没有所需检查，后续分类会把它转为发现。`classification` 固定为 `null`。

### 检查主要路径

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-path-check \
  --run-id <run-id> \
  --project-root .
```

工具只接受 `BOUNDARY_CONDITIONS_READY`，Kernel 目标统一使用 `generic-kernel-v1`，不按
函数名选择规则。产物位于 `.workspace/runs/<run-id>/paths/`。它使用 Z3 检查通用入口路径的
条件是否可满足，并按 artifact 中的操作和边界证据保存稳定 ID；不会生成任何固定 Kernel
场景或安全结论。

`solver_result=sat` 只表示路径条件不互相冲突，不表示操作成功或路径安全。通用路径的
`outcome` 默认是 `unknown`，必须带 `blocking_gap_ids`；只有后续证明门闭合才能改变结果。
资料原样保留边界条件阶段的全部缺口，并新增 `generic-path-safety-unproven` 作为通用证明
阻塞项；不会自行补成通过。`classification` 固定为 `null`。

### 综合路径结果

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-classify \
  --run-id <run-id> \
  --project-root .
```

工具只接受 `PATHS_CHECKED`，规则名称为 `path-classification-v1`。产物位于 `.workspace/runs/<run-id>/classification/`，包含 `classification.json` 和清单。工具会核对路径资料的哈希和证据编号，逐条保存 `path_assessments`，并分别保存提前拒绝、确定问题和仍无法判断的路径。

分类工具可以把 `boundary-condition-missing-guard` 转成 `findings` 和 `BUG` 路径；普通缺口仍产生 `UNKNOWN`。只存在提前拒绝路径时可以得到 `CLEAN_REJECT`。`SUPPORTED_STATIC` 的门禁仍未开放。确定问题和资料缺口分开保存，不能把缺口当作问题，也不能把问题降回缺口。

## `run-report-build`

输入：`--run-id <id>`。

只接受完整性已验证的 `CLASSIFIED` 运行。工具读取正式分类，不重新分析或修改结论，在 `.workspace/runs/<run-id>/report/` 生成：

- `report.json`：面向外部 Agent 和后续工具的结构化报告；
- `report.md`：由相同数据生成的通俗报告；
- `report-manifest.json`：绑定分类证据、分类资料和两个报告文件的哈希。

成功后状态进入 `REPORTED`，不再允许其他分析工具。修改任一报告文件后，`run-status` 必须返回完整性错误。

## 当前状态机

```text
CREATED -> TARGET_VERIFIED -> BUILD_READY -> SOURCE_READY
        -> INPUT_MODEL_READY -> DEPENDENCIES_LISTED
        -> DEPENDENCIES_SELECTED -> DEPENDENCY_SOURCES_READY
        -> DEPENDENCY_MODELS_READY -> MODEL_CALLS_LISTED
        -> MODEL_CALLS_SELECTED -> MODEL_CALL_SOURCES_READY
        -> MODEL_CALL_MODELS_READY -> IR_READY
        -> BOUNDARY_CONDITIONS_READY -> PATHS_CHECKED -> CLASSIFIED -> REPORTED
```

创建运行后只允许 `run-target-check`，后续只调用 `next_allowed_tools`。到达 `DEPENDENCIES_SELECTED` 后允许 `run-dependency-source-read`；到达 `DEPENDENCY_SOURCES_READY` 后允许 `run-dependency-model`；到达 `DEPENDENCY_MODELS_READY` 后允许列出并选择模型调用；到达 `MODEL_CALLS_SELECTED` 后允许逐项读取已选调用源码；到达 `MODEL_CALL_SOURCES_READY` 后允许逐项建立函数模型；到达 `MODEL_CALL_MODELS_READY` 后只允许连接统一边界资料；到达 `IR_READY` 后只允许建立边界条件资料；到达 `BOUNDARY_CONDITIONS_READY` 后只允许检查路径；到达 `PATHS_CHECKED` 后只允许分类。首轮没有 `follow` 候选时，仍会生成空的模型调用候选，并要求提交空选择以形成完整证据。

到达 `CLASSIFIED` 后只允许调用 `run-report-build`，进入 `REPORTED` 后停止。
