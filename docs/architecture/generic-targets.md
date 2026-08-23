# 通用目标与文件清单

PaddlePhiAnalyzer 将分析对象分为 `file`、`directory` 和 `kernel` 三种目标。
目标描述位于 `frontend.target`，任意文件或目录可以先通过 `inventory` 工具生成
确定性输入，再由语言前端和规则包继续分析。

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool inventory \
  --project-root . \
  --path <file-or-directory>
```

直接生成通用报告：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool analyze \
  --project-root . \
  --path <file-or-directory>
```

清单会记录项目内相对路径、语言标签、大小、SHA256、文本行数、MIME 类型，以及
文件数量/字节预算是否耗尽。遍历不跟随符号链接目录，并跳过 Git 和工具缓存目录。
目标路径必须位于项目根目录内；超出预算返回 `status=blocked`，已经收集的条目和
诊断仍保留。

`inventory` 只负责确定性文件事实，不把文件内容直接当成安全结论。对未知语言、
二进制或无法解析的文件，通用分析会记录 `unknown`、不支持项或解析缺口。通用报告
不会编译、链接或运行目标代码，也不会把词法事实解释为边界安全证明。

## Kernel 注册发现

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool kernel-discover \
  --project-root . \
  --path <paddle-directory-or-file>
```

命令只扫描 `PD_REGISTER_KERNEL` 和 `PD_REGISTER_GENERAL_KERNEL` 的直接注册，输出
稳定 `target_id`、后端、布局、dtype、实现入口、源码位置和宏诊断。宏定义、注释、
字符串、参数不完整或预算耗尽都会保留为诊断；不会展开宏，也不会自动创建 Explorer
session。输出中的 `targets` 可以作为 `analyze --target <json>` 的显式目标输入。

当前内置前端通过以下命令查询；第三方扩展可以调用
`frontend.language_analysis.register_frontend` 注册不重叠的语言集合：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool frontends
```

已有 normalized Clang AST 可以进一步提取语义事实：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool semantic \
  --project-root . --ast <normalized-ast.json> --entry <function>
```

该命令复用函数模型和 lowering，列出调用、控制流、cast、Tensor 查询、内存操作、
CUDA launch 及 Opaque/unaccounted 节点。它只生成事实，不执行分类；lowering 不完整时
返回 `status=blocked` 并保留缺口。

生成 normalized AST artifact：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool ast-build \
  --project-root . \
  --source <project-file.cu> \
  --compile-database <build/compile_commands.json> \
  --entry <optional-function>
```

也可以传入 `normalized-command-v1` JSON 的 `--normalized-command`。命令只允许
workspace Clang 的 `-fsyntax-only` 和 JSON AST dump，不执行编译、链接或 NVCC。产物位于
`.workspace/ast-artifacts/<artifact-id>/`，包含 AST、归一化命令、诊断和
`generic-ast-manifest-v1`；manifest 同时绑定 source SHA256、源码 Git commit、输入命令
文件 SHA256、profile fingerprint、Clang 版本、AST 内容哈希和执行命令哈希。任何源文件、
输入命令、profile、AST 或诊断变化都会使恢复校验失败。

依赖闭包由显式 artifact 组装：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool dependency-graph \
  --project-root . \
  --candidate-record <dependency-candidates.json> \
  --model-record <dependency-model.json> \
  --selection-record <selection.json>
```

每个节点保留稳定候选编号、父子关系、模型 resolution 和 follow/exclude/pending 状态；
模型中的新候选只进入图并产生选择缺口，不会自动读取。模型、选择、递归环、外部边界和
缺少模型都会留下 gap。结果写入 `.workspace/dependency-graphs/<graph-id>/`，输入文件哈希和
图内容哈希共同绑定，输入变化或 artifact 篡改会拒绝恢复。

在 Explorer session 中，应优先通过 `modeling.dependency-graph` capability 组装依赖闭包：
`candidate_artifact` 必须引用候选 artifact，`model_artifacts` 和
`selection_artifacts` 分别引用函数模型和选择结果。capability 输出全局 immutable
`dependency-graph` artifact，并把所有输入 artifact 纳入 `inputs` lineage；缺失模型、
递归环或待选择候选保持为 `incomplete` gap。该路径不会读取或复用旧的 dependency bundle：

```json
{
  "candidate_artifact": "<dependency-candidates-artifact-id>",
  "model_artifacts": ["<function-model-artifact-id>"],
  "selection_artifacts": ["<selection-artifact-id>"]
}
```

将 AST lowering 持久化为语义 artifact：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool semantic-build \
  --project-root . --ast <normalized-ast.json> --entry <function>
```

`semantic-build` 输出 `.workspace/semantic-artifacts/<artifact-id>/semantic.json`，绑定 AST、
源码和命令 SHA256，并保存通用语义模型、覆盖状态和 gap。相同 AST、入口和源内容复用
稳定 ID；AST 或源码变化会拒绝恢复。

在 Explorer session 中，边界契约应通过 `analysis.boundary-contracts` capability 从
`semantic-model` artifact 生成。输入只引用 immutable artifact，输出的
`boundary-contracts` artifact 绑定语义输入、契约记录和 gap；未知输入、dtype、调用、
条件、内存或 launch 事实不会被提升为 observed：

```json
{
  "semantic_artifact": "<semantic-model-artifact-id>"
}
```

从语义模型提取边界契约：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool boundary-contracts \
  --project-root . --semantic <semantic.json>
```

契约只使用 `generic-kernel-semantic-model-v1` 的结构化字段，按输入、shape、bytes、offset、
dtype、调用、控制流、内存和 launch 记录 `observed`/`unknown` 状态、观察值、源码位置和
稳定 ID。任何未覆盖 lowering、未知输入、未解析依赖或未证明操作都会成为 gap；产物位于
`.workspace/boundary-contracts/<contract-id>/`，并绑定语义文件哈希。

从契约生成通用符号路径：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool symbolic-paths \
  --project-root . --semantic <semantic.json> \
  --contracts .workspace/boundary-contracts/<contract-id>
```

`symbolic-paths` 产物位于 `.workspace/symbolic-paths/<path-id>/`，记录每条路径的稳定 ID、
分支决策、按源码位置排序的契约操作、覆盖计数和 Z3 `sat`/`unsat`/`unknown`。求解器只
判断路径约束是否可满足，`safety` 始终为 `unknown`；未解析表达式、循环上界、契约未知、
未定位操作和路径预算都会成为 blocker。篡改语义、契约或路径记录会被恢复校验拒绝。

Explorer session 使用 `analysis.symbolic-paths` capability，并显式绑定两个上游 artifact：

```json
{
  "semantic_artifact": "<semantic-model-artifact-id>",
  "contracts_artifact": "<boundary-contracts-artifact-id>"
}
```

语义模型会额外记录 `observations.integer_operations`：每个整数算术或 integral cast 都带有
目标类型域、数学区间和 `observed`/`unknown` 状态。符号变化、narrowing、可能溢出或除数
包含零会作为 `integer-range` unknown contract 和 blocking gap 进入后续路径与 proof；不能
用更宽的目标位数替代实际范围证明。

当语义模型包含循环时，还会记录 `observations.loop_summaries`。每个摘要保留循环条件、`for`
初始化与更新、归纳变量、执行形态、有限迭代上界和 progress invariant。只有常量初值、常量
步长、方向一致且终止前后的机器整数范围可证明时，`iteration_bound`/`invariants` 才是
`observed`；动态上界、缺失控制项或溢出风险会生成 `loop-bound`/`loop-invariant` unknown
contract 和 blocking gap。symbolic paths 不展开不可控的迭代组合，只保留这些缺口和有限分支
覆盖证据，Explorer 可根据缺口动态补充范围或切换证据能力。

对于已识别的 allocation/copy memory call，`observations.memory_ranges` 会按明确的参数位置
保存 `bytes`、`offset` 和 `capacity` 三类证据。bytes 只有在参数表达式的数学范围可证明为
非负时才是 `observed`；offset 还需要显式的 offset 参数，capacity 需要 allocation、pointer
provenance 和 lifetime 证据。三类状态分别进入 `memory-bytes`、`memory-offset` 和
`memory-capacity` contracts；任何未知项都会阻塞后续 proof，不能把 bytes 参数范围当成完整
内存访问安全证明。

Launch 还会生成 `observations.launch_contracts`：正数且有范围证据的 grid/block 维度可以记录
为 `observed`，识别到的 `threadIdx`/`blockIdx`/`blockDim`/`gridDim` 等 built-in index 则保留
其源码表达式，但 index 覆盖、同步、边界关系和实际访问范围默认是 `unknown`。后续契约按
`launch-geometry`、`launch-dimension` 和 `thread-index` 分拆，不能用 launch 配置数值替代
线程安全证明。

依赖语义还会记录 `observations.dependency_closure`：节点按 internal model 或显式
`public_contract` external boundary 分类，并保留 nested targets、evidence IDs、传递状态和
递归环。缺失传递模型、未决函数契约、external contract 缺口和 cycle 都会使 closure 变为
`unknown`，进入 `dependency-closure`、`dependency-node` 和 `external-boundary` contracts；
一个 direct call 的 resolved 标志不能单独闭合整个依赖 proof obligation。

输出的 `symbolic-paths` artifact 把 semantic、contracts、solver 配置、coverage 和 gap 纳入
同一内容身份；任一上游 artifact 变化都会产生不同 lineage，而不会复用旧目录 bundle。

生成通用证明门：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool generic-proof \
  --project-root . --semantic <semantic.json> \
  --contracts .workspace/boundary-contracts/<contract-id> \
  --paths .workspace/symbolic-paths/<path-id>
```

`generic-proof` 产物位于 `.workspace/generic-proofs/<proof-id>/`，逐条绑定语义、契约和路径
manifest/record。只有语义完整、契约全部为 `observed`、路径覆盖完整且无 blocker 时，才会
在声明的有限范围内返回 `supported_static`；任何未知值或缺口都会返回 `unknown`。

Explorer session 使用 `analysis.generic-proof` capability，并显式绑定三个 immutable
artifact：

```json
{
  "semantic_artifact": "<semantic-model-artifact-id>",
  "contracts_artifact": "<boundary-contracts-artifact-id>",
  "paths_artifact": "<symbolic-paths-artifact-id>"
}
```

输出 payload 会保留每项 obligation、blocker 和完整输入 refs；`supported_static` 只表示
当前声明范围内的证据义务闭合，不代表任意输入或 GPU 运行正确。

汇总并复用 artifact 报告：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool generic-report \
  --project-root . \
  --contracts .workspace/boundary-contracts/<contract-id> \
  --paths .workspace/symbolic-paths/<path-id> \
  --proof .workspace/generic-proofs/<proof-id>
```

报告写入 `.workspace/generic-reports/<report-id>/`，包含同源 `report.json` 和
`report.md`。report ID 绑定所有输入 artifact 和 Markdown 内容，相同输入会命中缓存并
再次校验；输入或产物变化会拒绝恢复，不会静默使用旧结论。

Explorer session 使用 `report.generic-analysis` capability 生成 immutable report artifact：

```json
{
  "contracts_artifact": "<boundary-contracts-artifact-id>",
  "paths_artifact": "<symbolic-paths-artifact-id>",
  "proof_artifact": "<generic-proof-artifact-id>"
}
```

报告 payload 同时保存可读 Markdown、机器 JSON、结果和 blocker，并绑定三个输入 artifact；
报告是证据呈现层，不覆盖上游 claim/gap，也不会将 `unknown` 提升为 `supported_static`。

Explorer session 使用 `analysis.acceptance` capability 评估 proof objective：

```json
{
  "proof_artifact": "<generic-proof-artifact-id>",
  "report_artifact": "<generic-report-artifact-id>"
}
```

输出 `acceptance` artifact 的结果为 `BUG`、`CLEAN_REJECT`、`SUPPORTED_STATIC` 或 `UNKNOWN`。
这些结果都保留 obligations、blockers 和 objective IDs；只有 `SUPPORTED_STATIC` 表示当前
声明范围的义务全部闭合。未解决或相互矛盾的 evidence conflict 会产生 blocking gap，并将
原本的 `SUPPORTED_STATIC` 降为 `UNKNOWN`。
gate 会同时校验 proof 对 semantic、contracts、paths 的引用标记、content hash 和输入
lineage；任一引用不一致都属于完整性错误，不会被降级为普通未知结果。
终结 session 时显式传入 `session-finalize --acceptance-artifact <id>`，`UNKNOWN` 也可以正式
终结，不会被转换成通过。

指定 `--entry` 时，结果还包含 `generic-kernel-semantic-model-v1`，统一记录入口参数角色、
依赖调用、条件表达式、内存操作和 CUDA launch 配置。无法解析的调用、opaque 节点和未
归属节点保留在 `gaps`，未知值不会被猜测，也不会改变通用报告的 `unknown` 结果。对显式
Kernel 目标使用 `analyze --target ... --ast ...` 时，工具默认使用目标中的 `entry`，并
拒绝不一致的入口。

模型中的依赖带有稳定 `candidate_id`，可供后续依赖读取阶段继续跟进；`inputs` 和
`observations` 明确列出 shape 查询、字节数、偏移和 dtype 的观察状态。当前仅能从 AST/IR
确认的事实标记为 `observed`，其余标记为 `unknown` 并说明缺少的绑定条件。

通用 Kernel 现在使用 `generic-static-proof-v1` 证明门。它不是 Kernel 专用规则：只有
完整绑定的 AST/源文件/命令、完整 lowering、无未解析依赖、无未覆盖分支、无未证明 cast、
内存或 launch 操作时，才会把有限范围的入口局部结论标为 `supported_static`。该结论的
范围是“没有未建模边界操作”，不是“任意输入下整个 Kernel 正确”；任一证明义务失败都
返回 `unknown` 并列出 blocker。

## 规则包

`analysis.rules` 注册文件和 Kernel 规则包。每个规则包声明稳定编号、分类器、适用
目标和 `SUPPORTED_STATIC` 门禁。当前规则可通过以下命令查询：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool rules
```

路径和分类 bundle 根据目标从注册表取得规则，而不是在运行时状态机中判断函数名。
`generic-file-v1` 和 `generic-kernel-v1` 是当前唯一内置目标规则；Kernel 的
`generic-static-proof-v1` 证明门只按通用 artifact 和契约工作，不识别具体 Kernel 名称。
没有唯一适用规则或通用证明义务未闭合时工具返回错误或 `unknown`，不能退回其他规则并生成安全结论。
