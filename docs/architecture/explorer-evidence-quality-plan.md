# Explorer Evidence Quality Plan

## 目标

7.1-7.7 已把注册变体、跨函数类型、整数范围、循环、内存、launch 和依赖闭包的未知事实
纳入 semantic/boundary/path artifact。下一阶段的重点不是再增加一个固定步骤，而是让
Explorer 能用小接口读取证据、定位缺口、补充证据并解释选择。

外部 seam 仍然是 Explorer session。runtime 只验证 capability interface、policy、lineage、
artifact identity 和状态迁移；它不创建 Planner、Executor、Reviewer 或隐藏 retry loop。

## 设计树

### 已确定的根决策

1. **谁决定下一步**：Explorer。任何 capability 可以被跳过、重试、替换或并行选择；运行时
   不按名称推导下一步。
2. **什么可以改变 session**：只有显式 capability result 通过 runtime transaction 才能追加
   artifact、claim、gap、event 或 scope mutation；证据查询只能读。
3. **什么算作未知**：缺少输入、动态范围、冲突、未解析调用、外部契约缺失和预算截断都
   保留为 gap。解释文本不能覆盖 gap，也不能把 `resolved` direct call 解释成闭合闭包。
4. **如何验收**：每阶段必须有 focused fixture、全仓门禁、显式选择的 Paddle target smoke、
   acceptance artifact 绑定和干净工作区；smoke fixture 不是默认 target 或 objective；`UNKNOWN` 是有效终态。

### 后续阶段

#### 8.1 Evidence inspection seam

新增只读 evidence query capability：按 artifact kind、claim/gap code、source location、
lineage 和 session event 查询已提交资料。结果必须引用原 artifact hash，不复制或改写证据。
验收重点是查询过滤的确定性、越权 artifact 阻断、空结果仍可解释，以及一次 capability
invocation 内不产生 mutation。

当前实现约束：`evidence.inspect` 是 `persistence=receipt` 的只读 capability。runtime 在
调用前构造经过 session audit 和 artifact lineage 校验的 committed-evidence snapshot，handler
只能返回 `CapabilityResult.observations`，不会追加 event、artifact、claim、gap 或 scope
mutation。receipt 的 `committed=false` 且 `event_id=null` 是稳定的只读信号。

查询参数为 `artifact_kind`、`artifact_id`/`artifact`、`gap_code`、`location`（或
`source_location`）、`lineage_input`/`input_ref`、`event_id` 和 `limit`。artifact 过滤结果
携带原始 `ArtifactRef`（包括 content SHA256 和 inputs）及其 session event IDs；claim、gap、
event 结果携带各自的原始 graph node。所有 ID 必须来自当前 session 的已提交输出或事件，
否则返回 `evidence-artifact-unauthorized`/`evidence-event-unauthorized`，不产生任何持久化
副作用。合法但没有匹配项返回 `status=ok`、空 observations 和
`evidence-query-empty` diagnostic。

#### 8.2 Gap recovery contracts

把 gap 统一扩展为结构化 recovery obligation：缺口原因、所需证据形态、可尝试的 capability
契约和不可接受的猜测。runtime 只校验字段；Explorer 决定是否满足 obligation、调用哪项
能力以及何时停止。验收要求 unknown gap 在 semantic、boundary、path、proof、report 和
acceptance 全链路保持稳定 ID。

当前实现使用 `RecoveryObligation` 和 `RecoveryCapability` 两层 immutable contract。每个
obligation 必须声明 `reason`、`required_evidence` 和 `prohibited_assumptions`，并可列出
capability 的输入/输出 evidence shapes；它们只是候选接口声明，不是 planner、retry 或
自动执行指令。没有可验证恢复路径的 gap 保持空 obligations，仍然是有效的未知状态。旧的
平面 `recovery_capabilities` 字段已删除，避免把 capability 名称误当成已满足的恢复证据。

#### 8.3 Explicit external-boundary adapters

把 public contract、header/API 摘要和人工提供的受限事实作为独立 evidence capability，
明确标记 `external` provenance、适用参数/返回类型和缺失效果。它只能追加不可变证据，不能
覆盖 source model；dependency closure 只有在 internal model 与 external contract 都完整
时才可 observed。通用 function model、contract authority promotion 和 lineage 约束由
[ADR 0002](../adr/0002-generic-function-evidence.md) 统一定义。

当前实现为 `evidence.external-contract`。Explorer 必须显式提供 contract kind、subject、
version、source reference、applicability、facts、effects 和 `missing_effects`（包括空数组）；
runtime 将其写成独立 `external-contract-v1` artifact，并把带缺失 effects 的结果降为
`incomplete`/`external-contract-effects-missing`。该 capability 不接收 internal artifact
作为隐式输入，当前 `agent_assertion` claim 只证明“外部资料已提交”，不证明 source model 或
dependency closure 已闭合。后续 deterministic header/source extraction 或独立审查产生的
`observed`/`derived` evidence 才能提升 authority；Explorer 如需将它用于 dependency 分析，
必须显式绑定该 artifact 并由另一项 capability 校验 applicability、版本和完整 effects。

#### 8.4 Conflict and reconciliation expansion

扩展现有 conflict/reconcile 能力到范围、循环、memory、launch 和 dependency facts。冲突
双方保留 source artifact、claim 和 location；未解决冲突继续 blocking，reconcile 结果不能
删除原始观察。

当前实现沿用同一 `evidence.conflict`/`evidence.reconcile` seam，并要求显式 `domain` 和
`locations`。domain 覆盖 `integer-range`、`loop`、`memory`、`launch`、`dependency` 与
`generic`；reconciliation 继承 conflict domain，原始双方仍保留在 conflict artifact 的
`source_artifacts`/`source_claims` 中。只有追加 resolution artifact 才能改变 acceptance 对
冲突的解释，未解决或互相矛盾的 resolution 仍然降为 `UNKNOWN`。

#### 8.5 Acceptance and report coverage

让 acceptance/report 显示 obligation coverage、evidence provenance、unknown 分类和恢复
建议，而不是只显示 gap 数量。报告是呈现 adapter，不得改变 proof 或 acceptance 结果。

当前实现把这些字段作为确定性派生投影：`obligation_coverage` 只统计 obligation 状态和
稳定 ID，`unknown_classification` 只依据 blocker code 分类，`evidence_provenance` 只引用
artifact ID 与 content SHA256，`recovery_recommendations` 只携带
`RecoveryObligation` contract，不包含执行顺序或自动重试动作。acceptance 会校验 report
与 proof projection 的这些字段一致，report 不能通过改写摘要改变 proof 结果。

proof record 是上述 projection 的唯一 source of truth：proof builder 生成并校验完整的
projection，report 直接呈现 proof projection，acceptance 只验证 proof/report 一致性。未解决
evidence conflict 产生的 acceptance blocker 只能在 proof projection 之上追加 acceptance
增量，不会重算或覆盖 proof 的 gap ID 和 obligation coverage。

上游已有 `gap_id` 时，boundary/path 保留该根 ID；本阶段新增的 gap 仍按其内容生成稳定 ID。
proof、report 和 acceptance 传递 stable gap ID 集合，因此 Explorer 可以从呈现层回到原始
缺口，而无需复制证据事实。`UNKNOWN` 的分类和 recovery recommendation 在没有足够证据时
仍然保留为未知，不会升级为 `SUPPORTED_STATIC`。

## 通用验收协议

每个阶段独立 commit，提交前后工作区必须干净：

```bash
scripts/bootstrap-agent-environment.sh --check
source .workspace/venv/bin/activate
source scripts/workspace-env.sh
.workspace/venv/bin/python -m pytest -q tests
.workspace/venv/bin/python -m ruff check src/paddle_phi_analyzer tests
.workspace/venv/bin/python -m ruff format --check src/paddle_phi_analyzer tests
.workspace/venv/bin/python -m compileall -q src/paddle_phi_analyzer tests
git diff --check
```

回归 Paddle smoke 只允许显式传入 target/objective 的 `session-create/status/snapshot/audit` 和无
artifact finalize 的 `blocked` 检查；不编译、链接、运行 NVCC/GPU，不修改 `.workspace/paddle`。任何阶段如果
证据接口自身失败，Explorer 必须能保留失败 gap 并切换另一个 capability，而不是让全流程
直接结束。

## 设计风险

- 查询能力如果返回了未经 lineage 校验的工作区文件，会把临时资料伪装成正式证据。
- recovery contract 如果包含自动选择字段，会重新引入隐含 Planner；候选只能是声明，不是
  执行动作。
- external adapter 如果省略适用范围、版本或效果，会使 dependency closure 产生错误的
  observed 状态。
- 报告层聚合未知状态时必须按稳定 gap ID 去重，不能通过计数变化隐藏原始缺口。
