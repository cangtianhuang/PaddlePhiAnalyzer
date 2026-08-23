# Explorer 工作流

## 1. 设计结论

Paddle Kernel 的模板、宏、重载、生成代码和第三方边界差异很大，不能把所有目标压进
同一条调用顺序。仓库提供深的 runtime seam：Explorer 选择能力，runtime 负责验证
不可变策略和证据关系，确定性 adapter 负责产生 artifact。

```text
Explorer
  -> session snapshot
  -> capability registry
  -> deterministic adapter
  -> artifact / claim / gap
  -> graph update
  -> acceptance gate / report
```

仓库不创建或托管 Agent，不需要固定角色。复核是可选的 `review` capability，只追加
review artifact，不能覆盖原始 claim。

## 2. Session 身份和 policy

一个 session 固定：

- 一个 target descriptor 和 target hash；
- 一个 Paddle commit 和 source lock hash；
- 一个 header profile、环境 fingerprint 和工具版本约束；
- 一个或多个版本化 acceptance objective。

session 允许在 policy 预算内扩展源码 scope。每次扩展必须记录来源 artifact、理由、
路径验证和文件预算。切换 target、commit、profile 或安全策略会创建新 session。

不可变 policy 至少包含 `read_only`、禁止 effects、scope roots、scope 扩展开关、目标
义务和 artifact 上限。完整性、scope 越界和安全策略违反会进入 `FROZEN`。

## 3. Artifact graph

artifact 全局存储在：

```text
.workspace/artifacts/<kind>/<artifact-id>/
```

artifact_id 由 kind、输入 refs、schema、工具 id/version、环境 fingerprint、规范化参数
和内容 hash 稳定计算。artifact 不可修改；session 只保存 heads 和关系引用。

每个事件记录：

```json
{
  "actor_id": "explorer",
  "capability_id": "semantic.lower",
  "input_artifacts": [],
  "output_artifacts": [],
  "claims": [],
  "gaps": [],
  "parent_events": [],
  "decision": {"reason": "..."}
}
```

图允许分支、重试、替代 adapter、局部失效和重新计算，不要求全局线性状态。

runtime graph 的持久化入口是 `SessionStore.append_result()`。每次提交先取得 session 锁并
检查 optimistic `revision`/`tip_event_id`，然后在同一个原子 graph state 中提交输入/输出
artifact refs、claim、gap、mutation、event 和 session 索引。artifact payload 仍是全局不可变
对象；提交失败不会留下半个 session event。`session-audit` 会重放事件父关系、节点索引和
artifact payload 完整性；发现篡改、缺失或 lineage 不一致时把 session 置为 `FROZEN`，不删除
任何证据。

源码扩展通过 `scope.expand` capability 进入同一事件图。扩展路径必须是项目内的普通文件、
位于 policy scope root 下，并带有来源 artifact/event、理由和正整数预算；scope 集合是
session 状态的一部分，policy 本身保持不变。

## 4. Capability interface

每个 capability descriptor 声明：

- `requires`：policy 或环境要求；
- `consumes` / `produces`：artifact 类型；
- `inputs` / `outputs`：名称绑定、kind/schema、cardinality 和 requiredness；
- `effects`：可能的副作用；
- `limits`：输入/输出 artifact 和 mutation 数量上限；
- `mutation_kinds`：允许提交的 runtime mutation 类型；
- `acceptance_obligations`：该能力可能闭合的 objective obligation；
- `failure_modes`：blocked、incomplete、recoverable、invalidated、integrity_error；
- `contract_version`：descriptor contract 的版本。

adapter 可以返回两类结果：in-process Python adapter 可以返回已经由同一个 staged
`ArtifactStore` 创建的 `ArtifactRef`；local subprocess adapter 只能返回版本化 canonical
JSON envelope 中的 `ArtifactDraft`。draft 只有 `output_key`、kind、schema、payload、输入
引用和参数，不得包含 `artifact_id`、工具身份或环境身份。ExplorerRuntime 会使用 descriptor
version、capability id 和 session environment fingerprint 统一计算 artifact identity，并在
图事务提交前 staging；draft 的输入只能引用本次 execution 的显式 input bindings，绝对路径、
临时路径和路径泄漏会被拒绝。adapter 不得同时返回 trusted artifacts 与 drafts。

调用入口为 `capability-invoke --capability-id <id> --input <execution.json>`。输入文件是
显式 execution document：`parameters` 保存普通 capability 参数，`inputs` 是名称到 artifact ID
（或 ID 数组）的绑定，可选 `actor_id`、`parent_events`、`decision` 和 `attempt_id` 控制事件
来源与分支。CLI 只解析并转发该 document；ExplorerRuntime 在执行前验证 descriptor 的 policy
effects 和绑定的 artifact kind，在执行后验证结果状态、声明的 artifact kind、artifact 内容
hash 和 lineage，并返回带 `committed`、`event_id` 和最新 session 的 receipt。不符合 capability
契约的 handler 结果会被结构化拒绝。`FINALIZED`/`FROZEN` session 在 handler 之前被拒绝，避免
终结后的副作用。

## 5. 失败和恢复

| 状态 | 处理 |
|---|---|
| `ok` | 产生可引用 artifact 或 claim |
| `incomplete` | 结果可用，但保留 gap |
| `blocked` | 缺少输入或前置条件，可换能力补足 |
| `recoverable` | 工具失败，可重试或切换 adapter |
| `invalidated` | 上游输入变化，重算下游图 |
| `integrity_error` | 冻结 session，不删除或覆盖证据 |

subprocess adapter 的超时、非零退出、stdout/stderr 总量超限和 malformed/non-canonical
envelope 统一转为结构化 `recoverable` 结果。allowlist 由调用方显式提供，process runner
使用 `shell=False`；descriptor effects 仍由 runtime policy 检查，不能把 capability contract
误当成操作系统级 sandbox。

## 6. Acceptance

acceptance 检查 objective 的 proof obligations，而不是检查执行顺序。任何未解决 gap、
未知依赖、未覆盖路径或 `agent_assertion` 都不能支持 `SUPPORTED_STATIC`。

结果为：`BUG`、`UNKNOWN`、`CLEAN_REJECT` 或声明范围内的 `SUPPORTED_STATIC`。`UNKNOWN`
可以正式 finalize；它表示证据不足，不表示工具崩溃。

证据冲突通过 `evidence.conflict` 追加 immutable `evidence-conflict-v1` artifact，记录
冲突类型、原始 artifact/claim 引用和观察值，不覆盖任何来源。`evidence.reconcile` 只能
引用该冲突和新的证据，追加 `evidence-reconciliation-v1`；多个相互矛盾的解决记录仍会
保留为 blocking gap。`analysis.acceptance` 可绑定冲突和解决 artifact：没有有效解决记录
的冲突会把原本的 `SUPPORTED_STATIC` 降为 `UNKNOWN`。`evidence.review` 是可选的
append-only review artifact，不是执行角色，也不阻塞 `UNKNOWN` finalize。

acceptance artifact 还固定记录 obligation coverage、stable gap IDs、unknown blocker 分类、
artifact provenance（ID 与 content SHA256）和结构化 recovery recommendations。report 只呈现
proof 拥有的同一组 projection 字段；acceptance 会校验 report 与 proof projection 一致，
并只在 evidence conflict 时追加 acceptance blocker。任何呈现差异都不能改变 proof 结果或
将 `UNKNOWN` 提升为支持结论。

## 7. 阶段迁移

1. hard cutover：删除旧产物、角色编排、线性 runtime、旧契约和旧测试；建立新 schema。
2. runtime graph：已实现全局 artifact store、session graph、scope policy、事件审计和完整性
   冻结。
3. capability registry：已迁移 inventory、kernel discovery、AST、semantic、
   `modeling.semantic-lower`、`modeling.dependency-graph` 和
   `analysis.boundary-contracts`、`analysis.symbolic-paths`、`analysis.generic-proof`、
   `report.generic-analysis`、`analysis.acceptance`、`evidence.conflict`、
   `evidence.reconcile` 和可选 `evidence.review` 已接入，并由 registry 执行 capability
   输入/输出、effects、artifact 完整性和 session 状态约束。
4. Explorer 文档：更新 Skill、Plugin 和恢复/重试协议。
5. acceptance 与场景测试：已接入 proof-objective gate 和 UNKNOWN finalize，并覆盖逆序调用、
   图分支、recoverable 失败后的替代能力、lineage 错配阻断和 CLI finalize。未知传播、篡改
   冻结和 scope 扩展已有 runtime 测试；证据冲突与可选 review 作为追加 capability，仍不
   属于固定工作流。

每阶段单独提交；门禁通过且工作区干净后才能开始下一阶段。
