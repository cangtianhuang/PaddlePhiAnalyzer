# Explorer 工具契约

## 通用 envelope

CLI 输出 JSON 对象，至少包含：

```json
{
  "schema_version": 1,
  "tool": "capability-invoke",
  "tool_version": "...",
  "status": "ok | incomplete | blocked | recoverable | invalidated | integrity_error",
  "data": {},
  "diagnostics": []
}
```

`status=blocked` 表示当前输入不足但可由其他能力补足；`recoverable` 表示可重试或切换
adapter；`integrity_error` 表示 session 必须冻结。Agent 不从人类输出猜测状态。

## Session 命令

```bash
phi-tool session-create \
  --source-lock configs/paddle-source.lock.json \
  --target configs/analysis-target.json \
  --profile-lock configs/header-profile.lock.json \
  --project-root .
phi-tool session-status --session-id <id> --project-root .
phi-tool session-snapshot --session-id <id> --project-root .
phi-tool capabilities
phi-tool capability-invoke --session-id <id> --capability-id <id> --input <execution.json>
phi-tool session-finalize --session-id <id> \
  --acceptance-artifact <acceptance-artifact-id> --project-root .
```

session 身份由 target/source lock/profile 的 hash 和 Paddle commit 固定。session 只分析
一个 target。scope 扩展必须由 capability 产生事件和理由；不得读取项目外文件。

`execution.json` 必须是显式 execution document，不再接受把 capability 参数直接放在根对象
的旧格式：

```json
{
  "parameters": {"path": "paddle/foo.cu", "max_files": 1000},
  "inputs": {"inventory_artifact": "artifact-..."},
  "actor_id": "explorer",
  "parent_events": ["event-..."],
  "decision": {"reason": "resolve shared implementation"},
  "attempt_id": "attempt-..."
}
```

`inputs` 的 value 可以是单个 artifact ID 或非空 ID 数组；runtime 会按 capability descriptor
校验名称绑定、kind、hash 和 lineage。CLI 输出 receipt，而不是由调用方自行 `invoke`、推断
输入 lineage 或调用 `append_result`。

源码扩展调用 `scope.expand` capability；不存在独立的 `scope-expand` 命令：

```json
{
  "parameters": {
    "path": ".workspace/paddle/paddle/foo.h",
    "reason": "resolve shared template",
    "source_event": "event-...",
    "budget": 1
  },
  "inputs": {}
}
```

scope mutation、事件和 session `revision`/`tip_event_id` 在同一锁保护的 graph transaction
中提交；使用过期 revision 或 tip 的 execution 会被拒绝且不会追加事件。

## Capability descriptor

每个 capability 必须声明 `contract_version`、`requires`、`inputs`、`outputs`、`consumes`、
`produces`、`effects`、`limits`、`mutation_kinds`、`failure_modes` 和可能闭合的
`acceptance_obligations`。runtime 在执行前校验 requires、descriptor、绑定的 artifact kind/
schema/cardinality 和 limits，执行后校验输出 schema/cardinality、mutation kind、内容 hash、
工具版本、环境 fingerprint、scope 和 parent refs。

## Local subprocess adapter

可选的 local subprocess capability 使用 protocol version `1` 的 canonical JSON。父进程通过
stdin 发送 capability id、parameters、显式 input bindings 和最小 session identity；子进程只
返回一个 JSON envelope：`status`、`retryable`、`diagnostics` 和 `artifacts` draft 数组。
draft 必须使用 `output_key`、`kind`、`schema`、`payload`、可选 `inputs` 和 `parameters`，
不能带 `artifact_id`、tool/environment identity、绝对路径或临时路径。runtime 会校验 draft
输入只能指向本次 execution 的 input bindings，使用 descriptor version、capability id 和
session environment 物化正式 artifact，然后才追加 graph event。子进程不能写
`.workspace/artifacts` 或 session graph，也不能让调用方自行伪造 artifact ref。

adapter 使用 `shell=False`、显式 executable allowlist、timeout 和 stdout/stderr 总字节上限。
超时、非零退出、超限或 malformed/non-canonical JSON 都返回结构化 `recoverable`；allowlist
拒绝发生在 adapter 构造之前。descriptor 的 effects 仍由 session policy 执行，不能替代 OS
sandbox。

## Artifact/claim/gap/event

artifact 是不可变内容寻址节点。claim 必须带 authority、evidence refs 和源码位置。
gap 必须带 code、severity、影响的 proof obligations 和 recovery capabilities。event
必须记录 actor、capability、输入输出 artifact、claim、gap、父事件和决策理由。

可选 review 只能追加 artifact，不能覆盖原始 claim。任何旧结果、旧日志或旧 session 都
不是新 session 的输入。

## 通用静态命令

`inventory`、`analyze`、`kernel-discover`、`ast-build`、`semantic-build`、
`dependency-graph`、`boundary-contracts`、`symbolic-paths`、`generic-proof` 和
`generic-report` 是确定性事实/证明工具。当前 registry 已暴露
`modeling.dependency-graph`、`analysis.boundary-contracts` 和
`analysis.symbolic-paths`、`analysis.generic-proof`、`report.generic-analysis`、
`analysis.acceptance`、`evidence.conflict`、`evidence.reconcile` 和可选 `evidence.review`；
它们消费 session 内 immutable artifact，输出新的依赖图、契约、路径、proof、report、
acceptance 或追加证据 artifact。尚未迁移的命令仍可直接用于 fixture 和 artifact 开发，
且不编译、链接或运行代码。

## Acceptance outcomes and conflicts

`analysis.acceptance` 接受 generic proof 的 `supported_static`、`unknown`、`bug` 和
`clean_reject` 结果，并分别输出大写的正式结果。`BUG` 和 `CLEAN_REJECT` 只有在 proof
`eligible=true` 且证据引用完整时才有效；`UNKNOWN` 仍是可正式 finalize 的结果。

`evidence.conflict` 的输入是至少两个 source artifact，参数提供 `conflict_type`、
`statement`、可选 `source_claims` 和观察对象；输出始终是 unresolved conflict artifact 和
blocking gap。`evidence.reconcile` 绑定一个 conflict 和新的 evidence artifacts，只能追加
`resolved` 或 `dismissed` reconciliation。acceptance 绑定 conflict/reconciliation 数组后，
未解决或互相矛盾的 resolution 会保留 blocking gap，并将 `SUPPORTED_STATIC` 降级为
`UNKNOWN`。`evidence.review` 仅追加复核 artifact，不覆盖原始 claim，也不是必经角色。
