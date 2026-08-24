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
  --target examples/targets/load-gpu-float.json \
  --profile-lock configs/header-profile.lock.json \
  --objective-lock examples/objectives/boundary-safety-v1.json \
  --project-root .
phi-tool session-status --session-id <id> --project-root .
phi-tool session-snapshot --session-id <id> --project-root .
phi-tool capabilities
phi-tool capability-invoke --session-id <id> --capability-id <id> --input <execution.json>
phi-tool session-finalize --session-id <id> \
  --acceptance-artifact <acceptance-artifact-id> --project-root .
```

session 身份由调用方显式选择的 target、source lock、profile lock 的 hash 和 Paddle commit 固定。
仓库不设置默认 target、profile 或 objective，也不会自动发现或选择某个 kernel；每个新 session
必须提供至少一个 `--objective-lock`。session 只分析一个 target，但可以绑定多个 objective。
objective contract 在创建时物化为 immutable objective artifact，绑定记录 source/artifact hash，
运行中不能替换或漂移。`examples/targets/load-gpu-float.json` 和
`examples/objectives/boundary-safety-v1.json` 只是可选 regression fixtures。

scope 扩展必须由 capability 产生事件和理由；不得读取项目外文件。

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

每个 capability 必须声明 `contract_version`、`requires`、`inputs`、`outputs`、`effects`、
`limits`、`mutation_kinds`、`failure_modes` 和可能闭合的
`acceptance_obligations`。runtime 在执行前校验 requires、descriptor、绑定的 artifact kind/
schema/cardinality 和 limits，执行后校验输出 schema/cardinality、mutation kind、内容 hash、
工具版本、环境 fingerprint、scope 和 parent refs。

## Artifact/claim/gap/event

artifact 是不可变内容寻址节点。claim 必须带 authority、evidence refs 和源码位置。
gap 必须带 code、severity、影响的 proof obligations 和 recovery capabilities。event
必须记录 actor、capability、输入输出 artifact、claim、gap、父事件和决策理由。

可选 review 只能追加 artifact，不能覆盖原始 claim。任何旧结果、旧日志或旧 session 都
不是新 session 的输入。

## Runtime commands

CLI 只提供 session lifecycle、capability catalog 和 `capability-invoke`。所有分析能力
都消费 session 内 immutable artifact，输出新的契约、路径、proof、report、acceptance
或追加证据 artifact；不存在绕过 runtime 的 direct analysis command。

## Acceptance outcomes and conflicts

`analysis.acceptance` 接受 proof 的 `supported_static`、`unknown`、`bug` 和
`clean_reject` 结果，并分别输出大写的正式结果。`BUG` 和 `CLEAN_REJECT` 只有在 proof
`eligible=true` 且证据引用完整时才有效；`UNKNOWN` 仍是可正式 finalize 的结果。

`evidence.conflict` 的输入是至少两个 source artifact，参数提供 `conflict_type`、
`statement`、可选 `source_claims` 和观察对象；输出始终是 unresolved conflict artifact 和
blocking gap。`evidence.reconcile` 绑定一个 conflict 和新的 evidence artifacts，只能追加
`resolved` 或 `dismissed` reconciliation。acceptance 绑定 conflict/reconciliation 数组后，
未解决或互相矛盾的 resolution 会保留 blocking gap，并将 `SUPPORTED_STATIC` 降级为
`UNKNOWN`。`evidence.review` 仅追加复核 artifact，不覆盖原始 claim，也不是必经角色。

`analysis.proof` 由 session 的 objective bindings 驱动，不从 target 名称、kernel 名称或调用顺序
推导义务。proof 使用 `proof-v2` payload：每个 obligation ID 必须是
`<objective_id>:<obligation_id>`，并保留 objective binding、source/artifact hash、evidence
provenance、coverage、blocker 和 recovery projection。未知 `rule_id` 必须产生
`objective-rule-unsupported` gap，结果保持 `unknown`。

`analysis.acceptance` 会重新校验 objective source/artifact hash、proof lineage、objective
binding 集合、namespaced obligation coverage、allowed results 和 report/proof projection 一致性。
任何缺失、篡改或不一致都属于 `integrity_error`，不能通过自然语言或 summary 字段绕过。
