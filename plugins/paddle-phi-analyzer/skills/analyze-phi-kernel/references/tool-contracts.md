# 工具约定

## 统一返回格式

命令输出 JSON 对象，至少包含：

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

`status=blocked` 表示当前输入不足但可由其他步骤补足；`recoverable` 表示可重试或改走另一步；`integrity_error` 表示任务必须冻结。不要从人类输出猜测状态。

## 任务命令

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

任务身份由调用方显式选择的分析对象、源码版本锁定、编译环境锁定的校验码和 Paddle 提交固定。仓库不设置默认分析对象、编译环境或验收标准。每次新任务必须提供至少一个 `--objective-lock`。一次任务只分析一个对象，但可以绑定多个验收标准。验收标准在创建时写成不可改证据，运行中不能替换。`examples/targets/load-gpu-float.json` 和 `examples/objectives/boundary-safety-v1.json` 只是可选示例。

扩大源码范围必须由分析步骤产生操作记录和理由；不得读取项目外文件。

`execution.json` 必须是显式调用说明：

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

`inputs` 的值可以是单个证据编号或非空编号数组。引擎会按步骤说明书校验名称绑定、类型、校验码和来源链条。命令输出回执。

源码扩展调用 `scope.expand`：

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

范围改动、操作记录和任务版本号在同一次加锁写入中提交；使用过期版本号的执行会被拒绝且不会追加记录。

## 步骤说明书

每个步骤必须声明说明书版本、运行前条件、输入、输出、副作用、数量上限、允许的任务改动类型、失败形态和可能闭合的证明事项。引擎在执行前校验这些字段和绑定的证据，执行后校验输出、内容校验码、工具版本、环境校验值、源码范围和父引用。

## 证据、判断、缺口、操作记录

证据是不可改的内容寻址节点。判断必须带来源资格、证据引用和源码位置。缺口必须带编号、严重程度、影响的证明事项和恢复步骤。操作记录必须记录调用者、步骤、输入输出证据、判断、缺口、父操作和决策理由。

可选复核只能追加证据，不能覆盖原始判断。新任务不读取其他任务的结果。

## 命令范围

命令只提供任务生命周期、步骤名单和 `capability-invoke`。所有分析步骤都消费任务内不可改证据，输出新的约定、路径、证明、报告、验收或追加证据。

## 验收结果和冲突

`analysis.acceptance` 接受证明的 `supported_static`、`unknown`、`bug` 和 `clean_reject` 结果，并分别输出大写的正式结果。证出缺陷和危险输入被提前拦住，只有在证明有资格且证据引用完整时才有效。证据不足仍可正式收尾。

`evidence.conflict` 的输入是至少两个来源证据；输出始终是未解决冲突证据和挡住验收的缺口。`evidence.reconcile` 绑定一个冲突和新的证据，只能追加已处理或已搁置。未解决或互相矛盾的处理会保留挡住验收的缺口，并将「事项都闭合了」降为「证据不足」。`evidence.review` 仅追加复核证据。

`analysis.proof` 由任务的验收标准绑定驱动，不从分析对象名称、算子名称或调用顺序推导事项。证明内容使用带验收标准绑定的现行形状：每个事项编号必须是 `验收标准编号:事项编号`，并保留绑定、源码/证据校验码、证据来源、覆盖、拦路缺口和恢复建议。未知规则必须产生缺口，结果保持证据不足。

`analysis.acceptance` 会重新校验验收标准源码/证据校验码、证明来源链条、绑定集合、带前缀的事项覆盖、允许的结果，以及报告与证明派生字段一致。任何缺失、篡改或不一致都属于完整性错误。
