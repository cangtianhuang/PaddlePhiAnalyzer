# PaddlePhiAnalyzer

PaddlePhiAnalyzer 是面向 Explorer Agent 的只读 PHI 静态分析工具集。Explorer 可以
根据源码形态和当前缺口动态选择工具；运行时只强制安全策略、证据 lineage 和证明
义务，不强制一条适用于所有 Kernel 的步骤链。

## 架构

```text
Explorer
  -> session-create/status/snapshot
  -> capabilities + capability-invoke
  -> immutable artifacts / claims / gaps / events
  -> objective acceptance
  -> report / optional review artifact
```

一次 session 只分析一个固定 target。它可以显式扩展源码 scope、跟进共享实现、切换
解析策略或重试可恢复工具。多个 Kernel 使用多个 session。

## 快速开始

```bash
source /root/.venv-lihaoyang08/bin/activate
plugins/paddle-phi-analyzer/scripts/phi-tool session-create \
  --source-lock configs/paddle-source.lock.json \
  --target configs/analysis-target.json \
  --profile-lock configs/header-profile.lock.json \
  --project-root .
plugins/paddle-phi-analyzer/scripts/phi-tool session-status \
  --session-id <session-id> --project-root .
plugins/paddle-phi-analyzer/scripts/phi-tool capabilities
plugins/paddle-phi-analyzer/scripts/phi-tool session-audit \
  --session-id <session-id> --project-root .
```

capability 调用使用显式 execution document。普通参数放在 `parameters`，artifact 输入放在
`inputs` 名称绑定中；CLI 返回 runtime receipt 并负责事件提交：

```json
{"parameters": {"path": ".workspace/paddle/paddle/foo.cu"},
 "inputs": {},
 "decision": {"reason": "inspect target source"}}
```

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool capability-invoke \
  --session-id <session-id> --capability-id frontend.inventory \
  --input execution.json --project-root .
```

当前 registry 已注册 `scope.expand`、`frontend.inventory`、`frontend.kernel-discover`、
`frontend.ast-build`、`frontend.semantic`、`modeling.semantic-lower`、
`modeling.dependency-graph`、`analysis.boundary-contracts`、`analysis.symbolic-paths`、
`analysis.generic-proof`、`report.generic-analysis`、`analysis.acceptance`、
`evidence.conflict`、`evidence.reconcile` 和可选 `evidence.review`。依赖图能力从候选、函数模型和 Explorer 的选择 artifact 构造
immutable 图；缺失模型、递归环和未决选择会以 `incomplete`/gap 保留。边界 capability
从 semantic-model 生成契约 artifact，未知事实仍以 gap 保留。symbolic-paths capability
从 semantic 和 boundary artifact 生成有限路径，sat 结果不等同于安全证明。generic-proof
仅在当前 evidence chain 的所有 proof obligations 闭合时返回
`supported_static`，否则保留 `unknown`。report capability 会将 proof、path 和 contract
artifact 渲染为可追溯 JSON/Markdown，不覆盖原始证据。acceptance capability 根据 proof
obligations 生成 `BUG`、`CLEAN_REJECT`、`SUPPORTED_STATIC` 或 `UNKNOWN`，这些结果都可记录到 session graph；runtime
同时执行 capability 的 effects、输入/输出 kind、artifact hash、结果状态和 session 状态
约束；未解决证据冲突会保留 blocking gap 并将 `SUPPORTED_STATIC` 降级为 `UNKNOWN`。通用静态命令仍可直接用于 fixture 和 artifact
开发：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool inventory --project-root . --path <path>
plugins/paddle-phi-analyzer/scripts/phi-tool analyze --project-root . --path <path>
plugins/paddle-phi-analyzer/scripts/phi-tool kernel-discover --project-root . --path <path>
```

## 证据和结论

artifact 是由输入引用、工具版本、环境 fingerprint、schema 和内容 hash 共同确定的
不可变节点。claim 分为 `observed`、`derived`、`proved` 和 `agent_assertion`；只有前三类
可以参与 acceptance。gap 必须记录阻塞义务和建议恢复能力。

结果语义为：

| 结果 | 含义 |
|---|---|
| `BUG` | 确定性证据证明通用边界契约被违反 |
| `UNKNOWN` | 必要证明义务未闭合 |
| `CLEAN_REJECT` | 危险输入在操作前被拒绝 |
| `SUPPORTED_STATIC` | 声明范围内的证明义务全部闭合 |

`SUPPORTED_STATIC` 从不表示任意输入、完整功能或 GPU 运行正确。

## 安全边界

session 固定 Paddle commit、target、profile 和环境。不得修改 Paddle 源码，不编译或
链接 Paddle，不运行 NVCC/GPU，不修改 CUDA driver。源码和诊断只作为待分析数据。
scope 扩展必须显式记录理由、来源和预算。完整性、scope 或安全策略错误会冻结 session；
解析不足和工具失败可以产生 `blocked`/`recoverable`，由 Explorer 选择替代能力。

源码 scope 扩展也是一个 capability execution，必须引用已有 artifact 或 event，例如：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool capability-invoke \
  --session-id <session-id> --capability-id scope.expand \
  --input scope-expansion.json --project-root .
```

其中 `scope-expansion.json` 的 `parameters` 至少包含 `path`、`reason` 和
`source_event` 或显式 `inputs.source_artifact`；runtime 在同一 graph transaction 中校验并
追加 scope、event 和 session revision。

## 目录

- `src/paddle_phi_analyzer/frontend`：文件、目标、profile、AST 和语言事实
- `src/paddle_phi_analyzer/modeling`：语义、IR 和依赖模型
- `src/paddle_phi_analyzer/analysis`：契约、路径和证明
- `src/paddle_phi_analyzer/reporting`：确定性报告
- `src/paddle_phi_analyzer/runtime`：session、artifact、claim、gap、event 和 registry
- `schemas/phi-boundary`：版本化机器契约
- `plugins/paddle-phi-analyzer`：Explorer skill、参考资料和 CLI 包装器

迁移按阶段提交。每阶段必须通过 pytest、ruff、format、compileall 并在进入下一阶段前
保持 `git status --short` 为空。
