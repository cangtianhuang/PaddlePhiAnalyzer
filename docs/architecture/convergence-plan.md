# Runtime Convergence Plan

本计划落实 [ADR 0001](../adr/0001-explorer-only-kernel-runtime.md)。调用方显式选择的 Paddle
PHI Kernel 的分析只经过一个 Explorer execution seam，正式证据只经过 Runtime ArtifactStore。
依赖建模的通用边界由 [ADR 0002](../adr/0002-generic-function-evidence.md) 规定；当前
function-model vertical slice 已注册并遵循同一 Runtime seam。

## Target Shape

### Public execution API

Package-level API 只保留：

```text
ArtifactBinding
CapabilityDescriptor
ExecutionError
ExecutionRequest
ExecutionReceipt
ExplorerRuntime
```

`CapabilityContext`、`CapabilityRegistry`、`ArtifactStore`、`ArtifactDraft`、`AdapterResult`、`SessionStore` 和 process adapter 是内部实现。`CapabilityRegistry` 只做 catalog 与 handler lookup；调用一律经过 `ExplorerRuntime.execute`。Adapter 只读取输入并返回 `AdapterResult`；Runtime 负责 draft 校验、content hash、ArtifactStore materialization、claim/gap/evidence 绑定和 session graph transaction。

### Final capability catalog

```text
scope.expand
evidence.inspect
evidence.external-contract
evidence.external-contract-review
evidence.conflict
evidence.reconcile
evidence.review                 # optional
frontend.inventory
frontend.kernel-discover
frontend.ast-build
modeling.semantic-lower
analysis.boundary-contracts
analysis.symbolic-paths
analysis.proof
report.analysis
analysis.acceptance
modeling.function-model
```

## Generic modeling capability

`modeling.function-model` 将面向 scope 内任意 `FunctionTarget`，输出 `function-model-v1`
和引用型 dependency closure summary。它不会恢复旧 dependency graph/function-model 接口，
也不会把某个 kernel 名称写入生产分支。FunctionModel、Trusted Contract 和内部 kernel
closure 共用同一套 dependency name keys；内部 kernel closure 仍是迁移摘要，不是公共
dependency-closure artifact。contract artifact 通过显式多值 binding 进入
`semantic-lower`，只有可信 authority 才能闭合依赖。

已完成的 vertical slice 还包括 deterministic external contract extraction、derived
contract review、semantic-lower contract binding，以及 report/acceptance 的可选 dependency
evidence lineage 校验。未知 contract、未解析调用、冲突和预算 gap 继续阻断 acceptance。

本轮收敛遵循 [ADR 0003](../adr/0003-trusted-unknown-convergence.md)：UNKNOWN 是可信的
中间终态，恢复顺序固定为工具链 -> scope/function model -> trusted contract ->
semantic/boundary/path/proof/report/acceptance。每次只重跑受影响的下游节点；上游 gap
未闭合时，path analysis 不得绕过它。结论升级必须由 source/AST/contract 证据和完整
lineage 支持，不能由手工 assertion 触发。

语义 facts 由 modeling 层直接生成，proof/report 使用 `analysis.proof` 和
`report.analysis` 的最终命名。

## Phases

### Phase 0: Decision record (completed)

- 添加 `CONTEXT.md`、ADR 和本文档。
- 固定 Explorer-only、显式选择且 session 内不可变的 KernelTarget、hard cutover、single ArtifactStore
  和安全/lineage 不变量；不为 target 或 objective 提供默认值。
- 本阶段不改 Python、schema 或 `.workspace/paddle`。

### Phase 1: Identity and scope

涉及 `frontend/workspace.py`、`frontend/target.py`、`runtime/session_store.py`、runtime session/artifact contracts、source-lock/target schemas 和配置 fixture。

- 用 `KernelTarget` 替代 `AnalysisTarget`/`TargetDescriptor` 双模型。
- source lock 升为 v2，只保留 `schema_version`、`workspace`、`commit`；target config 升为 v2，删除重复 `paddle_commit`、`kind`、`language`、`rule_set`。
- 配置 source 保持 Paddle-relative；session scope 统一保存 project-relative 的实际路径，例如 `.workspace/paddle/paddle/...`。
- `session-create` 校验 locked workspace、source 存在性、HEAD commit 和 dirty 状态；scope 初始只包含 target source。

验收：target/source hash 和 commit 错配、Paddle dirty、scope 越界均在 session-create 阻断；scope.expand 仍要求来源、理由和预算。

### Phase 2: Runtime request and draft boundary

涉及 `runtime/capability_api.py`、`runtime/execution.py`、`runtime/capabilities.py`、runtime capability/artifact contracts、`runtime/__init__.py` 和 adapter tests。

- `CapabilityContext` 分离 `parameters` 与 named artifact inputs；删除 payload 根字段推导和重复 `input_artifacts`。
- 新增内部 `AdapterResult`，将 `CapabilityResult` 收敛为 Runtime 已 materialize 的结果。
- 生产 adapter 删除 `context.artifacts.put_json()`，只读输入并返回 drafts；允许直接触碰 ArtifactStore 的代码仅限 Runtime 和 store integrity tests。
- descriptor 只保留 `inputs/outputs`，删除 `consumes/produces`；package-level exports 收敛到 execution API。

验收：缺失显式 binding、未知 input、非法 draft path、错误 kind/schema、伪造 artifact ID 都结构化阻断；普通 capability 尝试不得写入正式 store。

### Phase 3: Single artifact materialization

涉及 `frontend/ast_artifact.py`、`modeling/semantic_analysis.py`、`analysis/boundary_contracts.py`、`analysis/symbolic_paths.py`、`analysis/proof.py`、`reporting/analysis_report.py` 和 `runtime` domain adapters。

- 各领域保留纯 record builder；删除 `prepare_*`、`*Bundle`、旧目录 manifest、旧 loader 和 `.workspace/*-artifacts` 写入。
- AST 保留 `.workspace/cache/clang-ast`，但 AST capability 只返回一个 Runtime draft。
- proof/report 重命名为 `analysis.proof`/`proof` 和 `report.analysis`/`analysis-report`；对应 schema identity 固定为 `proof-v1` 和 `analysis-report-v1`，report artifact 内同时保留结构化 JSON 和 Markdown。
- boundary/path artifact schema identity 固定为 `boundary-contracts-v1` 和 `symbolic-paths-v1`；旧 manifest schemas 不再注册或发布。
- 纯 builder 位于 `analysis/proof.py`、`reporting/analysis_report.py`，只返回 record；Runtime ArtifactStore 是唯一正式 persistence seam。
- Runtime ArtifactStore 成为唯一正式 persistence seam；未改变语义的 AST/semantic schema 可继续使用 v1。

验收：capability execution 只生成 `.workspace/artifacts`；旧目录不创建；重复执行得到相同 content identity；输入篡改冻结或阻断 session。

### Phase 4: Remove duplicate and unreachable code (completed)

已删除未达 reachable runtime 的旧分析、loader、selection、规则和 process adapter
模块；AST semantic facts 已并入 `modeling.semantic_analysis`。函数身份、call target
和 source location 由 `AstUnit` 提供，modeling 不再维护第二套 AST walker。
`frontend/file_inventory.py` 和 `frontend/kernel_discovery.py` 只服务 session scope。

验收：生产 import graph 只包含当前 capability catalog，schema registry 和测试 fixture
不再包含已删除的旧 artifact 类型。

### Phase 5: CLI, schema and documentation cutover (completed)

涉及 `cli.py`、`schemas/phi-boundary`、README、`AGENTS.md`、`docs/architecture/*` 和 plugin skill/reference。

- CLI 只保留 session/runtime 七个命令；所有 scope mutation 通过 `capability-invoke`。
- 删除所有 direct analysis handlers 和测试；scope mutation 与 capability 执行统一经过
  `capability-invoke`。
- 删除旧 target/report schemas，并将 proof/report schema 统一为最终命名。
- 文档只描述显式选择且 session 内不可变的 KernelTarget、explicit scope、ArtifactStore 和 final catalog。

验收：`phi-tool --help` 不出现旧命令；文档不出现旧目录或兼容别名；可选 regression target
smoke 覆盖 create、inventory、AST、semantic、contracts、paths、proof、report、acceptance、finalize，
且命令显式传入 objective lock，不把 fixture 当成默认分析对象。

### Phase 6: Internal module split

Capability adapter 的 domain locality 已完成：`frontend_adapters.py`、
`analysis_adapters.py`、`evidence_adapters.py` 和 `acceptance_adapters.py` 分别承载
对应 domain 的 handler 及 descriptor registration。`CapabilityRegistry` 直接调用四个
domain 注册入口，不再经过 central registration facade。跨 domain 只通过窄的
`adapter_support.py` 共享 payload、binding、claim/gap 和 recovery 原语。

Runtime contract model 已按 domain 收窄为 `contract_primitives.py`、
`artifact_contracts.py`、`capability_contracts.py`、`evidence_contracts.py` 和
`session_contracts.py`；`session_store.py` 只组合这些窄 contract。旧的
`contract_models.py`、`contracts.py`、`session.py` 和 `adapters.py` 转发层已删除。按
capability/domain 拆文件，不增加新的公共接口；每次拆分保持 catalog、lineage 和事件
语义不变。

低层 canonical identity 和 JSON file IO 已统一到包级 `canonical_io.py`；Runtime
ArtifactStore、frontend/analysis/modeling 的 identity helper 直接使用同一套原语。
domain-specific 的读取错误仍在调用方转换，配置 loader 和原始 Clang cache 文本保持各自
语义；旧 frontend materialization helper 仅剩的重复 IO 已删除。

## Guardrails

- 不修改 `.workspace/paddle` 内容，不编译/链接/运行 Paddle 或 GPU。
- 保留 source/profile/command/environment hash、scope policy、event parent、revision、artifact lineage、integrity freeze 和 unknown/gap 传播。
- 未知证据不能变成 `SUPPORTED_STATIC`；删除旧 persistence 不等于删除安全校验。
- 每阶段单独提交；提交前运行：

```bash
scripts/bootstrap-agent-environment.sh --check
source .workspace/venv/bin/activate
source scripts/workspace-env.sh
.workspace/venv/bin/python -m pytest -q tests
.workspace/venv/bin/python -m ruff check src/paddle_phi_analyzer tests
.workspace/venv/bin/python -m ruff format --check src/paddle_phi_analyzer tests
.workspace/venv/bin/python -m compileall -q src/paddle_phi_analyzer tests
git status --short
```
