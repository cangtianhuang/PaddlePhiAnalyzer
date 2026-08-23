# Runtime Convergence Plan

本计划落实 [ADR 0001](../adr/0001-explorer-only-kernel-runtime.md)。目标是让固定 Paddle PHI Kernel 的分析只经过一个 Explorer execution seam，并删除重复的 bundle、generic target、旧 CLI 和不可达能力。

## Target Shape

### Public execution API

Package-level API 只保留：

```text
ArtifactBinding
CapabilityDescriptor
CapabilityExecution
ExecutionError
ExecutionRequest
ExecutionResult
ExecutionReceipt
ExplorerRuntime
```

`CapabilityContext`、`CapabilityRegistry`、`ArtifactStore`、`ArtifactDraft`、`AdapterResult`、`SessionStore` 和 process adapter 是内部实现。Adapter 只读取输入并返回 `AdapterResult`；Runtime 负责 draft 校验、content hash、ArtifactStore materialization、claim/gap/evidence 绑定和 session graph transaction。

### Final capability catalog

```text
scope.expand
evidence.inspect
evidence.external-contract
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
```

`frontend.semantic`、`modeling.dependency-graph`、`analysis.generic-proof` 和 `report.generic-analysis` 不再注册。

## Phases

### Phase 0: Decision record (completed)

- 添加 `CONTEXT.md`、ADR 和本文档。
- 固定 Explorer-only、fixed KernelTarget、hard cutover、single ArtifactStore 和安全/lineage 不变量。
- 本阶段不改 Python、schema 或 `.workspace/paddle`。

### Phase 1: Identity and scope

涉及 `frontend/workspace.py`、`frontend/target.py`、`runtime/session.py`、`runtime/contracts.py`、source-lock/target schemas 和配置 fixture。

- 用 `KernelTarget` 替代 `AnalysisTarget`/`TargetDescriptor` 双模型。
- source lock 升为 v2，只保留 `schema_version`、`workspace`、`commit`；target config 升为 v2，删除重复 `paddle_commit`、`kind`、`language`、`rule_set`。
- 配置 source 保持 Paddle-relative；session scope 统一保存 project-relative 的实际路径，例如 `.workspace/paddle/paddle/...`。
- `session-create` 校验 locked workspace、source 存在性、HEAD commit 和 dirty 状态；scope 初始只包含 target source。

验收：target/source hash 和 commit 错配、Paddle dirty、scope 越界均在 session-create 阻断；scope.expand 仍要求来源、理由和预算。

### Phase 2: Runtime request and draft boundary

涉及 `runtime/capability_api.py`、`runtime/execution.py`、`runtime/capabilities.py`、`runtime/contracts.py`、`runtime/__init__.py` 和 adapter tests。

- `CapabilityContext` 分离 `parameters` 与 named artifact inputs；删除 payload 根字段推导和重复 `input_artifacts`。
- 新增内部 `AdapterResult`，将 `CapabilityResult` 收敛为 Runtime 已 materialize 的结果。
- 生产 adapter 删除 `context.artifacts.put_json()`，只读输入并返回 drafts；允许直接触碰 ArtifactStore 的代码仅限 Runtime 和 store integrity tests。
- descriptor 只保留 `inputs/outputs`，删除 `consumes/produces`；package-level exports 收敛到 execution API。

验收：缺失显式 binding、未知 input、非法 draft path、错误 kind/schema、伪造 artifact ID 都结构化阻断；普通 capability 尝试不得写入正式 store。

### Phase 3: Single artifact materialization

涉及 `frontend/ast_artifact.py`、`modeling/semantic_artifact.py`、`analysis/boundary_contracts.py`、`analysis/symbolic_paths.py`、`analysis/proof_bundle.py`、`reporting/generic_artifact_report.py`、`frontend/artifact_materialization.py` 和 `runtime/adapters.py`。

- 各领域保留纯 record builder；删除 `prepare_*`、`*Bundle`、旧目录 manifest、旧 loader 和 `.workspace/*-artifacts` 写入。
- AST 保留 `.workspace/cache/clang-ast`，但 AST capability 只返回一个 Runtime draft。
- proof/report 重命名为 `analysis.proof`/`proof` 和 `report.analysis`/`analysis-report`；report artifact 内同时保留结构化 JSON 和 Markdown。
- Runtime ArtifactStore 成为唯一正式 persistence seam；未改变语义的 AST/semantic schema 可继续使用 v1。

验收：capability execution 只生成 `.workspace/artifacts`；旧目录不创建；重复执行得到相同 content identity；输入篡改冻结或阻断 session。

### Phase 4: Remove duplicate and unreachable code

删除或迁移后删除：

```text
analysis/call_binding.py
analysis/generic_bundle.py
analysis/rules.py
frontend/language_analysis.py
frontend/semantic_analysis.py        # 必要 typed facts 合并到 modeling semantic
modeling/dependency_graph.py
modeling/function_model.py
modeling/selection.py                # 只保留前置迁移所需 schema 校验
modeling/semantic_artifact.py
reporting/generic_report.py
runtime/subprocess.py
```

`entry_ast.py` 仅保留迁移到 typed `AstNode` 前仍需要的 helper，随后删除 dict AST 兼容层。`frontend/target.py` 重构为 `KernelTarget` 后删除 generic loader。`frontend/file_inventory.py` 保留，但只接收 scope 内路径；`frontend/kernel_discovery.py` 保留。

验收：生产 import graph 不再包含上述旧模块；dependency/function-model/selection kind/schema 不再出现在 catalog、schema registry、测试 fixture 或文档中。

### Phase 5: CLI, schema and documentation cutover

涉及 `cli.py`、`schemas/phi-boundary`、README、`AGENTS.md`、`docs/architecture/*` 和 plugin skill/reference。

- CLI 只保留 session/runtime 七个命令；所有 scope mutation 通过 `capability-invoke`。
- 删除 direct `inventory`/`analyze`/`ast-build`/`semantic-build`/`dependency-graph`/`boundary-contracts`/`symbolic-paths`/`generic-proof`/`generic-report` handlers 和测试。
- 删除 generic target、file report、inspection、dependency graph、function-model、selection 旧 schemas；同步 proof/report 新 schema 名称。
- 文档只描述 fixed KernelTarget、explicit scope、ArtifactStore 和 final catalog。

验收：`phi-tool --help` 不出现旧命令；文档不出现旧目录或兼容别名；固定 target smoke 覆盖 create、inventory、AST、semantic、contracts、paths、proof、report、acceptance、finalize。

### Phase 6: Internal module split

在行为和 schema 稳定后再拆分 `runtime/adapters.py`、`runtime/contracts.py`、`runtime/session.py`。按 capability/domain 拆文件，不增加新的公共接口；每次拆分保持 catalog、lineage 和事件语义不变。

## Guardrails

- 不修改 `.workspace/paddle` 内容，不编译/链接/运行 Paddle 或 GPU。
- 保留 source/profile/command/environment hash、scope policy、event parent、revision、artifact lineage、integrity freeze 和 unknown/gap 传播。
- 未知证据不能变成 `SUPPORTED_STATIC`；删除旧 persistence 不等于删除安全校验。
- 每阶段单独提交；提交前运行：

```bash
source /root/.venv-lihaoyang08/bin/activate
export PROJECT_ROOT="$PWD"
source scripts/workspace-env.sh
python -m pytest -q tests
python -m ruff check src/paddle_phi_analyzer tests
python -m ruff format --check src/paddle_phi_analyzer tests
python -m compileall -q src/paddle_phi_analyzer tests
git status --short
```
