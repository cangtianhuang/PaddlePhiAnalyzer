---
status: accepted
---

# Generic Function Evidence for Dependency Analysis

当前 semantic lowering 能保守描述部分 Kernel 语义，但依赖闭包中的函数实例和外部边界仍可能只有不完整的线索。经过设计评审，依赖分析采用“精确函数模型 + 可信 contract”的混合证据方案：函数模型负责源码内函数，contract 负责可确定提取的外部边界；两者都必须通过 Runtime ArtifactStore 和 lineage 才能参与 acceptance。`LogcumsumexpKernel` 是回归样例，不是实现或 schema 的特化对象。

## Implementation Status

已落地：`function-model-v1`、`dependency-closure-v1` schema，注册的
`modeling.function-model` capability，deterministic external contract extraction、
derived contract review，`semantic-lower` 的 contract binding，以及 report/acceptance 的
dependency evidence lineage 校验。Runtime 也支持同一次 invocation 中 draft 之间的显式
依赖。未解析调用、未知 contract、冲突和 lineage 错配仍保持 `UNKNOWN`/`incomplete`，不会
因 capability 已注册而自动升级结论。

## Decision

### Generic target and immutable artifacts

- 新能力面向任意 `FunctionTarget`，而不是 `KernelTarget` 的专用分支。`FunctionTarget` 是 capability 内部的精确函数/模板实例身份，至少绑定 qualified name、完整签名、模板实参、dtype、backend 和 source location；它不恢复旧的 generic file/directory session target。
- 新增 `modeling.function-model` capability，首版输出不可变的 `function-model-v1` artifact。最小 schema 包含 `target`、`signature`、`template_args`、`source_refs`、`ast_refs`、`parameters`、`direct_calls`、`effects`、`gaps`、`status`、`completeness` 和 `provenance`。
- 每个 artifact 描述一个精确函数或模板实例。closure summary 是独立的聚合 artifact，只引用 function-model artifact，不复制或重新推断单函数 facts。
- artifact identity 必须覆盖 source/AST refs、编译命令、模板实参、dtype、backend、contract refs 和工具/环境版本。上游变化生成新的 artifact 并使下游失效；旧 artifact 保留且不可覆盖。

### Evidence authority and gaps

- 只有 `observed` 或 `derived`、来源完整、适用范围完整且 effects 完整的 claim 才能参与 acceptance。`agent_assertion` 只能解释已提交证据。
- `evidence.external-contract` 扩展为 deterministic header/source extraction。手工 contract 默认保持 `unknown`/`agent_assertion`；只有独立审查或确定性 extraction 产生的 `observed`/`derived` 证据才能升级 authority。
- 递归环、未解析调用、缺失函数模型、contract 不适用、模型/contract 冲突和任何预算超限都产生结构化 gap。closure 不得猜测闭合；结果必须是 `incomplete`/`unknown`，并带 recovery obligation。
- 同一 target 的冲突模型或冲突 contract 全部保留并记录 conflict gap；禁止按来源优先级静默覆盖。

### Runtime boundary and generic implementation

- `semantic-lower` 新增 `contract_artifacts` 多值可选输入，显式建立 `ContractIndex`；dependency model 和 contract artifact 均进入输入 binding 与 lineage。
- AST 由现有 `frontend.ast-build` capability 提供。semantic adapter 只消费 Runtime 提供的 AST artifact，不直接调用 Clang；缺失依赖定义时请求上游 AST evidence 或保留 recovery obligation。
- 核心 capability、schema、adapter 和 acceptance 不得根据 kernel 名称、文件名或调用名走专用路径。测试可使用具体 kernel fixture，但生产逻辑必须对任意 `FunctionTarget` 复用同一模型、closure 和报告。
- 新能力不恢复 ADR 0001 删除的 dependency graph/function-model 旧接口，也不绕过 Runtime ArtifactStore。`modeling.function-model` 已列入 capability catalog，但只接受当前 Runtime 的显式 binding。

### Acceptance and rollout

- “有缺陷有证据”要求至少一个可定位到 source/AST/contract 的结构化缺陷，且证据链无未处理冲突。
- “无缺陷”要求声明 scope 内所有可达依赖均有完整 function model 或可信 contract，closure 无 gap、无冲突、未超预算，并通过 objective acceptance。
- unknown contract、unresolved call、lineage mismatch、冲突或预算截断均不得升级为“无缺陷”。数值语义正确性仍由独立 objective 定义，本 ADR 只承诺依赖边界和证据完整性。
- 迁移按 schema/descriptor、function-model capability、contract extraction、semantic-lower binding、通用 acceptance/report 的顺序实施。历史 AST-only session 只读并标记 incomplete，不自动升级。

## Considered Options

- 为 `LogcumsumexpKernel` 增加专用依赖表或验证器：拒绝，会把一个回归案例固化为产品边界并隐藏其他函数的缺口。
- 只依赖 agent 提供的手工 contract：拒绝，authority 不足且无法审计适用范围和 effects。
- 恢复旧 dependency graph/function-model 接口：拒绝，会绕过现行 Runtime artifact、scope、lineage 和 acceptance 约束。
- 只建模源码内函数、不建模外部 contract：拒绝，未解析的 public API 会继续把真实依赖闭包留在 unknown。

## Consequences

- 首个 vertical slice 可以继续使用 `LogcumsumexpKernel`，但必须和普通函数、模板 specialization、跨文件依赖、冲突、递归和预算 fixture 一起验证通用性。
- 报告必须同时呈现结论、closure 摘要、证据索引、contract 来源、gap、预算状态和 recovery obligation；人类可读摘要不能改变 machine-readable acceptance。
- 新增 schema 和 capability 会增加 artifact 与 lineage 测试成本，但为“未知”与“无缺陷”提供可审计的区分，并保留后续扩展到其他函数的路径。

## Completion Criteria

- `function-model-v1` schema、descriptor/input validation、identity/invalidation 和冲突语义均有测试。
- 通用 fixture 矩阵覆盖普通函数、模板/dtype/backend specialization、跨文件依赖、递归、未解析调用、冲突和预算超限；`LogcumsumexpKernel` 仅作为其中一个回归样例。
- deterministic contract extraction 和 `ContractIndex` lineage 已接入；所有 blocker 在 proof/report/acceptance 中稳定传播。
- capability catalog 和本 ADR 的实施状态必须与注册代码同步；当前首个通用 vertical slice 已完成，但仍需持续补充跨函数、模板、冲突和预算 fixture。
