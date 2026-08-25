---
status: accepted
---

# Trusted Unknown Convergence

当前通用依赖证据 vertical slice 对 `LogcumsumexpKernel` 的回归结果是
`UNKNOWN`。本决策记录如何把这个结论提升为可信的“有缺陷有证据”或“无缺陷”，而不
通过放宽 acceptance、手工 assertion 或 kernel-specific 规则来制造结论。

## Decision

- 采用 **UNKNOWN-first** 策略：`UNKNOWN` 是可正式 finalize 的结果，但只有结构化
  gap、可定位证据和完整 lineage 都通过校验时才可信。
- 采用 **dependency-first** 恢复顺序：先扩展源码 scope 并建立通用
  `function-model-v1`；只有无法取得内部定义时，才使用 deterministic external
  contract。上游 function model、scope 或 contract 有缺口时，symbolic-path 重跑不能
  绕过这些缺口。
- 可信 contract 必须来自 deterministic extraction 或独立 derived review；
  `agent_assertion` 只能解释证据，不能闭合 proof obligation。证据冲突、未知适用范围、
  lineage/hash/input 不一致都继续产生 blocker。
- `boundary-safety-v1` 的 objective 要求保持不变。只有 scope 内所有可达依赖都由完整
  function model 或可信 contract 覆盖、且 boundary/path/proof 无 gap 时，才允许
  `SUPPORTED_STATIC`；发现真实缺陷时，必须有 source/AST/contract 定位证据才能输出
  `BUG`。
- Clang/AST 工具链是验证前置条件，不是分析结论。若工具链缺失或版本不符，运行应
  明确失败并保留 recovery gap；恢复工具链后只重跑受影响的 AST/function-model 及其
  下游，不重跑无关 capability。
- 每个恢复阶段必须独立提交；提交前后工作区必须干净。所有生成报告只写入项目根目录
  下的独立、通配忽略目录，不进入版本库。

## Rejected Alternatives

- 为 `LogcumsumexpKernel` 增加依赖表、特殊分支或专用验证器：会把回归样例固化为产品
  边界，无法证明通用分析能力。
- 把 `UNKNOWN` 改写为 `SUPPORTED_STATIC`，或用手工 assertion 补齐缺口：不可审计，
  且会掩盖真实依赖缺失。
- 先扩展 symbolic paths 再补 dependency/function model：路径覆盖依赖完整上游语义，
  先做只会重复产生同一批 blocker。

## Recovery Gates

1. 验证锁定的 Python、Clang、protoc、CUDA 头文件和依赖；工具链未满足时不宣称分析
   结论。
2. 读取现有 session artifact/lineage，按 gap 的 recovery obligation 仅扩展缺失源码
   scope，并生成通用 function models/contract artifacts。
3. 仅重跑受影响的 semantic lowering、boundary contracts、symbolic paths、proof、
   report 和 acceptance；保留旧 artifact，不覆盖历史结果。
4. 对最终报告执行 audit、artifact hash、input binding、evidence kind 和 dependency
   lineage 校验。满足上述证据条件后，结论才可从未知升级；否则可信地保持 `UNKNOWN`。

## Consequences

- 回归 session 可能继续是 `UNKNOWN`，但其原因、证据和下一步恢复动作可审计。
- 结论升级需要更多源码 scope、artifact 和 focused fixture 成本；这是换取通用、可复核
  结论的必要成本。
- 该决策适用于任意 `FunctionTarget`，`LogcumsumexpKernel` 只作为一个回归样例。
