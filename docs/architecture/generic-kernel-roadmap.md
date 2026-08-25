# 通用 Kernel 迁移路线图

目标是让不同实现模板通过不同探索路径达到同一组通用 proof obligations，不按 Kernel
名称注册专用规则。

## 阶段

1. **Hard cutover**：删除旧结果、角色编排、线性 runtime、阶段 bundle、旧 schema 和旧测试；
   建立 session/artifact/claim/gap/event/policy 契约。
2. **Runtime graph**：实现全局 immutable artifact store、scope policy、事件 lineage、
   session snapshot 和完整性冻结。
3. **Capability adapters**：已迁移 inventory、AST、semantic、boundary、symbolic-path、
   proof 和 report。每项 capability 独立声明输入、输出、effects 和失败模式，
   registry 会执行 policy effects、输入/输出 kind、artifact hash 和结果状态契约。
4. **Semantic coverage**：`modeling.semantic-lower` 已接入入口解析和 IR/kernel model，
   `analysis.boundary-contracts` 已接入输入、调用、条件、内存和 launch 事实，
   `analysis.symbolic-paths` 已接入有限分支枚举和 Z3 可满足性，
   `analysis.proof` 已接入 semantic/contract/path proof obligations，
   `report.analysis` 已接入可追溯 JSON/Markdown 呈现，
   `analysis.acceptance` 已接入 BUG/CLEAN_REJECT/SUPPORTED_STATIC/UNKNOWN gate；注册宏的
   未展开 backend/dtype 集合会以 kernel-discovery gap 保留；重载/模板绑定已保留未决注册
   宏，跨函数参数与返回值现在显式保存契约和 unknown gap；整数域、区间运算和溢出证据
   已统一保守建模；循环初始化、步长、有限上界和归纳不变量已统一保守建模；继续补全
   内存 bytes、offset 和 capacity 证据已按参数范围保守拆分；launch geometry 与 thread-index
   证据也已拆分；依赖传递闭包和 external boundary summary 已统一保守建模；未知事实一律
   保留为 gap。当前 semantic lowering 中的 kernel model 和 dependency closure 仍是内部
   迁移事实；通用 function model 与 trusted contract 的公共边界见 [ADR 0002](../adr/0002-generic-function-evidence.md)。
5. **Path and proof**：扩展整数范围、溢出、循环摘要、内存和 launch 契约，建立 objective
   acceptance gate。
6. **Explorer evaluation**：已测试动态顺序、图分支、替代工具、recoverable 重试路径、
   lineage 错配阻断、scope 扩展、篡改冻结、UNKNOWN 传播和 CLI finalize；证据冲突与可选
   review 已作为独立 capability 接入，不恢复固定角色或流程。
7. **Generic function evidence (implemented vertical slice)**：已固定并注册
   `function-model-v1`、`dependency-closure-v1`、deterministic external contract extraction、
   derived review、semantic contract binding 和 report/acceptance lineage。通用 fixture
   矩阵仍持续扩展；`LogcumsumexpKernel` 只作为一个回归样例，不得引入 kernel-specific 分支。
8. **Trusted convergence recovery (in progress)**：按 [ADR 0003](../adr/0003-trusted-unknown-convergence.md)
   采用 UNKNOWN-first、dependency-first 顺序。先验证锁定工具链，再按 recovery obligation
   扩展源码 scope、补齐通用 function model 或 deterministic contract，最后只重跑受影响的
   semantic/boundary/path/proof/report/acceptance 节点。工具链缺失、上游 gap、冲突或 lineage
   不一致时保持可审计的 `UNKNOWN`；不得用 assertion 或 kernel-specific 规则升级结论。

详细的 execution seam、draft 协议、acceptance 结果模型和阶段门禁见
[Runtime convergence plan](convergence-plan.md)。

## 不变量

所有 artifact 必须绑定 source、command、profile、environment 和工具版本 hash。只有
`observed`/`derived`/`proved` claim 可以参与 acceptance；任一 unresolved gap 都禁止
`SUPPORTED_STATIC`。不编译、链接或运行 Paddle/GPU。
