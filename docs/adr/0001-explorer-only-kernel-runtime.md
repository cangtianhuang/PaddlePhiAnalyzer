---
status: accepted
---

# Explorer-Only Fixed-Kernel Runtime

PaddlePhiAnalyzer 曾同时维护 Explorer session/runtime、direct CLI、generic file target 和多套 bundle 持久化；这些边界无法共享同一套 scope、lineage 和 acceptance 语义。经过决策，产品收敛为固定 Paddle commit 的 PHI Kernel Explorer：Explorer Runtime 是唯一正式执行入口，Runtime ArtifactStore 是唯一正式证据持久化边界，旧 direct CLI、generic target、不可达 dependency-graph/function-model/selection 链和旧 bundle 输出全部 hard cutover，不提供旧结果迁移或兼容读取。

## Considered Options

- 长期保留 direct CLI 和 generic file analysis：拒绝，因为会继续维护第二套 target、输出和错误语义。
- 允许外部代码直接写 ArtifactStore 以补齐 dependency graph 输入：拒绝，因为这绕过 capability event、scope 和 lineage 校验。
- 通过 staged ArtifactStore 允许 adapter 写入：拒绝，adapter 只能返回未信任的 draft，正式 hash 和 graph 写入必须由 Runtime 完成。
- 保留 source lock 的 repository、branch、shallow 约束：拒绝，这些字段不属于同一源码 commit 的证据身份，且会拒绝合法 detached HEAD 或镜像 clone。

## Consequences

- `session-create` 固定 `KernelTarget`、source lock commit、profile 和 project-relative scope；提交不一致或 dirty Paddle workspace 时拒绝创建。
- 旧 `.workspace/*-artifacts` 不迁移；AST cache 可以保留，但不属于证据 lineage。
- `analysis.proof` 和 `report.analysis` 替代旧 generic proof/report 命名；未改变 payload 语义的其他 artifact schema 不因存储迁移而无意义升版。
- 未来重新引入 dependency modeling、外部 subprocess 或 generic target 时，必须作为新的 capability/ADR 设计，不恢复本 ADR 删除的兼容入口。
