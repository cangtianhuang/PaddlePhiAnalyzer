# 架构索引

PaddlePhiAnalyzer 的外部 seam 是 Explorer session，而不是固定的阶段状态机。模块按
能力域组织：

| 能力域 | Python 包 | 责任 |
|---|---|---|
| Runtime | `runtime` | session policy、artifact lineage、claim/gap/event、capability registry、只读 evidence inspection 和显式 external contract |
| Frontend | `frontend` | target、inventory、注册发现、profile、AST 和语言事实 |
| Modeling | `modeling` | IR、语义和依赖模型 |
| Analysis | `analysis` | 边界契约、符号路径和 proof obligations |
| Reporting | `reporting` | 同源机器报告和 Markdown 报告 |

Runtime 只校验 capability 的输入、输出、scope、版本、effects 和 lineage，不规定调用
顺序。不同实现可以使用不同 recipe，只要最终满足 session 固定的 acceptance objective。

当前代码仍处于收敛前状态；`generic-targets.md` 和旧 migration 文档保留现状实现的
参考，最终目标、删除范围和阶段门禁以 [Runtime convergence plan](convergence-plan.md)
及 [ADR 0001](../adr/0001-explorer-only-kernel-runtime.md) 为准。Phase 5 完成后再删除
这些旧入口的文档。

## 文档

- [Explorer 工作流](agent-workflow.md)
- [核心分析](core-analysis.md)
- [通用 Kernel 路线图](generic-kernel-roadmap.md)
- [Explorer evidence quality plan](explorer-evidence-quality-plan.md)
- [开发环境](development-environment.md)
- [术语表](glossary.md)
- [通用目标](generic-targets.md)
- [Explorer execution migration plan](explorer-execution-migration-plan.md)
- [Runtime convergence plan](convergence-plan.md)
- [ADR 0001: Explorer-only fixed-kernel runtime](../adr/0001-explorer-only-kernel-runtime.md)
