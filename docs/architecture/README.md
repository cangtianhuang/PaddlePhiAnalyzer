# 架构索引

PaddlePhiAnalyzer 按能力域组织源码、契约和测试：

| 能力域 | Python 包 | JSON schema | 主要职责 |
|---|---|---|---|
| 运行时 | `runtime` | `runtime` | 状态图、运行目录、证据、事件和完整性 |
| 前端 | `frontend` | `frontend` | 目标描述、文件清单、注册发现、可注册语言前端、Paddle 工作区、profile、编译资料和 Clang AST |
| 建模 | `modeling` | `modeling` | 输入、IR lowering、通用 Kernel 语义、依赖选择和函数模型 |
| 分析 | `analysis` | `analysis` | 边界条件、路径求解和分类 |
| 报告 | `reporting` | `reporting` | 机器报告、Markdown 报告和引用校验 |

`paddle_phi_analyzer.cli` 和 `paddle_phi_analyzer.agent_workflow` 是外部适配层，
不承载分析规则。运行时通过 `RunStore` 编排各能力域，状态和允许工具由
`runtime.state` 统一定义，证据写入由 `runtime.ledger` 负责。

## 文档

- [核心分析规则](core-analysis.md)
- [Agent 工作流](agent-workflow.md)
- [开发环境](development-environment.md)
- [术语表](glossary.md)
- [通用目标与文件清单](generic-targets.md)
- [通用 Kernel 路线图](generic-kernel-roadmap.md)
