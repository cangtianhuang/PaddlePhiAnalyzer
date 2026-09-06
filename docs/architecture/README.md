# 架构索引

PaddlePhiAnalyzer 的外部入口是一次分析任务，而不是固定的阶段状态机。模块按职责组织：

| 职责 | Python 包 | 做什么 |
|---|---|---|
| 分析引擎 | `runtime` | 任务安全规则、证据来源、判断/缺口/操作记录、步骤名单、只读查询和外部约定 |
| 前端 | `frontend` | 分析对象、文件清单、注册发现、编译环境、语法树和语言事实 |
| 建模 | `modeling` | 中间表示、语义和依赖模型 |
| 分析 | `analysis` | 边界约定、符号路径和必须证明的事项 |
| 报告 | `reporting` | 同源的机器报告和 Markdown 报告 |

分析引擎只校验步骤的输入、输出、允许阅读范围、版本、副作用和来源链条，不规定调用顺序。不同实现可以使用不同步骤顺序，只要最终满足这次任务固定的验收标准。

固定的分析对象、显式的源码范围、全局证据仓库和现行步骤名单是唯一正式接口。

## 文档

- [首次进入介绍](../agent-onboarding.md)
- [分析工作方式](agent-workflow.md)
- [核心分析](core-analysis.md)
- [证据质量](evidence-quality.md)
- [开发环境](development-environment.md)
- [术语表](glossary.md)
- [ADR 0001: 一次任务只分析一个锁定版本的算子](../adr/0001-explorer-only-kernel-runtime.md)
- [ADR 0002: 用函数事实记录做依赖分析](../adr/0002-generic-function-evidence.md)
- [ADR 0003: 证据不足也可以正式收尾](../adr/0003-trusted-unknown-convergence.md)
- [开发循环状态](../dev-loop/README.md)
