# 结果语义

`BUG`：确定性 claim 证明通用契约在可满足路径上被违反，并保留输入、路径、源码位置和
artifact refs。

`UNKNOWN`：至少一个必要 proof obligation 未闭合，例如入口歧义、未解析依赖、未知契约、
路径预算耗尽或外部边界没有公开契约。UNKNOWN 是有效的正式结果，不等于工具崩溃。

`CLEAN_REJECT`：危险输入在危险操作前已确定性地返回或报错；必须说明拒绝条件和位置。

`SUPPORTED_STATIC`：声明范围内所有义务、依赖、路径和 artifact lineage 都闭合。它不
证明任意输入下的完整功能、设备运行或 GPU 正确性。

`agent_assertion`、自然语言推测、solver 的单独 `sat`、未校验源码阅读和缺失证据不能
改变结果。发现 BUG 时仍必须保留其他未知路径和 gap。
