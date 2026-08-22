# 术语表

## Explorer

负责理解任务、选择 capability、解释 claim 和决定是否继续探索的外部 Agent。Explorer
不能修改安全 policy、伪造 artifact 或直接改写正式结果。

## Session

绑定单个 target、Paddle commit、profile、环境和 acceptance objective 的分析上下文。
一个 session 可以包含多个探索分支，但不能切换 target 或版本。

## Scope

session 当前允许读取的源码、配置、include、模板实例和外部边界集合。scope 扩展必须
通过 capability、留下理由和预算。

## Artifact

由输入 refs、工具版本、环境 fingerprint、schema、规范化参数和内容 hash 确定的不可变
结构化资料。artifact 可以被多个 session 引用，但必须重新校验 lineage。

## Claim

关于源码或分析结果的结构化声明。`observed`、`derived`、`proved` 可以进入 acceptance；
`agent_assertion` 只能作为解释材料。

## Gap

阻止某项证明义务闭合的结构化缺口。Gap 必须说明代码、证据、影响义务和可能的恢复能力。

## Capability

一个声明输入、输出、effects、限制和失败模式的确定性工具 adapter。Runtime 负责验证
capability contract，Explorer 决定调用时机。

## Acceptance objective

版本化的分析目标和 proof obligations。不同探索路径可以达到同一 objective；缺少义务
不能产生 `SUPPORTED_STATIC`。

## Review artifact

可选的独立复核资料，只能追加引用、疑问和意见，不能覆盖原始 claim，也不阻塞 `UNKNOWN`
报告的 finalize。
