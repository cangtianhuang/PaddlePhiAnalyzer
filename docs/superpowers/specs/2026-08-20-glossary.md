# 术语表

## 环境模式

`development` 是“能在当前机器完成分析”的模式；它接受本机已有工具版本，
但会记录真实版本，结果不能宣称经过固定环境验证。

`verified` 是“可复核发布”的模式；工具和 profile 必须符合锁文件中的精确要求。

## Profile

Profile 是一次解析所需的 Clang、CUDA headers、include 路径和 Paddle commit
的组合描述。开发 profile 可以临时由本机环境发现，验证 profile 来自锁定文件。

## Provenance

Provenance 是结果的来源标签。`local-discovery` 表示开发模式自动发现，`locked`
表示固定 profile。它不是分类结论，而是告诉读者结果的可信边界。

## 统一 Agent 入口

`paddle-phi-agent` 只负责创建工作目录、生成 Executor/Reviewer 任务和汇总结果。
它不代替子 Agent 阅读 Kernel，也不隐藏工具输出。
