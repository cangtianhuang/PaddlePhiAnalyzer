# 术语表

## 工作环境

项目只有一个 workspace 环境。Python 依赖、Clang、`protoc`、CUDA headers 和
环境锁都位于 `.workspace/`；开发、通用报告和正式运行共享同一环境，不存在
`development` 与 `verified` 两套执行模式。

## Profile

Profile 是一次解析所需的 Clang、CUDA headers、include 路径和 Paddle commit
的组合描述。所有正式解析 profile 都来自锁定文件；通用词法前端不需要编译
profile，但仍记录前端编号和静态分析缺口。

## Provenance

Provenance 是结果的来源标签，例如 `locked` 表示固定 profile。它不是分类结论，
而是告诉读者结果使用的环境和输入来源。

## 统一 Agent 入口

`paddle-phi-agent` 只负责创建工作目录、生成 Executor/Reviewer 任务和汇总结果。
它不代替子 Agent 阅读 Kernel，也不隐藏工具输出。
