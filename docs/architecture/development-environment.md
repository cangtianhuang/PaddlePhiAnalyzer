# 开发环境与统一 Agent 入口设计

## 背景

项目原先把一台 Ubuntu 机器上的 APT、Clang、CUDA 头文件和 profile 压缩成
一个固定锁。这样适合发布正式结果，但不适合开发者在不同机器安装和调试：
某个系统包被 hold 就会导致整个工具无法启动。

## 决策

项目使用唯一的 workspace 环境：所有用户态工具、Python 依赖、Clang、`protoc`
和 CUDA headers 都位于 `.workspace/`，由
`configs/workspace-environment.json` 锁定并记录版本。报告和开发运行使用同一
环境，不再区分 `verified` 与 `development`。

```bash
scripts/bootstrap-analysis-environment.sh --check
paddle-phi-agent check
```

## Python 包入口

安装项目后提供两个命令：

```bash
paddle-phi-analyzer ...  # 单个工具命令
paddle-phi-agent check|prepare|finalize ...  # Executor/Reviewer 编排
```

根目录 `paddle-phi-agent.sh` 继续保留，作为源码树中的便捷包装器；实际编排
逻辑只有 `paddle_phi_analyzer.agent_workflow` 一份实现。

## 非目标

安装脚本不会修改系统包或 CUDA driver，也不会放开 Paddle commit 约束。宿主仍需
提供 Linux kernel、glibc 和（若实际运行 GPU 才需要的）NVIDIA driver；分析器本身
不编译或运行 GPU Kernel。
