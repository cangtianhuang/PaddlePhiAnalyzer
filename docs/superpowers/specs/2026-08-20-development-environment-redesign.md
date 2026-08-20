# 开发环境与统一 Agent 入口设计

## 背景

项目原先把一台 Ubuntu 机器上的 APT、Clang、CUDA 头文件和 profile 压缩成
一个固定锁。这样适合发布正式结果，但不适合开发者在不同机器安装和调试：
某个系统包被 hold 就会导致整个工具无法启动。

## 决策

项目提供两个环境模式：

* `verified`：沿用固定 profile、包哈希和精确版本要求，用于可发布的正式结果。
* `development`：使用机器已有的 `clang++` 和 CUDA headers，不执行 APT 操作，
  仍固定 Paddle commit，并把实际工具路径、版本和 `development` provenance 写入
  运行上下文。开发模式可以完整执行 Kernel 状态机并生成报告，但报告明确不是
  `verified` 正式结果。

默认仍是 `verified`，避免无意降低已有门禁。开发者显式设置
`PADDLE_PHI_ENV_MODE=development`，或执行：

```bash
scripts/bootstrap-analysis-environment.sh --check --mode development
PADDLE_PHI_ENV_MODE=development paddle-phi-agent check
```

## Python 包入口

安装项目后提供两个命令：

```bash
paddle-phi-analyzer ...  # 单个工具命令
paddle-phi-agent check|prepare|finalize ...  # Executor/Reviewer 编排
```

根目录 `paddle-phi-agent.sh` 继续保留，作为源码树中的便捷包装器；实际编排
逻辑只有 `tools.phi_boundary_analyzer.agent_workflow` 一份实现。

## 非目标

开发模式不会自动安装或修复系统包，不会修改 CUDA driver，不会伪造正式 profile，
也不会放开 Paddle commit 约束。Clang/CUDA 二进制暂不打包进 wheel，后续可通过
独立 profile archive 或容器分发。

