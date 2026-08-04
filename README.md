# PaddlePhiAnalyzer

PaddlePhiAnalyzer 是一套面向 Agent 的只读 PHI 分析工具。Agent 负责理解一个 Kernel、选择必要依赖和解释报告；确定性工具负责版本校验、源码读取、路径计算、规则执行和证据保存。

一次工作只分析固定 Paddle commit 中的一个 Kernel，当前目标是：

```text
load / GPU / ALL_LAYOUT / float / phi::LoadKernel
```

项目关注空 Tensor、超大 Tensor、整数变小、计算溢出和明显的 GPU 启动参数错误。工具不修改或运行 Paddle，也不把静态检查结果当作完整正确性证明。

## 架构原则

```text
Agent 编排和解释
  -> Skill 规定流程和停止条件
  -> 确定性工具执行检查
  -> 运行目录保存状态和证据
  -> 报告工具生成机器报告和通俗报告
```

Agent 不能凭源码阅读直接给出“发现问题”或“当前规则内通过”，也不能跳过版本和状态门禁。完整架构见[面向 Agent 的工具集设计](docs/superpowers/specs/2026-08-04-agent-oriented-phi-analysis-toolkit-design.md)。核心分析逻辑见[单 Kernel 核心分析规范](docs/superpowers/specs/2026-07-30-phi-boundary-static-analyzer-design.md)。

## 核心流程

1. 在项目内使用独立 Paddle clone，并锁定 `develop` 的具体 commit。
2. 用目标配置固定一个注册项、源码和入口函数。
3. 确认源码干净、版本一致、注册唯一。
4. 只为当前入口准备同 commit 的编译信息和必要文件。
5. 只跟进当前入口实际调用、且与边界值有关的公共函数。
6. 根据当前 Kernel 的真实输入生成空 Tensor 和大 Tensor 条件。
7. 由确定性工具检查可行路径并执行规则。
8. Agent 调用报告工具，生成可重复、可人工复核的报告。

当前目标完成前不会分析其他 Kernel。

## 预期结果

每个目标最终得到一种主要结果：

| 用户看到的结果 | 内部常量 | 含义 |
|---|---|---|
| 发现问题 | `BUG` | 找到合法边界输入，可以到达已知错误 |
| 无法判断 | `UNKNOWN` | 相关源码、规则或路径没有分析完整 |
| 已提前拒绝 | `CLEAN_REJECT` | 危险输入在相关操作前已返回或报错 |
| 当前规则内通过 | `SUPPORTED_STATIC` | 已检查路径通过当前已有规则 |

“当前规则内通过”只说明当前规则没有发现问题，不代表真实运行一定正确。

## 固定输入

Paddle clone 位于 `.workspace/paddle/`，该目录不会提交到本仓库。版本与当前目标分别记录在：

- `configs/paddle-source.lock.json`
- `configs/analysis-target.json`

当前锁定 Paddle `develop@7b50774466bd4325e3e3bb77484c28fa898902ed`。不自动拉取 `develop`；升级版本时必须同时显式更新版本锁和目标配置，旧结果不能沿用。

开始分析前运行：

```bash
python -m tools.phi_boundary_analyzer.cli target-check \
  --source-lock configs/paddle-source.lock.json \
  --target configs/analysis-target.json \
  --project-root .
```

检查会确认官方仓库地址、分支、commit、浅 clone 状态、干净工作树和唯一注册入口。

## 当前进度

- 已建立注册读取、编译命令整理、Clang 源码读取、边界步骤提取、路径检查和结果分类的独立基础组件。
- 已在项目内 clone 官方 Paddle，并固定 `develop` 的具体 commit。
- 已把命令入口收紧为必须指定一个 Kernel。
- 已固定首个目标 `phi::LoadKernel`，并确认注册唯一匹配。
- 真实 Paddle 目前只贯通目标门禁；分析组件的闭环仍只在 fixture 中成立。
- 下一阶段先实现 Agent 工具协议、运行状态、证据目录、Skill 原型和未发布 Plugin 骨架，再接通真实 `LoadKernel`。

当前状态和后续步骤见[开发状态](docs/phi_boundary_analyzer/development-log.md)与[Agent 工具集和 `LoadKernel` 计划](docs/superpowers/plans/2026-08-04-agent-toolkit-load-kernel.md)。

## 安全边界

- 不修改 `.workspace/paddle/` 中的源码。
- 不构建或链接 Paddle，不运行 NVCC 或 GPU Kernel。
- 不初始化 CUDA，不修改 CUDA driver、`/usr/local/cuda` 或全局 CUDA 环境变量。
- Clang 只读取源码并生成结构化信息，不生成目标文件。
- 第三方子模块仅在当前目标确实需要时按需获取。

## 开发验证

```bash
python -m pytest -q test/tools/phi_boundary_analyzer
python -m ruff check tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer
python -m ruff format --check \
  tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer
python -m compileall -q \
  tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer
```

当前镜像和固定工具版本见[实验环境](docs/phi_boundary_analyzer/experimental-environment.md)。
