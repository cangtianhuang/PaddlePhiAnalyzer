# PaddlePhiAnalyzer

PaddlePhiAnalyzer 是一套供外部 Agent 调用的只读 PHI 分析工具。项目不创建或运行 Agent；外部 Agent 负责理解一个 Kernel、选择必要依赖和解释报告，确定性工具负责版本校验、源码读取、路径计算、规则执行和证据保存。

一次工作只分析固定 Paddle commit 中的一个 Kernel，当前目标是：

```text
load / GPU / ALL_LAYOUT / float / phi::LoadKernel
```

项目关注空 Tensor、超大 Tensor、整数变小、计算溢出和明显的 GPU 启动参数错误。工具不修改或运行 Paddle，也不把静态检查结果当作完整正确性证明。

## 架构原则

```text
外部 Agent 读取 AGENTS.md 或项目 Skill
  -> 按工具返回状态编排和解释
  -> 确定性工具执行检查
  -> 运行目录保存状态和证据
  -> 报告工具生成机器报告和通俗报告
```

外部 Agent 不能凭源码阅读直接给出“发现问题”或“当前规则内通过”，也不能跳过版本和状态门禁。进入仓库后的第一入口是 `AGENTS.md`；支持 Plugin 的环境可以加载 `plugins/paddle-phi-analyzer/`。完整架构见[面向 Agent 的工具集设计](docs/superpowers/specs/2026-08-04-agent-oriented-phi-analysis-toolkit-design.md)。

## 核心流程

1. 在项目内使用独立 Paddle clone，并锁定 `develop` 的具体 commit。
2. 用目标配置固定一个注册项、源码和入口函数。
3. 确认源码干净、版本一致、注册唯一。
4. 只为当前入口准备同 commit 的编译信息和必要文件。
5. 只跟进当前入口实际调用、且与边界值有关的公共函数。
6. 根据当前 Kernel 的真实输入生成空 Tensor 和大 Tensor 条件。
7. 由确定性工具检查可行路径并执行规则。
8. 外部 Agent 调用报告工具，生成可重复、可人工复核的报告。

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
- `configs/header-profile.lock.json`

当前锁定 Paddle `develop@7b50774466bd4325e3e3bb77484c28fa898902ed`。不自动拉取 `develop`；升级版本时必须同时显式更新版本锁和目标配置，旧结果不能沿用。

## 固定环境

当前镜像的系统工具和 Python 开发依赖由脚本统一检查：

```bash
scripts/bootstrap-analysis-environment.sh --check
```

首次准备镜像或检查失败时，以 root 执行固定安装：

```bash
scripts/bootstrap-analysis-environment.sh --install
```

脚本只安装固定版本的 Clang 20、`protoc` 和项目 `.venv`。APT 安装前会模拟事务；任何 NVIDIA/CUDA 包变化都会停止。安装后还会确认 CUDA 软链接和驱动版本没有变化。Plugin 包装脚本会优先使用项目 `.venv`。

外部 Agent 进入仓库后先运行：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-list --project-root .
```

没有相同配置的运行时创建：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-create \
  --source-lock configs/paddle-source.lock.json \
  --target configs/analysis-target.json \
  --project-root .
```

然后根据返回的 `run_id` 和 `next_allowed_tools` 继续。首步 `run-target-check` 会确认官方仓库地址、分支、commit、浅 clone 状态、干净工作树和唯一注册入口。检查通过后，工具依次准备最小编译资料、读取入口、描述输入、列出依赖并保存外部 Agent 的范围选择。`run-dependency-source-read` 一次读取一个被选依赖；`run-dependency-model` 再用固定解析环境提取该依赖的重载、条件、调用、对象读写关系和明确缺口。模型中的新调用完成选择和源码读取后，`run-model-call-model` 逐项建立相同格式的函数模型，不会自动递归展开。`run-boundary-compose` 把入口、首轮依赖和已选调用连接起来；`run-boundary-condition-build` 再从固定 AST 恢复调用参数，并整理文件、偏移、shape、字节数、输出和类型转换条件。`run-path-check` 使用这些条件列出主要路径，并把无法继续的原因挂到对应路径。`run-classify` 最后综合全部路径，保留逐条结果和原始缺口，并产生当前主要结果。无法确认的对应关系或限制不会被补成通过。

## 当前进度

这里需要区分两个进度：框架开发进度说明工具集具备哪些能力；正式运行状态只说明当前固定目标已经用这些工具走到哪里。Paddle 源码在框架开发中是验收样例，不是当前要修改的产品代码。

- 已建立注册读取、编译命令整理、Clang 源码读取、边界步骤提取、路径检查和结果分类的独立基础组件。
- 已在项目内 clone 官方 Paddle，并固定 `develop` 的具体 commit。
- 已把命令入口收紧为必须指定一个 Kernel。
- 已固定首个目标 `phi::LoadKernel`，并确认注册唯一匹配。
- 已建立 `AGENTS.md`、项目内 Skill/Plugin、运行发现、创建、完整性审计、状态查询和目标门禁接口。
- 已将同版本生成头文件、最小编译记录和固定 profile 接入运行状态，资料被改动时完整性检查会停止。
- 真实 Paddle 目前贯通到 `CLASSIFIED`，输入、两轮依赖选择、受限源码、函数模型、统一边界资料、边界条件、路径和分类资料均已保存并由状态查询复核。
- 当前记录 6 个入口参数、5 个边界相关参数、9 条条件和 3 个未确认项；依赖列表有 4 类候选、5 个调用位置。
- 阶段 A、阶段 B 已完成；阶段 C 已完成输入描述、首轮依赖选择、受限源码读取、通用依赖函数建模和模型调用范围选择。三个反序列化重载、GPU `CastKernel` 的通用模板与本次 `float/GPUContext` 版本均被分开保存，标准库边界仍保留明确缺口。
- 模型中的 60 条调用记录已压缩为 16 个选择项，另有 24 条低价值调用留下过滤记录。当前选择继续跟进 7 项，包括 `TensorFromStream`、流读取、尺寸分配、`CastCUDAKernel` 和输出别名路径。
- 条件工具完整对应 5 条调用连接，并为其余 6 条保留缺失模型或歧义；文件偏移、shape、字节数、输出和类型转换均已有确认项与未确认项。
- 路径工具列出 7 条主要路径：2 条在入口提前拒绝，5 条因读取、大小范围或转换资料不完整而无法判断。分类工具因此给出整体 `UNKNOWN`，并保留全部 47 个原始缺口；这些缺口归并为 7 类待确认资料，不代表发现了 47 个问题。
- 下一阶段生成并校验统一的 `report.json` 和通俗 `report.md`；当前还没有可交付的最终报告。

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
