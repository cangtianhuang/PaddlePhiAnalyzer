# PaddlePhiAnalyzer 当前状态

**更新时间：** 2026-08-20

**当前方向：** 面向外部 Agent 的分析工具集

**首个目标：** `load / GPU / float / phi::LoadKernel`

## 1. 工作方式

一次只分析一个固定 Paddle commit 中的一个 Kernel 版本。外部 Agent 进入仓库后负责按状态选择工具、跟进相关依赖和解释报告；项目不创建 Agent。版本校验、源码事实、路径检查、分类和证据保存由确定性工具完成。

完整架构见 `docs/superpowers/specs/2026-08-04-agent-oriented-phi-analysis-toolkit-design.md`。单 Kernel 的检查内容保持不变。

用户看到的四种结果为：

| 结果 | 内部常量 | 说明 |
|---|---|---|
| 发现问题 | `BUG` | 有合法边界输入可以到达已知错误 |
| 无法判断 | `UNKNOWN` | 源码或检查规则没有分析完整 |
| 已提前拒绝 | `CLEAN_REJECT` | 危险输入在相关操作前已返回或报错 |
| 当前规则内通过 | `SUPPORTED_STATIC` | 已分析路径通过当前已有规则 |

最后一种结果不是完整安全证明。

## 2. 固定源码

项目内已建立独立 clone：

```text
.workspace/paddle/
```

当前锁定：

```text
仓库: https://github.com/PaddlePaddle/Paddle.git
分支: develop
commit: 7b50774466bd4325e3e3bb77484c28fa898902ed
clone: 浅 clone，工作树干净
```

32 个第三方子模块的版本已由 Paddle commit 固定，但尚未下载。本次只按 `LoadKernel` 的实际需要初始化依赖。

## 3. 单 Kernel 目标

`configs/analysis-target.json` 固定：

```text
目标编号: load-gpu-float
注册: load / GPU / ALL_LAYOUT / float
入口: phi::LoadKernel
源码: paddle/phi/kernels/gpu/load_kernel.cu:17
```

目标检查已确认：

- remote、分支和 commit 与版本锁一致。
- Paddle 工作区没有修改。
- 目标配置绑定相同 commit。
- 目标注册唯一对应 `phi::LoadKernel`。

最新正式运行：

```text
run_id: load-gpu-float-20260812T023132Z-f9687d6c
state: REPORTED
integrity: verified
tool_version: 0.1.19
revision_of: load-gpu-float-20260811T101827Z-b0017764
classification evidence: 6adf1f8dd765a9cc995f62b347af498c48d07287dc1bad9fad1595bbb73b4f02
report evidence: d2a530b7b826a5261202e1c9387766544121cefad3a840c588bf128f5a3b7980
result: BUG
paths: 3 CLEAN_REJECT + 4 BUG
findings: 4
gaps: 0
```

本轮首先处理旧运行的 47 项原始缺口。结果不是简单删除数字：

- 25 项源码模型问题通过补齐常见 C++ 语法、正确解析头文件上下文和识别类外成员定义消除。
- 6 项调用参数问题由固定 AST 逐项恢复，最新运行的 10 条连接全部对应成功。
- 3 项入口参数问题、3 项停止展开问题、3 项外部源码问题和 1 项路径输入问题，通过更准确的用途判断、范围规则、标准库公开接口和文件打开失败条件消除。
- 6 项边界限制中，GPU 转换和复制模型已确认完整；其余 4 项转为确定问题：文件短读未检查、偏移乘法未检查、外部 shape 未完整检查、字节数乘法未检查。

因此旧 47 项最终收敛为 4 项确定发现和 0 项未确认资料。旧运行及其证据保持不变，下面的长记录作为历史保留，不再代表当前状态。

旧正式运行（历史）：

```text
run_id: load-gpu-float-20260804T085124Z-73bfc151
state: CLASSIFIED
integrity: verified
tool_version: 0.1.16
build evidence: d4a02595b237c108ed7935e9f0bd2d363371e0ce47184e8e0c1d24d1ce7c9f34
source evidence: 0c503ef4be771bce1044ceef464951bf65d66610c67be9a9521871ddf13bee90
input evidence: 2492ff3cc717e7ebe415c22c45df081054eb435777897e888a8df06661142a8e
dependency evidence: b35ad5bd3eb6ddc5733b8bd3cc1e971d5843d1f22d81bdc0bdfd2c28afcb5434
selection evidence: 3a66646c6e8c00640607cd81227848d97e1380f090ea4c8f3f3b296f3633c3ff
dtype source evidence: 29de01fe855e4287d90ec40cdef94bdc844ea14be09f4c553260cd3688805c3f
ifstream source evidence: 996c0ac03d4ddeebef17fd7a308f6129fe6fd1c3c5d0d13326cf425a6a6e51c9
deserialize source evidence: 5765e1baa684a2d85fe4fbca85f2425f67b45d8e1f411bed5e7bb2376436c141
cast source evidence: 29c5862ac497102603a7d48dc8c2d3237efde405a7ae0aeaad61f574d2202a38
dtype model evidence: 008ab775816f321020b28590c9a7d99454694ff5c7e7cda1b6a9f1270a06548e
ifstream model evidence: 78c05f35172bbd1a0c1f7327fc792acb9af4261f3bcba23854484b513553033b
deserialize model evidence: b77ebe1fe094ed57445333542a17f12519a66a2a7193f52301f3e76a3ec5097c
cast model evidence: a9cff387084e8d8c261c5ab2f6d90c43ffbec5111cfbdbae51d94c10b3537cbc
model call evidence: 4cc08c8c549034d2ca9c392a31a11e3c72911c34d8f893bfc0b19628362f5c1c
model call selection evidence: 3953249b0fb2566b387a8a64755b2e3e071c972914d66c75184faea312166465
model call source evidence:
  1932ccbe1ee89f790ea6fc4f253777da9efaa8b5eb2638b7fade986fa57da1c5
  8935051eed1157f6e3f6a0addddae7d15696e09c415881fd9a826bf11be86e6a
  0bbfd93a4cb64f81940a7a0cf88c56376d51bc6af8e67e1f1ad8d8b81e3f9dac
  4d7ef0a58410b0521bb19b48279dc54bf92d3b2b0b4c3a0313550a794ca5b82b
  1d0ebcbf62c8ba7bf2f01ba3d9d1bae9e2c4afb88aa8725e08311a9071e4de31
  800d7555f5540badcbc4068bf41ea7e4296f48ed28180fd4aa57df03af554382
  9d6f9cddf722df799227320e0035e6182071401d0d403ff29ccb89678af8455d
model call model evidence:
  d1148f3cc2b4fe2661560299979e1a4686e51bce6c84cc3502f097288b6466a3
  9120020245a5a442130dc4489df317204ecd607a823418f5e436d7530524d34d
  53ec42bf43631a79c582399fcee834c36f19d89764fc363db3caa06e5e30c711
  7223c7d90a69cae6978866bdfdba12bbf8366b373127e8d2d614bb51e7a8bf4d
  27b466892a532cd5454a8a9eabc6a978045ac1ce318c66d89b845109c748b1ee
  e3c7d8d75b7a24e12cbab46cb344570e02835545d8aac4ed86a342d9050c9ec9
  cffad490e39c7a2ff76476fdb822bd906ea179ad3d1080455efd6356dcc1810f
boundary evidence: 70a72db01d37aa585e213927c7520f5d2ef11eeb408442cd541a9bdaf8be1dbc
boundary condition evidence: 37c2777f7e11d65b339672e364c18939022a9d2ad487db797adee57a164d6420
path evidence: f9c9242c2ccd4c56dc43b28d946108d84aca410f19cd671efee2b470704e4c69
classification evidence: 45dda3f6566b18542006b7a2881cb1073803e5b77f5bd5be8749957a1788fec5
```

## 4. 已有基础

- 读取 Kernel 注册并生成稳定编号。
- 从真实编译命令恢复头文件路径和宏定义。
- 使用固定 Clang 和 CUDA 12.8 头文件读取源码，不生成目标文件。
- 保留 Tensor 元素数量、整数类型转换、条件、返回和 GPU 启动信息。
- 使用约束求解器检查空 Tensor、大 Tensor 和整数变小路径。
- 检查 grid/block 为 0 和相关整数变小问题。
- 无法理解的相关源码会得到“无法判断”，不会被当作通过。

当前真实 Paddle 已有可恢复运行、版本、目标、注册检查、同版本编译资料、入口 AST、输入描述、依赖候选、范围选择、统一边界资料、边界条件、路径和分类资料。`run-status` 会复核这些资料、证据和事件链。输入工具不会把缺失条件补成合法输入；范围选择要求每个候选都有决定和理由，但不会把选择当作依赖分析结论。正式分类已经通过真实目标验收；统一报告仍只在小型 fixture 中形成过闭环。

外部 Agent 入口、项目内 Plugin、`analyze-phi-kernel` Skill、运行发现/创建/状态查询和目标门禁已经建立。项目内没有 Agent 实现。

## 5. 当前环境

- Ubuntu 24.04.4，Python 3.12.13。
- Clang 20.1.2。
- 系统 CUDA 仍为 13.2，未修改驱动和 CUDA 软链接。
- 分析专用 CUDA 12.8 头文件校验通过。
- 当前镜像原本缺少 profile 指定的 `/usr/bin/clang++-20`；已从 Ubuntu 仓库安装 Clang 20.1.2 及其运行库。安装未改动 NVIDIA/CUDA 包，CUDA 软链接仍为 13.2，驱动仍为 580.126.09。
- 已增加 `scripts/bootstrap-analysis-environment.sh`，固定安装 Clang、`protoc` 和项目 `.venv`，并在安装前后保护 CUDA 与驱动状态。
- 分析器 194 项测试通过，Ruff、格式和 Python 语法检查通过。
- Skill、Plugin、22 个 JSON Schema、真实运行记录、分类和报告清单校验通过。
- 真实 `target-check` 返回 `ready`，稳定编号为
  `load/GPU/ALL_LAYOUT/float/paddle/phi/kernels/gpu/load_kernel.cu:17`。
- 真实 `run-source-read` 返回 `ok`，记录 1107 个 AST 节点和 15 行 Clang 诊断；重复执行得到相同证据编号。
- 真实 `run-input-describe` 记录 6 个入口参数、5 个边界相关参数和 9 条条件。`file_path`、`shape`、`load_as_fp16` 没有发现直接函数条件，保留为 3 个未确认项。
- 真实 `run-dependency-list` 列出 4 类候选和 5 个调用位置：文件流构造、两处反序列化、输出类型读取和类型转换。候选原始状态均为 `unreviewed`。
- `run-dependency-select` 已校验并保存 4 项 `follow` 决定及理由，没有排除候选。
- `run-dependency-source-read` 一次只处理一个已选候选。它精确保存 `DenseTensor::dtype` 的一行定义；为 `DeserializeFromStream` 和 GPU `CastKernel` 保存受限源码并标明需要在当前运行中继续建模；把 `std::ifstream` 记录为 Paddle 外部边界。
- 第一版同名成员定位曾把 `dtype()` 错指向 `Scalar::dtype()`。旧证据未删除或改写；新版加入接收者类型检查，并追加更正证据，现定位为 `paddle/phi/core/dense_tensor.h:142`。
- `run-dependency-model` 每次只处理一个已有源码候选，并绑定最近一次已审计的源码证据。当前已建立 1 个 `dtype` 模型、3 个反序列化重载模型，以及 `CastKernel` 的通用模板和本次 `float/GPUContext` 版本；标准库边界形成明确缺口。
- 依赖模型保存固定解析命令、AST、诊断、参数、条件、返回、直接调用、对象读写关系、新调用候选和未支持项。首版模型记录的内部运行编号有误，旧证据未改写；`0.1.9` 追加更正资料并增加身份校验。
- `run-model-call-list` 将 60 条模型调用记录按父依赖和函数名合并为 16 个选择项，并为 24 条低价值调用保存过滤分类和原因。过滤只覆盖编译器内建、错误文字处理、对象移动和语言运算符，不隐藏普通 Paddle 调用。
- `run-model-call-select` 已保存 16 项决定：继续跟进 7 项，排除 9 项。保留项为 `Convert`、`TensorFromStream`、流读取、尺寸调整、`CastCUDAKernel`、`Copy` 和 `IsSharedWith`。
- `run-model-call-source-read` 已逐项保存 7 项的查找范围、原文件哈希、源码片段和缺口。流读取和尺寸调整因接收者类型未确认而记录为外部边界；`IsSharedWith` 只找到声明，保留为未解决；其余项目保存了受限 Paddle 定义。第一版尺寸调整资料曾命中无关的同名函数，旧证据未改写；`0.1.11` 追加更正资料。当前事件和证据均为 47 条，完整性为 `verified`。
- `run-model-call-model` 已逐项建立 7 份模型。`Convert` 保存 6 个函数，`TensorFromStream` 保存 2 个函数，`Copy` 保存 10 个函数，三者仍有未支持语法；`read`、`resize` 和 `IsSharedWith` 直接保留源码缺口；`CastCUDAKernel` 的固定解析失败并保留 2 个缺口。当前事件和证据均为 54 条，完整性为 `verified`。
- `run-boundary-compose` 已把入口、4 个首轮依赖和 7 个模型调用连接成统一资料，共 12 个范围节点、11 条调用连接和 160 个步骤。调用实参与被调参数尚未逐项对应，连同输入、源码、解析和未展开调用问题，共保留 45 个缺口。当前事件和证据均为 55 条，完整性为 `verified`；资料没有分类字段。
- `run-boundary-condition-build` 使用已有固定 AST 检查 11 条调用连接和 23 个调用位置。`DeserializeFromStream`、`dtype`、`CastKernel`、`TensorFromStream` 和 `Copy` 已完整对应；标准库构造、`read`、`resize`、`CastCUDAKernel` 和 `IsSharedWith` 只恢复到实参；`Convert` 保留同一宏位置的两种不同实参。工具记录 17 条条件，其中 11 条已确认、6 条未确认；5 个旧参数缺口已解决，当前剩余 46 个缺口。事件和证据均为 56 条，完整性为 `verified`，分类仍为空。
- `run-path-check` 使用明确限定的 `load-kernel-v1` 规则列出 7 条主要路径，Z3 确认这些场景的条件均可同时成立。空输出和非法负偏移两条路径在入口提前拒绝；文件打开失败路径缺少完整检查条件；其余 4 条读取路径因文件长度、大小范围、调用模型或 GPU 转换缺口而无法判断。46 个上游缺口原样保留，并新增 1 个路径规则输入缺口。重复执行得到相同证据编号；当前事件和证据均为 57 条，完整性为 `verified`，分类仍为空。
- `run-classify` 使用 `path-classification-v1` 综合全部路径。2 条入口拒绝路径得到 `CLEAN_REJECT`，另外 5 条仍为 `UNKNOWN`，所以整体结果为 `UNKNOWN`。全部 47 个原始缺口继续保留，并归并为 7 类：源码模型 25 项、调用参数对应 6 项、关键边界限制 6 项、入口参数限制 3 项、按计划停止展开 3 项、外部实现 3 项、路径规则输入 1 项。这些数字表示待确认资料，不是发现了 47 个问题。重复执行得到相同证据编号；当前事件和证据均为 58 条，完整性为 `verified`。

## 6. 后续工作

1. 为 4 项发现补充更具体的源码位置和修复建议，但不能修改固定 Paddle clone。
2. 增加报告层的端到端恢复和损坏检测测试。
3. 审核当前 `LoadKernel` 报告后，再决定是否进入第二个 Kernel。

### 开发锚点

- 当前开发对象是 PaddlePhiAnalyzer 的通用工具、状态机和证据格式，不是修改或专项研究 Paddle PHI 实现。
- `load-gpu-float` 是唯一验收目标；`DeserializeFromStream`、`DenseTensor::dtype` 和 `CastKernel` 都只是该目标调用图中的依赖节点。
- 正式运行已到达 `REPORTED`。整体结果是 `BUG`；3 条路径提前拒绝，另外 4 条路径确认会到达缺少检查的位置。
- `run-model-call-source-read` 一次只接受一个 `follow` 候选，保存查找路径、原文件哈希、源码片段和缺口。`read` 和 `resize` 被记录为外部边界；`Convert`、`TensorFromStream`、`CastCUDAKernel`、`Copy` 保存了受限定义，`IsSharedWith` 只保存到声明。
- 下一项应从分类资料生成同源的 `report.json` 和通俗 `report.md`，再校验其中的 commit、目标、源码位置和证据编号；不能跟进模型中新列出的调用，也不能默认递归展开。
- `CastKernel` 被保留是因为它是 `LoadKernel` 的直接条件调用，并以同一个 `out` 读写转换结果，可用于验收后端定位和对象关系提取。`CastCUDAKernel` 已由新工具生成候选、选择跟进并固定源码；函数模型也已尝试建立，但固定解析失败，当前保留 2 个明确缺口，不能手工补成已完成结论。

## 7. 调整后的开发阶段

### 阶段 A：Agent 工具协议

本阶段已完成。统一 JSON 输出、`run_id`、运行发现、状态查询、证据编号、原子写入、运行锁、目标门禁、`AGENTS.md`、Skill 和项目内 Plugin 均已实现。`run-status` 会核对固定配置、证据内容编号、证据归属、事件顺序和最终状态。跨运行证据、状态跳步、重复执行、错误恢复、源码伪指令和错误文字注入已有回归测试；真实外部 Agent 流程已按 `run-list -> run-status -> run-target-check -> run-status` 完成复查。

### 阶段 B：真实 `LoadKernel` 纵向闭环

已确认当前目标不需要初始化第三方子模块。`run-build-prepare` 已从当前 commit 的 `framework.proto` 生成头文件，并把最小编译记录和固定 profile 接入 `run_id`。`run-source-read` 已使用这些资料读取真实 `LoadKernel`，保存 1107 个规范化 AST 节点和完整诊断。所有文件都在分析运行目录中，不修改 Paddle。旧 commit profile、被改动的输入或产物都会被硬门禁拒绝。

### 阶段 C：输入与公共函数

已为 `file_path`、`seek`、`shape`、`load_as_fp16` 和 `out` 建立可复核的输入描述，并确定性列出 `std::ifstream`、`DeserializeFromStream`、`DenseTensor::dtype` 和 `CastKernel`。4 项首轮决定均已有受限源码资料或明确外部边界，依赖模型工具也已通过这些候选完成验收。模型调用已经经过第二轮受控选择，7 个 `follow` 项也已逐项固定源码并建立模型；边界条件也已连接，不启动专项分析。

### 阶段 D：已选调用模型

本阶段已完成。7 个已选调用均已建立同一格式的参数、条件、返回值、对象读写和新调用记录，或保存明确缺口。模型中新列出的调用只作为记录，尚未开始第三轮范围选择。

### 阶段 E：规则与统一报告

统一边界资料、7 条主要路径、正式分类和双格式报告已经生成并绑定全部上游证据。当前整体结果为 `BUG`，包含 3 条提前拒绝路径、4 条问题路径、4 项确定发现和 0 项资料缺口。`report.json` 面向工具，`report.md` 面向人工阅读；两者由同一分类资料生成并校验哈希。

### 阶段 F：外部 Agent 接入稳定化

框架接口、Skill、Plugin、状态机、证据链、双格式报告和自动验收循环已经完成。当前镜像已尝试启动真实执行 Agent，但因 `ducx` 不在 `PATH` 返回 `127`，所以尚未真正运行执行 Agent 或审查 Agent，也没有创建新的正式 Kernel 运行。

计划文件：`docs/superpowers/plans/2026-08-12-agent-framework-acceptance.md`。

早期验收循环曾由 `scripts/run-agent-acceptance-loop.sh` 创建任务目录并汇总子 Agent 结果；该入口已由根目录 `./paddle-phi-agent.sh` 取代。历史验收未启动 ducX 子进程，相关结果仅用于记录框架演进，不作为当前操作方式。

当前测试总数：197 项。

`LoadKernel` 完成前不启动其他 Kernel。

## 8. 调整后的开发阶段

### 阶段 G：统一 Agent 入口收敛（已完成）

根目录统一入口 `./paddle-phi-agent.sh` 已实现。它只负责准备工作目录和任务材料、检查前置条件、汇总两个子 Agent 的结构化结果；它不会启动 Agent，也不会自行分析 Kernel 或修改正式运行。

当前入口命令为：

```bash
./paddle-phi-agent.sh check
./paddle-phi-agent.sh prepare --mode kernel --target configs/analysis-target.json
./paddle-phi-agent.sh finalize --run-dir <run-dir> \
  --executor-exit-code <code> --reviewer-exit-code <code>
```

三方职责固定如下：

- 主 Agent 读取任务材料，先创建 Executor，确认 Executor 的日志和结果后，再创建 Reviewer；最后结合工具输出、两份日志和 `leader-summary` 编写通俗、可追溯的最终说明。
- Executor 负责调用 `phi-tool run-*` 并分析指定 Kernel 或文件。Kernel 模式必须从 `run-list` 开始并遵守 `next_allowed_tools`；File 模式只能检查 manifest 指定的文件或临时 fixture。它必须记录命令、退出码、`run_id`、`evidence_id`、缺口和结论。
- Reviewer 独立复核 Executor 的操作、状态转换、证据归属、报告一致性和结论依据，同时检查测试框架、工具接口、文档及 Executor 是否存在需要修复的问题。

当前流程采用严格失败策略：缺少必需环境、工具返回错误、状态或完整性校验失败时立即停止，不重试、不创建替代运行、不修复正式运行目录，也不把资料缺失当作通过。子 Agent 由主 Agent 创建；`ducX` 或任何其他内置 Agent 启动命令不是当前流程的一部分。

阶段 F 中关于旧验收循环的记录（包括曾经检查 `ducX` 不在 `PATH`、任务生成和摘要校验等事实）仅用于保留历史演进，不再作为当前操作说明。旧的 `scripts/run-agent-acceptance-loop.sh/.py` 及其专用测试已删除；统一入口的行为由 `test/test_agent_workflow.py` 覆盖。`phi-tool run-*`、状态机、证据链、报告 schema 和底层解析实现继续作为正式核心能力保留。

### 阶段 H：旧兼容层删除完成

公开 `parse` CLI、仅服务它的 CLI 解析 helper 和专用测试已删除；`ClangAstFrontend.parse`、`parse-recipe`、source/dependency/model-call bundle 中的内部解析记录继续保留。历史 `run_id == 'runs'` 兼容旁路及其 correction 测试也已删除，损坏的运行身份现在直接失败。旧 Agent 验收脚本及专用测试已删除，根目录 `./paddle-phi-agent.sh` 是唯一编排入口。

阶段 H 验证：`test/tools/phi_boundary_analyzer` 与 `test/test_agent_workflow.py` 当前共 204 项；在固定 Clang 可用时，阶段 H 已验证的 201 项通过。未创建新的正式 Kernel 运行，未修改 Paddle checkout、固定配置、CUDA 或已有证据。

### 阶段 I：环境恢复与闭环验收（当前阶段）

当前首先需要恢复固定环境。`scripts/bootstrap-analysis-environment.sh --check` 报告 `clang-20` 缺少锁定版本 `1:20.1.2-0ubuntu1~24.04.3`；按项目约束执行 `--install` 时，APT 报告系统存在 held/broken packages，安装未完成。因此 `phi-tool run-list` 当前不能验证已有运行，错误为缺少 `/usr/bin/clang++-20`。不得通过安装其他版本、手工替换 profile 或修改 CUDA 绕过该问题。

环境恢复后，阶段 I 的非 Kernel 验收范围是：

- 用 File 模式完成一次 `prepare -> Executor -> Reviewer -> finalize` 临时 fixture 闭环；
- 校验 Executor/Reviewer 日志、结构化结果和主 Agent 汇总只记录编排事实；
- 校验 `report.json`、`report.md`、report manifest 和分类证据在 JSON、Markdown、哈希或证据编号被修改后均会拒绝；
- 增加 guard 删除、整数变小和调用缺失的变异测试；
- 重新确认已有 `REPORTED` 报告可读、可追溯，之后停止，不创建新的正式 Kernel 运行。

当前已补充报告 JSON、报告 manifest 和错误 evidence 参数的损坏检测测试；环境恢复和完整端到端子 Agent 回放仍待执行。
