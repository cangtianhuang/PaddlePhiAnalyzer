# PaddlePhiAnalyzer 阶段 0 计划

**更新时间：** 2026-08-04

**目标：** 在不构建或运行 Paddle 的前提下，验证 PHI GPU/GPUDNN Kernel 能否映射到 Clang AST、降低为边界 IR，并通过 Z3 识别 0-size 和 int32 溢出问题。

## 1. 范围

阶段 0 只回答：

1. 代表性 Paddle CUDA 翻译单元能否用 `-fsyntax-only` 稳定解析。
2. 注册项能否映射到有类型的 Kernel 入口。
3. 零 grid 和相关 int32 窄化能否产生具体反例。
4. 解析、建模、契约或路径不完整时能否稳定输出 `UNKNOWN`。

阶段 0 不实现完整第三方库契约、device 内存安全、全仓库覆盖、CI 阻断或自动修复。

## 2. 任务状态

| 任务 | 状态 | 主要产物 |
|---|---|---|
| 1. 包骨架、结果模型与 CLI | 完成 | `model.py`、`cli.py` |
| 2. 直接注册扫描 | 完成 | `inventory.py` |
| 3. 编译参数发现与规范化 | 完成 | `compile_db.py` |
| 4A. Clang AST 与 Header profile | 完成 | `clang_ast.py`、`profile.py` |
| 4B. 可复现解析证据 | 完成 | `recipe.py`、环境净化、缓存指纹 |
| 5. 边界 IR 与 AST 降低 | 完成 | `ir.py`、`lowering.py` |
| 6. 抽象域与符号执行 | 完成 | `domains.py`、`executor.py` |
| 7. CUDA 契约与分类 | 完成 | `contracts.py`、`classify.py` |
| 8. 真实 PHI 可行性矩阵 | 进行中 | 来源/入口调查已开始，正式矩阵待源码与 build 对齐 |

任务 1-7 及 build 来源检查的回归为 66 个测试通过。具体能力、限制和环境证据见开发状态与实验环境文档。

## 3. 任务 8 实施顺序

### 3.1 输入来源门禁

- 固定 Paddle 源码 commit。
- 将源码与 build 记录的 commit 对齐，或重新生成同 commit build 元数据。
- 保存 `build.ninja`、compdb、源文件、规范化命令和 profile 指纹。
- 保持 Clang 子进程环境净化和无代码生成约束。

### 3.2 第一批真实输入

| 类别 | 源码 |
|---|---|
| Launch helper | `paddle/phi/backends/gpu/gpu_launch_config.h` |
| 元素级 | `paddle/phi/kernels/gpu/activation_kernel.cu` |

对每个目标记录：

- 注册项与入口映射结果。
- AST 节点数、解析诊断、缓存状态和耗时。
- 已降低、`Opaque`、有意跳过和未记账节点数。
- seed、路径、求解器检查、预算耗尽和 `UNKNOWN` 原因。
- 契约检查点、分类结果和反例。

### 3.3 第一批退出门禁

- [ ] 真实入口能够映射到注册清单；失败有显式诊断。
- [ ] 为 `__NVCC__` 条件保护选择可审计的解析策略；简单宏注入已验证不可行。
- [ ] IR 未记账节点为 0。
- [ ] 相关解析、降低、helper 或契约缺口只产生 `UNKNOWN`，不误报通过。
- [ ] 删除 guard 与引入窄化的变异 fixture 分别产生预期分类差异。
- [ ] 全过程没有构建、链接或运行 Paddle/GPU。

### 3.4 扩展矩阵

第一批通过后依次扩展：

| 类别 | 源码 |
|---|---|
| 归约 | `paddle/phi/kernels/gpu/reduce_kernel.cu` |
| 索引 | `paddle/phi/kernels/gpu/gather_kernel.cu` |
| 原生池化 helper | `paddle/phi/kernels/funcs/pooling.cu` |
| GPUDNN 池化 | `paddle/phi/kernels/gpudnn/pool_kernel.cu` |
| GPUDNN 卷积 | `paddle/phi/kernels/gpudnn/conv_kernel.cu` |

## 4. 阶段 0 决策

- `GO`：七类源码均可解析；代表性注册可映射；注入问题全部发现；不透明路径不误通过。
- `CONDITIONAL_GO`：至少五类源码可解析且包含一个 GPUDNN 源码；其余失败原因明确、可限界；注入问题全部发现。
- `NO_GO`：语义解析或入口映射不可行，漏掉注入问题，或不透明路径被误判通过。

阶段 0 完成条件：

- [ ] 可行性报告没有未分类的缺失源码。
- [ ] 每个解析失败都有可复现的纯语法命令。
- [ ] 注册清单与 AST 入口完成对账。
- [ ] 零 grid 和相关 int32 窄化都有具体反例。
- [ ] 相关不透明调用和预算耗尽输出 `UNKNOWN`。
- [ ] 最终决策为 `GO`、`CONDITIONAL_GO` 或 `NO_GO`。

只有 `GO` 或人工接受的 `CONDITIONAL_GO` 才进入完整清单、Host 边界、第三方契约、device 索引和 CI 治理阶段。

## 5. 工作规则

- 新行为先添加能正确失败的测试，再实现最小改动并运行回归。
- 代码、当前环境和新鲜验证证据优先于历史文档。
- 任何可能影响边界判断但暂不支持的结构必须保留为 `Opaque` 或 `UNKNOWN`。
- 真实分析只读外部 Paddle 输入；sidecar、缓存和报告不得进入 Paddle 构建输入。
- 每批只在开发状态文档记录最终证据，不保留逐轮失败日志和重复说辞。
