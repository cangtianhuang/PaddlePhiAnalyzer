# Agent 工具集与 `LoadKernel` 首次闭环计划

**更新时间：** 2026-08-11

## 1. 本次目标

先建立 Agent 可以可靠调用的工具协议和运行流程，再让同一套流程完成首个真实 Kernel 分析：

```text
Paddle: develop@7b50774466bd4325e3e3bb77484c28fa898902ed
注册: load / GPU / ALL_LAYOUT / float
入口: phi::LoadKernel
源码: paddle/phi/kernels/gpu/load_kernel.cu
```

当前目标完成前不分析其他 Kernel。Agent 只能跟进 `LoadKernel` 实际依赖的代码。

## 2. 已有基础

- [x] 项目内固定 Paddle clone、commit 和目标配置。
- [x] 唯一注册检查和 `target-check`。
- [x] 编译数据库读取和 NVCC 参数整理基础。
- [x] 固定 Clang/CUDA 头文件环境和 AST 缓存。
- [x] 边界步骤、固定 Tensor 条件、路径执行和四类结果的 fixture 基础。
- [x] 105 项测试通过。

这些组件目前彼此独立，不能视为真实 `LoadKernel` 闭环。

## 3. 阶段 A：Agent 工具协议

目标是先固定 Agent 与分析核心的边界，后续功能都通过同一协议增加。

- [x] 定义统一工具输出 schema 和错误语义。
- [x] 建立 `run_id`、运行目录、事件记录和证据编号。
- [x] 实现运行锁、原子状态更新和不可变证据文件。
- [x] 实现 `run-list`、运行状态机和 `run-status` 查询。
- [x] 规定后续正式工具只接收 `run_id`，避免重复传入任意路径和 commit。
- [x] 将现有目标检查接入状态机。
- [x] 查询缺失运行不产生目录，损坏运行会阻止重复创建。
- [x] 校验运行记录中的 commit、配置哈希和重复证据编号。
- [x] commit、目标或证据不一致时强制停止。
- [x] 建立根目录 `AGENTS.md`、项目内 Plugin 和 `analyze-phi-kernel` Skill。
- [x] 用外部 Agent 前向验证只能按状态调用工具。
- [x] 增加状态跳步、重复执行、错误恢复和证据串用测试。
- [x] 增加源码注释伪装指令和工具输出注入测试。

完成条件：外部 Agent 通过 `AGENTS.md` 或 Skill 创建或恢复运行，只能调用当前状态允许的工具，所有输出可追踪到同一目标和 commit。

## 4. 阶段 B：真实源码读取闭环

- [x] 确认 `LoadKernel` 无需第三方子模块，只缺少当前 proto 的生成头文件。
- [x] 为锁定 commit 生成必要头文件和最小编译信息，并接入 `run_id`。
- [x] 将 profile、源码和 build commit 校验改为硬门禁。
- [x] 用真实 Clang 读取 `phi::LoadKernel`，不使用旧 build 或假入口。
- [x] 保存 AST、解析记录、命令、头文件环境和诊断证据。
- [ ] 将入口和依赖模型接入边界步骤、路径执行和分类。

完成条件：一次运行可以从固定目标到达分类步骤；即使结果为“无法判断”，也要有完整、可重复的证据。

## 5. 阶段 C：`LoadKernel` 输入和依赖

`LoadKernel` 的主要输入不是 Tensor 参数，因此不能继续套用现有固定 Tensor 条件。

本阶段开发的是可复用工具能力，`LoadKernel` 是固定验收目标。依赖函数必须作为同一运行中的节点处理；即使依赖本身也是注册 Kernel，也不能创建第二个目标或转入该 Kernel 的完整分析流程。

保留 GPU `CastKernel` 作为验收依赖有三个原因：它由 `LoadKernel` 直接调用；调用是否发生由 `load_as_fp16` 和输出类型共同决定；同一个 `out` 同时作为输入和输出，转换路径会继续使用反序列化得到的 shape 和元素数量。这正好用于验证工具能否找到当前后端实现、保存分支和同一对象读写关系。首轮范围只到 `CastKernel` 外层函数；模型调用工具随后生成了 `CastCUDAKernel` 候选，外部 Agent 已根据边界相关性选择跟进并逐项固定源码。源码资料仍不会自动递归展开，也不是安全结论。

- [x] 建立 `file_path`、`seek`、`shape`、`load_as_fp16` 和 `out` 的输入描述；没有直接条件的参数保留为未确认。
- [x] 记录每项条件来自函数检查、接口定义还是人工确认；当前没有人工确认项。
- [x] 列出 `std::ifstream`、`DeserializeFromStream`、`DenseTensor::dtype` 和 `CastKernel` 等实际依赖候选。
- [x] 实现调用候选、相关性选择和 Agent 选择理由记录；4 类候选当前均选择跟进。
- [x] 对小型公共函数进行受限跟进，对复杂调用生成明确缺口。
- [x] 实现通用的依赖函数建模工具，按候选提取内部条件、调用、对象读写关系和未覆盖项。
- [x] 用 `DeserializeFromStream` 和 GPU `CastKernel` 验收该工具；验收结果仍归属 `load-gpu-float`，没有形成新的 Kernel 运行。
- [x] 将依赖模型产生的新调用接入范围选择，不自动递归展开。
- [x] 为已选择的 7 个模型调用增加逐项受限源码跟进，不扩大到 9 个排除项。
- [ ] 为已保存源码的模型调用建立统一模型，保留外部边界和未确认类型。
- [ ] 建立与文件偏移、shape 大小、反序列化和类型转换有关的边界条件。

完成条件：每个相关参数和调用都有已分析证据或具体“无法判断”原因。

## 6. 阶段 D：规则、分类和报告

- [ ] 增加 `LoadKernel` 实际需要的整数、字节数、文件偏移和输出状态规则。
- [ ] 保留 `BUG` 之外的未完成路径，不能丢失缺口。
- [ ] 只有输入、调用、路径和适用规则完整时才允许 `SUPPORTED_STATIC`。
- [ ] 生成统一 `report.json` 和通俗 `report.md`。
- [ ] 校验报告中的源码位置、证据编号、commit 和目标一致。
- [ ] 加入 guard 删除、类型变小和调用缺失的变异测试。

完成条件：`LoadKernel` 得到一份可人工复核、可重复执行的报告，所有结论都有证据。

## 7. 阶段 E：外部 Agent 接入稳定化

- [ ] 根据真实闭环压缩和修订 `analyze-phi-kernel/SKILL.md`。
- [ ] 将工具协议、结果含义和 Paddle 源码说明拆入按需参考文件。
- [ ] 根据真实闭环稳定 Plugin manifest 和工具脚本入口。
- [ ] 验证 Skill 不会跳过状态，也不会自行修改分类。
- [ ] 验证 Plugin 在干净环境中可以发现工具并恢复既有运行。
- [ ] 接口稳定后再评估是否增加 MCP 适配层。

完成条件：任意外部 Agent 可以通过仓库说明或 Skill 完成 `LoadKernel` 工作流，输出与直接调用确定性工具一致。

## 8. 暂不开展

- 不开始第二个 Kernel。
- 不自动更新 Paddle `develop`。
- 不做全量扫描或 CI 集成。
- 不构建、链接或运行 Paddle。
- 不发布一个只包含长提示词、没有工具门禁的 Skill。
- 不在核心接口稳定前维护 CLI、Skill 和 MCP 三套重复逻辑。
