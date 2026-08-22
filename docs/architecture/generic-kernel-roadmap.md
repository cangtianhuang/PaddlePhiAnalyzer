# 通用 Kernel 分析路线图

本文定义 PaddlePhiAnalyzer 从“事实提取”演进到“通用 Kernel 证明”的实施边界。
路线不按 Kernel 名称、backend、layout 或 dtype 注册专用规则；所有目标统一经过
frontend、IR、依赖闭包、边界契约、路径求解和 proof gate。旧的特定 Kernel 规则会在
迁移完成后删除。

历史阶段已经交付 artifact、状态机和报告基础设施；当前开发优先级切换为核心分析能力。外围报告、Agent 编排和可靠性只保持可用，不作为主要迭代目标。

当前核心路线：入口符号解析 -> 跨函数调用绑定 -> 类型和边界语义 -> 控制流与路径求解 -> 通用证明门 -> LoadKernel 普通目标验收。

当前迭代按以下顺序推进，先解决分析器核心闭包，再处理外围产物：

1. **调用候选完整性**：成员调用必须保留接收者类型和真实被调名称；标准容器的公开成员只能在类型可确认时使用公共契约，不能把实参对象误报为函数。
2. **实现闭包发现**：从包含类型定义的头文件继续查找稳定命名的实现文件（包括 `_impl` 变体），并为每个候选保存源码和解析结果。
3. **固定 profile 依赖补全**：对 GPU/Eigen 等外部头依赖只扩展 `.workspace` 锁定 profile；解析失败时保留可审计 gap，不用文本猜测替代 AST。
4. **边界传播与证明**：只有调用参数、返回摘要和副作用均已绑定，且所有可满足路径的通用操作契约闭合，才提升整体结论；否则继续输出 `unknown`。

每一项都以普通 C/C++/CUDA fixture 和 LoadKernel 的重复正式运行验收，不引入按 Kernel 名称注册的规则。

## 目标与非目标

目标是对任意项目内 C/C++/CUDA Kernel 建立可复现、可审计、可恢复的语义模型，并在证据
闭合时给出有限范围的 `supported_static`。目标不是把缺少源码、编译命令、模板实例、
外部实现或路径证明的代码猜成安全。

所有结果必须保留 source、AST、command、profile、依赖模型和求解器证据的 hash。未知值
只能产生 `unknown` 或 proof blocker，不能被转换成通过条件。

## 阶段

### 核心阶段 A：入口符号解析（当前）

- 声明、定义、模板实例和重载必须建立稳定的 canonical function identity。
- 入口名称不能在多个定义间静默选择第一个；可选的完整函数类型用于消除合法重载。
- 无法唯一解析时保留候选类型、源码位置和选择依据，生成 `semantic-entry-ambiguous`。
- 验收：普通函数、声明加定义、重载和模板 fixture 均能区分唯一选择与真实歧义。

### 核心阶段 B：跨函数调用与参数绑定

- 支持普通/成员/模板/重载调用、隐式转换和默认参数。
- 每个实参到形参的映射必须有结构化证据；未绑定项阻塞后续边界传播。
- 外部实现保留为显式 opaque dependency，不伪装成已建模。

### 核心阶段 C：类型、范围和边界语义

- 建立整数、枚举、别名、指针、Tensor shape/dtype/bytes/offset 和转换范围模型。
- 用通用操作语义描述内存、尺寸、文件和 launch 边界，不识别具体 Kernel 名称。

### 核心阶段 D：控制流与符号路径

- 支持隐式布尔、整数/枚举比较、复合表达式、循环不变量和有限上界。
- 明确区分 `unsat`、`sat` 和 `unknown`，并去重 blocker 来源。

### 核心阶段 E：通用证明与 LoadKernel 验收

- 只有语义、依赖、契约和路径义务全部闭合时才允许 `SUPPORTED_STATIC`。
- LoadKernel 只作为普通回归目标，不增加任何专用规则。
- 证明能力闭合后重新执行一次正式 Executor/Reviewer 验收。

### 阶段 0：规则清理与统一入口

- 删除 `load-kernel-v1` 和其他特定 Kernel 规则注册。
- `generic-kernel-v1` 成为正式 Kernel target 的唯一通用规则。
- 正式状态机的路径、分类和报告只消费通用证明资料。
- 验收：规则注册表不包含 Kernel 名称；旧 LoadKernel 配置只能作为普通通用 target 验收数据。

### 阶段 1：通用 AST 与编译配方

- 新增 compile database/normalized command 输入入口。
- 使用 workspace Clang 生成 normalized AST，不编译、链接或运行 Paddle。
- AST artifact 绑定 source、command、profile、commit 和 hash。
- 验收：任意项目内 C/C++/CUDA 文件可独立生成可恢复 AST artifact；源文件或命令变化会拒绝复用。

实现：`ast-build`、`generic-ast-manifest-v1` 和 `normalized-command-v1` 已提供 compile
database/normalized command 两种入口，并固定 workspace Clang 的 AST-only 执行边界。
`semantic-build` 将 AST lowering 结果持久化为绑定 AST、源码和命令 hash 的通用语义 artifact，
为后续契约、路径和证明阶段提供稳定输入（实现：`c441f9e`）。

### 阶段 2：依赖闭包与函数模型

- 统一函数、重载、模板和成员调用候选。
- 一次处理一个 `candidate_id`，显式记录跟进、停止和外部边界。
- 递归依赖形成闭包；未建模外部实现保持 blocker。
- 验收：依赖图可重放，候选选择和模型 hash 可验证，没有隐式递归。

实现：`dependency-graph` 从候选、函数模型和选择 artifact 建立显式闭包；新候选、未建模
函数、外部边界和递归环保留为 gap，不会隐式读取。

### 阶段 3：通用边界契约

- 定义输入 shape、dtype、bytes、offset、cast、内存和 launch 契约。
- 每个契约记录前置条件、后置条件、证据位置、状态和未知原因。
- 契约不包含具体 Kernel 名称或固定 Paddle API 名称。
- 验收：同一契约 schema 可用于不同注册项和不同 C/C++/CUDA 实现。

实现：`boundary-contracts` 从通用 Kernel 语义模型生成稳定契约 ID、观察状态、位置和
缺口；不识别具体 Kernel 或 API 名称。产物绑定输入语义 artifact 的路径和 SHA256，
恢复时会重新提取并拒绝篡改或不一致记录。

### 阶段 4：符号路径与覆盖

- 扩展现有 IR/Z3 求解器，处理整数范围、溢出、除法、shape、offset 和有限循环摘要。
- 建立分支覆盖、操作支配和路径 blocker 关系。
- 求解器 `sat` 只说明路径可满足，不能单独说明路径安全。
- 验收：每条路径都有稳定 ID、条件、操作顺序、证据和未决项。

实现：`symbolic-paths` 对通用条件生成有限分支笛卡尔积，保存稳定路径 ID、决策、契约
操作顺序、源码位置、覆盖计数和 Z3 结果。路径结果与安全状态分离；`sat` 只代表约束
可满足，契约 unknown、循环上界、位置缺失和路径预算均保留 blocker。结构化整数、变量、
比较、逻辑和基础算术表达式会进入 Z3；除法、取模、整数溢出和位宽未知会明确生成 blocker，
不因求解器返回 `sat` 而转成安全结论（补充实现：`a79bec1`）。

### 阶段 5：通用证明门

- 扩展 `generic-static-proof-v1`，按契约和路径证据决定 `supported_static` 或 `unknown`。
- 证明范围必须写入报告；范围外结论一律 unknown。
- 发现明确违反通用契约时生成 `bug`，但不得依赖 Kernel 专用规则。
- 验收：所有 proof obligation 可逐条复核，任何缺失证据都阻塞通过。

实现：`generic-proof` 绑定语义、边界契约和符号路径三类 artifact，逐条检查完整性、
契约 observed 状态和路径覆盖。只有全部义务闭合才生成有限范围的 `supported_static`；
否则保留 `unknown` 和 blocker。

### 阶段 6：报告、缓存和性能

- 增加依赖图、契约、路径和 proof obligation 报告。
- 对未变化的 source/command/profile/模型启用 hash 缓存。
- 支持大目录预算、增量分析和确定性并行准备。
- 验收：篡改、源变化、命令变化、缓存错配均被拒绝；重复运行结果 byte-stable。

实现：`generic-report` 汇总契约、路径和证明 artifact，生成同源 JSON/Markdown 报告；
report ID 绑定输入内容和 Markdown 哈希，相同输入复用并重新校验缓存，变化或篡改拒绝
恢复。报告显示逐路径求解结果、安全状态、覆盖计数、proof obligation 和 blocker。目录
预算由既有 inventory 门禁控制，artifact ID 提供增量复用；并行准备不改变证据链，当前
保持串行确定性执行。

### 阶段 7：正式运行接入

- `run-boundary-compose` 绑定 semantic artifact；恢复时重新生成并校验 AST、源码和命令 hash。
- `run-path-check`、`run-classify` 和 `run-report-build` 依次生成并引用 contracts、symbolic paths、generic proof 和 generic report。
- 正式报告的 JSON/Markdown 直接展示通用结果、路径、proof obligations 和 blockers；旧分类字段继续保留用于兼容。
- 瞬时缓存标志不进入稳定证据引用，首次执行与恢复执行的 artifact 身份保持 byte-stable。
- 验收：状态证据和运行恢复会拒绝任一 generic artifact 的源、AST、命令、记录或报告篡改。

## 统一结果语义

`unknown` 表示至少一个必要证明义务未闭合；`bug` 表示通用契约在可满足路径上被明确违反；
`supported_static` 只表示报告中声明范围内的全部义务已满足，不代表任意输入下的完整功能正确性。

## 硬约束

- 不新增任何特定 Kernel 规则包。
- 所有工具和依赖继续使用 `.workspace` 环境。
- 不修改 `.workspace/paddle`，不编译或链接 Paddle，不运行 NVCC/GPU。
- 正式报告只能由工具从同源 artifact 生成，不能手写或跳过状态机。
