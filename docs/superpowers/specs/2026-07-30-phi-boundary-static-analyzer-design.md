# PaddlePhiAnalyzer 首期边界分析设计

**状态：** 已批准，进入小范围实施

**日期：** 2026-07-30

**范围：** Paddle PHI `GPU` 与 `GPUDNN` Kernel

## 1. 问题定义

PHI CUDA Kernel 对 0-size Tensor 和元素数超过有符号 32 位上限的大 Tensor 处理不一致。空 Tensor 早退、整数位宽选择、launch 参数计算、分配字节数计算以及第三方库限制分散在 Kernel 入口和公共 helper 中。现有单测只能证明少量算子曾被覆盖，无法证明所有已注册 Kernel 都经过检查。

本工具采用源码级抽象解释。默认路径不分配 Tensor、不执行 CUDA、不验证数值、不生成目标文件、不链接 Paddle，也不要求存在可运行的 Paddle Python 包。Clang 只负责预处理和语义 AST 生成。仅当语义解析确实无法推进时，才允许把增量构建作为诊断兜底，并且必须在开发跟踪文档中记录原因和产物。

## 2. 目标

1. 建立全部 PHI `GPU`、`GPUDNN` 前向与反向 Kernel 变体清单。
2. 不进行真实 Tensor 分配和 CUDA 计算，分析 0-size 与大 Tensor 边界路径。
3. 发现可满足路径上的整数窄化、算术溢出、非法 launch、非法分配字节数和违反第三方库契约的调用。
4. 将危险操作前的明确拒绝识别为合格结果。
5. 为每个问题输出符号反例、路径说明和源码位置。
6. 对解析、建模或路径探索不完整的情况明确输出 `UNKNOWN`。
7. 支持 PR 增量扫描和定期全量扫描。

## 3. 非目标

1. 验证数值精度或算法正确性。
2. 估算性能。
3. 完备验证任意 C++ 或 CUDA 程序。
4. 完整证明复杂 device code 的内存安全。
5. 复现 cuDNN、cuBLAS 或 CUDA Driver 未公开的内部行为。
6. 取代硬件运行测试、Compute Sanitizer 或设备认证。
7. 在第一阶段自动修改 PHI 源码。

## 3.1 Paddle 修改边界（明确结论）

本系统按“外部只读分析器”设计，不需要侵入修改 Paddle 框架代码。它读取源码、YAML、注册信息、既有编译元数据和解析专用 Header profile，在独立 Python 进程中完成 AST 解析、边界 IR、符号执行和契约检查。分析期间不添加宏、不插入 hook 或插桩、不修改注册逻辑、不链接或构建 Paddle，也不执行 GPU Kernel。

分析器可以在自己的目录生成缓存、recipe、契约和报告。这些 sidecar 只是输入证据和分析结果，不是 Paddle 代码变更。发现问题后，人工可另行修改 Paddle 并评审；本工具只提供定位和反例，不自动回写源码。

## 4. 结果模型

每个已注册 Kernel 变体必须且只能得到一种结果：

| 结果 | 含义 |
|---|---|
| `SUPPORTED_STATIC` | 当前模型覆盖的所有可达边界路径只进入契约合法的危险点。 |
| `CLEAN_REJECT` | 所有不安全边界路径都在分配、launch 或第三方库调用前被拒绝。 |
| `BUG` | 求解器找到可满足的边界输入，并到达已建模违规点。 |
| `UNKNOWN` | 解析、建模、路径探索或外部契约不完整。 |

`SUPPORTED_STATIC` 只表示“在当前静态模型内通过”，不能解释为真实运行完全正确。

每个结果还包含置信度：

- `HIGH`：完整覆盖已建模调用路径，未出现相关不透明操作。
- `MEDIUM`：使用了已知 helper 或第三方 API 的保守摘要。
- `LOW`：路径信息不完整，通常与 `UNKNOWN` 配对。

## 5. 边界场景

### 5.1 0-size 场景族

- 合法 shape 中任意一个维度为 0。
- `numel == 0`，并分别覆盖 0 出现在不同维度的位置。
- 可选输入缺失，以及可选输入存在但元素数为 0。
- InferMeta 对 0-size 输出的传播。
- 0-size 主输入搭配标量或非空辅助输入。
- 已注册的前向、反向和高阶反向入口。

### 5.2 大 Tensor 场景族

- `numel == INT32_MAX - 1`。
- `numel == INT32_MAX`。
- `numel == INT32_MAX + 1`。
- 单一维度超过 `INT32_MAX`。
- 各维度分别可放入 `int32`，但乘积超过 `INT32_MAX`。
- `numel * sizeof(dtype)` 超过 `INT32_MAX`、`UINT32_MAX` 或目标平台的 `SIZE_MAX`。
- 中间乘积先于最终赋值发生溢出。
- grid、block 或共享内存跨越设备限制。

工具根据 YAML、InferMeta 和显式检查建立合法输入前置条件。非法 API 输入只有在被拒绝前到达危险点时，才报告为 Kernel 边界问题。

## 6. 总体架构

```text
PHI YAML -----------+
Kernel 注册信息 ----+--> Kernel 清单 --> 分析单元
源码树 -------------+
构建元数据 ---------+
                           |
                           v
                   Clang 语义 AST 缓存
                           |
                           v
                 边界 IR 与跨函数摘要
                           |
                           v
                 抽象解释器与 Z3 约束
                           |
                           v
                 CUDA/第三方库契约检查
                           |
                           v
              SQLite / JSON / SARIF / 文本报告
```

### 6.1 Kernel 清单

清单是覆盖率的唯一权威来源，组合以下信息：

- `ops.yaml`、`backward.yaml`，以及会映射到 CUDA Kernel 的 fused、sparse YAML。
- `PD_REGISTER_KERNEL` 等注册宏。
- Backend、Layout、dtype、输入输出类型、前反向关系和源码位置。
- Kernel 别名和共享实现。

稳定 ID 格式为：

```text
<kernel-name>/<backend>/<layout>/<dtype>/<registration-location>
```

覆盖率按稳定 ID 计算，不按文件数计算。AST 无法处理的注册项必须输出 `UNKNOWN(parse-unavailable)`，不得静默丢失。

### 6.2 编译参数获取

Clang 需要与 Paddle 一致的 include、define、语言标准和 CUDA 头文件参数，但不需要构建二进制。参数按以下顺序获取：

1. 优先使用已有 `compile_commands.json`。
2. 否则读取 `ninja -C build -t compdb` 输出。
3. 仍不可用时，仅执行开启 compile command 导出的 CMake configure，不执行 build。
4. 将 NVCC 专用参数规范化为固定 Clang 与解析专用 CUDA Header profile 的参数。
5. 使用 `-fsyntax-only`，禁止代码生成。

解析失败时记录完整命令、诊断和受影响清单项，不退化为无类型文本分析后继续判定通过。

#### 6.2.1 解析专用 Header profile

解析专用 Header profile 是独立、固定版本、只读的 Clang 语义环境，不等同于运行 CUDA Toolkit。它至少绑定 Clang 版本、CUDA/CCCL/第三方 Header、host 标准库、include 顺序、宏定义、解析参数、文件哈希和验证结果。首个候选固定为 `Clang 20.1.2 + CUDA 12.8.2 Header + Ubuntu 24.04 x86_64`。

运行环境继续使用 CUDA 13.2。分析命令通过显式 `--cuda-path` 指向 profile，不修改 `/usr/local/cuda`、`PATH`、`CUDA_HOME` 或 `LD_LIBRARY_PATH`，并保留 `-nocudalib`、`-fsyntax-only` 和 `--cuda-host-only`。CUDA 基础 Header、CUDA 数学库 Header 与 cuDNN Header 分层管理；每层使用独立 profile 标识和缓存键。

Profile 使用真实供应商 Header，不使用伪造 CUDA 宏的替代 Header。任何版本混用、语义错误忽略或相关类型信息缺失都必须产生 `UNKNOWN`。环境安装、manifest 和门禁详见 `docs/phi_boundary_analyzer/experimental-environment.md`。

### 6.3 AST 前端

默认调用固定版本的 Clang 可执行文件并读取 JSON AST，避免编译自定义 LibTooling 工具和 Python libclang ABI 耦合。需要支持：

- 函数、方法和已实例化模板。
- `CallExpr` 与 `CUDAKernelCallExpr`。
- 整数常量、一元和二元表达式、转换、分支与循环。
- `dims()`、`numel()`、`strides()`、`dtype()` 等 Tensor 元数据访问。
- 预处理后的 enforce 逻辑。
- 源码拼写位置和宏展开位置。

AST 缓存键包括源码哈希、规范化命令哈希、Clang 版本和契约模型版本。

### 6.4 边界 IR

AST 只降低为与边界问题相关的小型强类型 IR：

```text
TensorMeta(shape, strides, dtype, offset, initialized)
Scalar(type, symbolic_value)
Assign(target, value)
Cast(target_type, value)
Binary(op, lhs, rhs)
Compare(op, lhs, rhs)
Branch(condition, true_block, false_block)
Loop(summary, condition, body)
Call(callee, arguments)
Allocate(bytes, dtype)
Launch(kernel, grid, block, shared_memory, arguments)
VendorCall(library, api, arguments, descriptors)
Reject(condition, error_kind, source)
Return(values)
Opaque(reason, source)
```

所有整数保留精确位宽和符号属性。shape 使用数学整数，只有出现明确 C++ 转换时才进入机器整数语义。

### 6.5 抽象域

- 数学整数域：Z3 `Int`，表示维度和元素数。
- 机器整数域：Z3 `BitVec`，表示截断、符号扩展和回绕。
- 区间域：在调用 SMT 前快速剪枝。
- Tensor 元数据域：shape、rank、stride、dtype 字节数、初始化状态和可选状态。
- 路径域：前置条件、guard 和拒绝状态。
- 副作用域：分配、launch、第三方调用和不透明操作。

数学整数与机器整数之间只能通过显式 IR 转换连接，这是识别 `INT32_MAX + 1` 被转成负数或截断值的关键。

### 6.6 跨函数分析

分析从已注册 Kernel 入口开始，只追踪与边界相关的依赖：

1. 从危险点和返回值反向切片。
2. 在预算内内联小型相关 helper。
3. 对 launch、分配、Tensor 和 enforce 公共 helper 使用缓存摘要。
4. 对递归、动态分派和无法解析的调用保守处理。
5. 相关不支持行为降低为 `Opaque`，并传播为 `UNKNOWN`。

规则化 grid-stride loop、维度循环和简单 reduction 使用循环摘要。无法识别的循环即使进行有限展开，也不能产生 `SUPPORTED_STATIC`，除非反向切片已证明其与安全无关。

### 6.7 危险点与规则

第一阶段建模以下危险点：

- CUDA Kernel launch。
- Paddle GPU 分配和字节数计算。
- CUDA Runtime 内存操作。
- cuDNN descriptor 创建和执行调用。
- cuBLAS、cuBLASLt 的维度、stride 和 batch 参数。
- device 索引类型选择与 grid-stride loop 上界。

核心规则包括：

1. 可达的零 grid 或零 block。
2. 有符号转换后出现负 launch 维度。
3. grid、block、共享内存或线程乘积超过设备限制。
4. shape 派生值发生窄化，但不存在支配该转换的范围证明。
5. shape、字节数、stride、offset 或 launch 算术溢出。
6. 逻辑索引范围超过 32 位时仍选择 32 位 device 索引。
7. 第三方库参数或 descriptor 违反声明式契约。
8. 拒绝发生在危险点之后。

### 6.8 契约模型

契约使用带版本 schema 的 YAML 表达，覆盖：

- CUDA 设备 profile 和 launch 限制。
- `GetGpuLaunchConfig1D` 等 Paddle helper。
- 分配和 Tensor 数据访问 helper。
- enforce 宏和异常行为。
- CUDA Runtime API。
- cuDNN、cuBLAS、cuBLASLt 参数限制。

契约包含参数角色、前置条件、副作用、结果约束和置信度。未知第三方库版本采用已支持版本约束的保守交集，宁可增加 `UNKNOWN`，不能制造静态通过。

### 6.9 分类流程

1. 构造符号 Tensor 元数据和属性。
2. 应用 API 与 InferMeta 前置条件。
3. 探索入口到危险点的可达路径。
4. 用 Z3 判断违规谓词是否可满足。
5. 可满足时输出 `BUG` 和最小反例。
6. 所有危险模型都被提前拒绝时输出 `CLEAN_REJECT`。
7. 只有相关路径与契约都完整时才输出 `SUPPORTED_STATIC`。
8. 解析缺口、不透明相关行为、超时或契约不完整输出 `UNKNOWN`。

白名单只能抑制 CI 噪声，不能把 `UNKNOWN` 降级为通过，覆盖报告中仍需展示。

## 7. 报告与开发流程

每条结果至少包含：

- 清单 ID 和公开算子关系。
- 边界场景与符号反例 shape。
- dtype、Layout 和 Backend。
- 源码位置和调用链。
- 路径约束和违反的契约。
- 第一个危险点。
- 修复类别建议，但不自动打补丁。
- 分析器和契约版本。

输出格式：

- SQLite：全量结果、缓存和趋势。
- JSON：机器交换和测试 fixture。
- SARIF：代码评审标注。
- 文本：本地排查。

CI 模式：

- `changed`：扫描变更影响到的注册项、入口、调用方和契约依赖。
- `full`：定期扫描完整 CUDA 清单。
- `audit`：比较当前覆盖率、基线和 `UNKNOWN` 原因。

初期只阻断新增 `BUG` 和清单丢失。解析与契约覆盖稳定后，再限制新增 `UNKNOWN`。

## 8. 不执行 CUDA 时如何验证分析器

1. 小型 C++/CUDA fixture：分别表示静态安全、提前拒绝、明确问题和不透明路径。
2. 变异测试：删除 guard、把 `int64_t` 改成 `int`、把拒绝移动到 launch 后、强制零 grid。
3. 历史问题语料：将已修复的 Paddle 0-size 和 int32 溢出问题固化为回归 fixture。
4. 求解器性质测试：在有界范围内将 IR 结果与 Python 直接算术比较。
5. 清单对账：每个注册项必须对应一个分析结果。
6. 解析兼容矩阵：固定 Clang 与支持的 CUDA Header 版本。
7. 保守性测试：不支持节点必须产生 `UNKNOWN`，不能产生 `SUPPORTED_STATIC`。

真实执行只能作为后续可选交叉验证，不是本架构和日常 CI 的依赖。

## 9. 技术选型

| 领域 | 选型 | 原因 |
|---|---|---|
| 语义前端 | 固定版本 Clang、匹配的 CUDA Header profile、JSON AST、`-fsyntax-only` | 获得类型、模板、重载和 CUDA AST，不编译自定义分析器。 |
| 驱动语言 | Python 3.10+ | 便于快速演进 IR、测试和 Z3 集成。 |
| 求解器 | `z3-solver` | 同时支持数学整数和精确位向量。 |
| 图结构 | `networkx` | 满足调用图、可达性和影响分析。 |
| 配置 | 带 schema 的版本化 YAML | 契约可评审、可追踪。 |
| 持久化 | SQLite | 支持缓存、查询、趋势和确定性本地运行。 |
| CI 交换 | JSON 与 SARIF | 支持机器消费和源码标注。 |
| 测试 | `pytest` 与变异 fixture | 支持单元、性质和端到端验证。 |

不选择 Tree-sitter 作为语义降级方案，因为缺少精确类型时无法证明整数位宽性质。不选择 CodeQL 作为主引擎，因为抽取流程和抽象域不够可控。不选择 LLVM IR 模型检查，因为它更依赖编译，并会丢失部分源码级 shape 语义。

## 10. 可行性评估

| 能力 | 可行性 | 主要限制 |
|---|---|---|
| 完整 GPU/GPUDNN 注册清单 | 高 | 需要显式处理注册宏变体和别名。 |
| 0-size host 路径分析 | 高 | 问题主要集中在 guard、shape 算术和 launch 参数。 |
| int32 窄化与 host 溢出 | 高 | Clang 类型与 BitVec 适合精确建模。 |
| 公共 helper 传播 | 中高 | 需要摘要与有预算的跨函数切片。 |
| InferMeta 输出约束 | 中高 | InferMeta 本身也需要降低或摘要。 |
| 简单 device 索引范围 | 中 | 规则化 grid-stride loop 可处理。 |
| 复杂 device 内存安全 | 中低 | 共享内存、alias、atomic 和生成 Kernel 容易不透明。 |
| 第三方库行为 | 中 | 只能验证文档化和人工维护的契约。 |
| 完备证明所有 Kernel | 不可行 | 通用 C++/CUDA 完备验证超出范围。 |

在“广泛发现明显边界错误，并在声明模型内证明提前拒绝”的目标下，本项目可行；如果把 `SUPPORTED_STATIC` 当成真实运行正确性的完整保证，则不可行。

## 11. 交付阶段

### 阶段 0：可行性门禁

- 解析 elementwise、reduction、pooling、indexing、convolution 和 GPUDNN 代表性翻译单元。
- 恢复注册项到入口函数的映射。
- 发现人为注入的零 grid 和 int32 窄化问题。
- 对不支持结构展示明确 `UNKNOWN`。

退出条件：不构建 Paddle 二进制，在每类代表性 Kernel 中至少形成一条入口到危险点的完整证据链。

### 阶段 1：主机侧边界最小产品

- 完整清单。
- Tensor 元数据和整数抽象域。
- CUDA launch 与分配危险点。
- 基础跨函数摘要。
- 文本、JSON 与 SQLite 报告。

退出条件：所有 GPU/GPUDNN 清单项都有结果，`UNKNOWN` 可统计、可分类。

### 阶段 2：第三方库契约

- cuDNN、cuBLAS、cuBLASLt descriptor 与调用模型。
- 契约版本和置信度。
- GPUDNN 覆盖报告。

退出条件：第三方调用的越界参数只能产生 `BUG`、`CLEAN_REJECT` 或明确 `UNKNOWN`。

### 阶段 3：设备端索引分析

- grid-stride loop 摘要。
- 索引位宽与 offset 范围检查。
- 共享内存大小检查。

退出条件：规则化 device loop 可分析，复杂 Kernel 保守输出 `UNKNOWN`。

### 阶段 4：CI 与治理

- 变更影响分析。
- SARIF 标注。
- 基线比较和定期全量扫描。
- Owner 与抑制项到期机制。

退出条件：新增已建模问题和清单回退可稳定阻断 CI。

## 12. 风险与缓解

| 风险 | 缓解措施 |
|---|---|
| Clang 与 CUDA Header 不兼容 | 独立固定解析专用 CUDA Header profile，不默认复用运行环境的最新 Toolkit，并在结果中记录版本。 |
| NVCC 参数无法直接转给 Clang | 建立经过 fixture 验证的命令规范化器。 |
| 模板和宏导致注册项漏失 | 独立清单与 AST 映射强制对账。 |
| 路径爆炸 | 反向切片、区间剪枝、摘要、单元预算和明确超时结果。 |
| 不完整契约导致误通过 | 契约完整性参与分类，不完整路径输出 `UNKNOWN`。 |
| 误报过多 | 只报告有 Z3 可满足反例的问题，并定位第一个危险点。 |
| 第三方假设过期 | 契约版本与 CUDA/cuDNN/cuBLAS profile 绑定。 |
| 分析器升级掩盖回退 | 保存结果来源，并持续运行历史与变异语料。 |

## 13. 验收标准

第一版可投入使用需要满足：

1. 所有已注册 `GPU` 和 `GPUDNN` Kernel 变体进入清单。
2. 每个清单项获得四种结果之一。
3. 所有人为注入的 0-size 和 int32 溢出变异都产生具体反例。
4. 相关不透明操作不能得到 `SUPPORTED_STATIC`。
5. 正常分析命令不生成目标文件、不链接库、不分配 Tensor、不初始化 CUDA。
6. 增量分析结果确定，并复用 AST 和函数摘要缓存。
7. 报告能解释覆盖变化和新增问题。

## 14. 仓库位置与文档跟踪

实现放在 `tools/phi_boundary_analyzer/`，测试放在 `test/tools/phi_boundary_analyzer/`。工具不修改 PHI 运行时语义，CI 集成与分析库分离。

开发全过程使用中文文档跟踪：

- 总体设计：`docs/superpowers/specs/2026-07-30-phi-boundary-static-analyzer-design.md`
- 阶段计划：`docs/superpowers/plans/2026-07-30-phi-boundary-static-analyzer-feasibility.md`
- 开发台账：`docs/phi_boundary_analyzer/development-log.md`
- 实验环境：`docs/phi_boundary_analyzer/experimental-environment.md`

每个开发批次开始前更新范围和风险，完成后记录测试命令、结果、偏差和下一批建议。

当前实施状态和“不侵入修改”的判定以 `docs/phi_boundary_analyzer/development-log.md` 的最新记录为准；实验机安装、环境净化和 profile 复现步骤见 `docs/phi_boundary_analyzer/experimental-environment.md`。
