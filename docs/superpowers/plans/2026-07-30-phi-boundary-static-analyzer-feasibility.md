# PaddlePhiAnalyzer 阶段 0 实施计划

> **执行要求：** 实施时必须使用 `superpowers:test-driven-development`。每个任务按复选框逐步执行，先观察测试正确失败，再写最小实现，最后运行回归验证。每个批次都要同步更新中文开发台账。

**目标：** 在不构建和不运行 Paddle 的前提下，证明已注册 PHI GPU/GPUDNN Kernel 可以映射到 Clang 语义 AST、降低为边界 IR，并通过 Z3 发现 0-size 与 int32 溢出问题。

**架构：** Python CLI 建立代表性 Kernel 清单，将已有 Paddle/NVCC 编译命令规范化为 Clang 纯语法解析命令，把边界相关 AST 降低为强类型 IR，并符号探索到 CUDA launch 与拒绝点的路径。本阶段只支持狭窄语义子集，其他相关结构必须输出 `UNKNOWN`。

**技术栈：** Python 3.10+、pytest、PyYAML、networkx、z3-solver、固定版本 Clang、JSON AST、JSON/文本报告。

---

## 1. 范围约束

阶段 0 只回答以下问题：

1. 是否能在不生成目标文件的情况下解析代表性 Paddle `.cu` 翻译单元？
2. 是否能把注册项映射到有类型的 Kernel 入口？
3. 是否能为零 grid 和未检查 int32 窄化产生具体 Z3 反例？
4. 是否能保证所有不支持的相关结构输出 `UNKNOWN`，而不是误通过？

本阶段不实现 CI 阻断、完整第三方库契约、全仓库覆盖、复杂 device 内存安全和自动修复。

## 2. 分批策略

### 第一批：基础闭环

本次只实施：

- 任务 1：包骨架、结果模型和最小 CLI。
- 任务 2：直接 `PD_REGISTER_KERNEL` 注册扫描。
- 中文开发台账和验证证据。

第一批不安装 Clang、不调用 Z3、不解析真实 CUDA AST。

### 第二批：语义解析可行性

- 任务 3：编译参数发现与规范化。
- 任务 4：Clang 纯语法 AST 前端。

### 第三批：分析闭环

- 任务 5：边界 IR 与 AST 降低。
- 任务 6：抽象域与符号执行。
- 任务 7：CUDA 契约与结果分类。

### 第四批：真实 PHI 评估

- 任务 8：代表性 PHI 源码可行性矩阵与决策报告。

当前计划状态（2026-08-03）：任务 1-7 已完成，任务 8 尚未开始。任务 8 仍遵守非侵入式约束：只读 Paddle 源码和构建元数据，在独立分析器进程中完成解析与推导；不修改 Paddle 文件，不插桩，不链接或构建 Paddle，不运行 GPU。允许生成 AST 缓存、recipe、manifest 和报告等分析 sidecar。

每一批只有在前一批测试通过、开发台账已更新且风险可接受后才能启动。

## 3. 计划文件结构

```text
tools/phi_boundary_analyzer/
  __init__.py          对外导出和版本。
  cli.py               命令行入口。
  model.py             清单、源码、结果和问题记录。
  inventory.py         YAML 与注册信息发现。
  compile_db.py        编译命令发现和 NVCC 到 Clang 的规范化。
  clang_ast.py         Clang 纯语法进程与 AST 缓存。
  ir.py                强类型边界 IR。
  lowering.py          Clang JSON AST 到边界 IR。
  domains.py           数学整数、位向量、Tensor 元数据和路径状态。
  executor.py          符号路径探索。
  contracts.py         CUDA launch 与拒绝契约。
  classify.py          结果分类和反例提取。
  report.py            JSON 与文本报告。
  requirements.txt     分析器独立依赖。
test/tools/phi_boundary_analyzer/
  fixtures/
  test_model.py
  test_cli.py
  test_inventory.py
  test_compile_db.py
  test_clang_ast.py
  test_lowering.py
  test_executor.py
  test_classify.py
  test_feasibility.py
docs/phi_boundary_analyzer/
  development-log.md   中文开发台账。
  experimental-environment.md
                       解析 profile、安装步骤和实验门禁。
  feasibility-report.md
```

## 4. 任务 1：包骨架、结果模型与 CLI

**文件：**

- 新建：`tools/phi_boundary_analyzer/__init__.py`
- 新建：`tools/phi_boundary_analyzer/model.py`
- 新建：`tools/phi_boundary_analyzer/cli.py`
- 新建：`test/tools/phi_boundary_analyzer/test_model.py`
- 新建：`test/tools/phi_boundary_analyzer/test_cli.py`

- [x] **步骤 1：先写结果模型失败测试**

测试必须证明：

- `KernelVariant` 能生成稳定 `InventoryId`。
- `AnalysisResult` 包含四种且互不相同的结果。
- `UNKNOWN` 不能等于 `SUPPORTED_STATIC`。
- 结果对象可序列化为确定性字典。

核心测试接口：

```python
variant = KernelVariant(
    kernel_name='pool2d',
    backend='GPUDNN',
    layout='ALL_LAYOUT',
    dtype='FLOAT32',
    source=Path('paddle/phi/kernels/gpudnn/pool_kernel.cu'),
    line=337,
)
assert variant.inventory_id == InventoryId(
    'pool2d/GPUDNN/ALL_LAYOUT/FLOAT32/'
    'paddle/phi/kernels/gpudnn/pool_kernel.cu:337'
)
```

- [x] **步骤 2：运行测试并确认正确失败**

```bash
python -m pytest test/tools/phi_boundary_analyzer/test_model.py -q
```

期望：因为 `tools.phi_boundary_analyzer` 尚不存在而失败。

- [x] **步骤 3：实现最小结果模型**

必须定义：

```python
InventoryId = NewType('InventoryId', str)


class AnalysisResult(str, Enum):
    SUPPORTED_STATIC = 'supported_static'
    CLEAN_REJECT = 'clean_reject'
    BUG = 'bug'
    UNKNOWN = 'unknown'


class Confidence(str, Enum):
    HIGH = 'high'
    MEDIUM = 'medium'
    LOW = 'low'
```

`KernelVariant` 使用不可变 dataclass，字段为 Kernel 名称、Backend、Layout、dtype、源码路径和行号。

- [x] **步骤 4：先写 CLI 失败测试**

CLI 第一批只支持：

```text
python -m tools.phi_boundary_analyzer.cli --help
python -m tools.phi_boundary_analyzer.cli inventory --source <file> --format json
```

测试必须证明未知子命令返回非零值，`--help` 输出包含中文说明和 `inventory` 子命令。

- [x] **步骤 5：实现最小 CLI 并运行回归**

CLI 使用标准库 `argparse`。`inventory` 调用任务 2 的扫描函数；任务 2 完成前可通过注入 handler 测试参数解析，不得提前实现注册扫描。

```bash
python -m pytest \
  test/tools/phi_boundary_analyzer/test_model.py \
  test/tools/phi_boundary_analyzer/test_cli.py -q
```

期望：全部通过。

## 5. 任务 2：直接注册扫描

**文件：**

- 新建：`tools/phi_boundary_analyzer/inventory.py`
- 新建：`test/tools/phi_boundary_analyzer/fixtures/registrations.cu`
- 新建：`test/tools/phi_boundary_analyzer/test_inventory.py`
- 修改：`tools/phi_boundary_analyzer/cli.py`

- [x] **步骤 1：建立直接注册 fixture**

```cpp
PD_REGISTER_KERNEL(relu, GPU, ALL_LAYOUT, phi::ReluKernel, float, double) {}

PD_REGISTER_KERNEL(pool2d,
                   GPUDNN,
                   ALL_LAYOUT,
                   phi::Pool2dKernel,
                   float) {}
```

- [x] **步骤 2：先写失败测试**

测试必须覆盖：

- 单行注册。
- 多行注册。
- 一个注册声明中的多个 dtype。
- 注释和字符串中的伪宏不被扫描。
- 括号嵌套不破坏顶层参数切分。
- 无法解析的宏生成注册产生诊断，不能静默丢失。

- [x] **步骤 3：运行测试并确认正确失败**

```bash
python -m pytest test/tools/phi_boundary_analyzer/test_inventory.py -q
```

期望：因为 `scan_registration_file` 不存在而失败。

- [x] **步骤 4：实现平衡 token 扫描器**

扫描器只负责阶段 0 的直接注册语法：

1. 定位 `PD_REGISTER_KERNEL` 与 `PD_REGISTER_GENERAL_KERNEL`。
2. 跳过注释、字符和字符串常量。
3. 平衡圆括号、花括号、方括号与尖括号。
4. 只在顶层逗号处分割参数。
5. 读取 Kernel 名称、Backend、Layout、实现符号和 dtype 列表。
6. 每个 dtype 生成一个 `KernelVariant`。
7. 对无法确定的注册生成 `InventoryDiagnostic`。

公开接口为 `scan_registration_file(path: Path) -> tuple[list[KernelVariant], list[InventoryDiagnostic]]`。实现文件中不得保留占位实现。

- [x] **步骤 5：接通 CLI JSON 输出**

JSON 输出按 `inventory_id` 排序，并固定字段顺序。诊断输出到同一 JSON 的 `diagnostics` 数组，命令存在诊断时仍成功退出；文件不可读或参数无效时失败退出。

- [x] **步骤 6：运行第一批完整测试**

```bash
python -m pytest test/tools/phi_boundary_analyzer -q
ruff check tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer
git diff --check
```

期望：全部测试通过、ruff 无诊断、diff 无空白错误。

## 6. 任务 3：编译参数发现与规范化

**文件：**

- 新建：`tools/phi_boundary_analyzer/compile_db.py`
- 新建：`test/tools/phi_boundary_analyzer/test_compile_db.py`

实现顺序：

- [x] 先测试 `compile_commands.json` 加载。
- [x] 先测试 `ninja -t compdb` JSON 加载。
- [x] 先测试 NVCC 参数保留、删除和未知参数诊断。
- [x] 实现 `CompileCommand` 和命令规范化。
- [x] 验证输出只包含 `-fsyntax-only`，不包含 `-c`、`-o`、链接或代码生成参数。

允许的命令只用于读取构建元数据：

```bash
ninja -C build -t compdb
```

不得调用任何 Ninja build target。

## 7. 任务 4：Clang 纯语法 AST 前端

**文件：**

- 新建：`tools/phi_boundary_analyzer/clang_ast.py`
- 新建：`test/tools/phi_boundary_analyzer/fixtures/safe_zero_size.cu`
- 新建：`test/tools/phi_boundary_analyzer/test_clang_ast.py`

实现顺序：

- [x] 先测试能发现函数、整数转换和调用节点。
- [x] 实现无 shell 的 Clang 子进程调用、超时和错误保存。
- [x] 实现轻量不可变 AST 节点。
- [x] 实现按源码、命令、Clang 版本、入口过滤条件和 schema 版本的缓存键。
- [x] 在固定 Clang 缺失或不兼容时停止本批次，不得切换到无类型 parser。

解析命令优先包含：

```text
-x cuda --cuda-host-only
--cuda-path=<cuda-header-profile> -nocudalib
-fsyntax-only -Xclang -ast-dump=json
-Xclang -ast-dump-filter -Xclang <kernel-entry>
```

只有原生 CUDA Header 发现失败且原因明确时，才允许尝试 `-nocudainc -I<cuda-header-profile>/include -include cuda_runtime.h`。两种解析模式必须使用不同命令哈希；不得增加伪 CUDA 宏 Header。

第二批验证表明 Clang 20.1.2 与 CUDA 13.2 Header 不能稳定解析真实 PHI 翻译单元，因此该组合只记录为 `UNKNOWN(cuda-header-incompatible)`。进入任务 5 前必须验证 `Clang 20.1.2 + CUDA 12.8.2 Header` 解析专用 profile。

## 7A. 任务 4A：解析专用 Header profile 门禁

**文件：**

- 新建：`docs/phi_boundary_analyzer/experimental-environment.md`
- 新建：`tools/phi_boundary_analyzer/profile.py`
- 新建：`test/tools/phi_boundary_analyzer/test_profile.py`
- 修改：`tools/phi_boundary_analyzer/compile_db.py`
- 修改：`tools/phi_boundary_analyzer/clang_ast.py`
- 修改：`test/tools/phi_boundary_analyzer/test_compile_db.py`
- 修改：`test/tools/phi_boundary_analyzer/test_clang_ast.py`
- 修改：`docs/phi_boundary_analyzer/development-log.md`

实现顺序：

- [x] 定义 profile 的边界、分层、版本和 manifest 字段。
- [x] 编写隔离解包、宿主机并行安装和容器备选步骤。
- [x] 准备 `Clang 20.1.2 + CUDA 12.8.2` 的 `phi-common-v1` profile。
- [x] 先测试 profile 参数进入规范化命令和缓存键。
- [x] 实现 profile 配置读取及 `--cuda-path` 原生解析命令。
- [x] 验证最小 fixture，不生成目标文件。
- [x] 验证 `load_kernel.cu` 的 `phi::LoadKernel`，记录诊断、耗时和 AST 大小。
- [x] 门禁通过后暂不增加 activation、pool 和 conv；先固化解析证据并实现保守 IR 降低，再扩展源码范围。

安装与实验命令以 `docs/phi_boundary_analyzer/experimental-environment.md` 为准。CUDA 12.8 Header 只允许通过显式 profile 路径使用，不得修改默认 CUDA 13.2 环境。

## 7B. 任务 4B：可复现解析证据

语义前端已经通过可行性门禁，但首轮实验复用了无法证明生成 commit 的既有 build 元数据，并继承了宿主机 `LD_LIBRARY_PATH`。进入边界 IR 前先完成一个小范围的证据固化批次，避免 AST 正确而输入来源不可复现。

**文件：**

- 新建：`tools/phi_boundary_analyzer/recipe.py`
- 新建：`test/tools/phi_boundary_analyzer/test_recipe.py`
- 修改：`tools/phi_boundary_analyzer/compile_db.py`
- 修改：`tools/phi_boundary_analyzer/clang_ast.py`
- 修改：`tools/phi_boundary_analyzer/cli.py`
- 修改：`test/tools/phi_boundary_analyzer/test_compile_db.py`
- 修改：`test/tools/phi_boundary_analyzer/test_clang_ast.py`
- 修改：`test/tools/phi_boundary_analyzer/test_cli.py`
- 修改：`docs/phi_boundary_analyzer/development-log.md`

实现顺序：

- [x] 先测试 `ParseRecipe` 确定性记录源码 SHA256、原始/规范化命令 SHA256、profile ID/指纹、Clang 版本、build/compdb SHA256、入口过滤条件和源码根映射。
- [x] 先测试缺少 build 元数据、生成 Header 目录或 profile 文件时拒绝解析，并输出具体证据缺口，不能静默回退到系统目录。
- [x] 先测试 Clang 子进程移除 `CUDA_HOME`、`CUDA_PATH`、`LD_LIBRARY_PATH`、`LIBRARY_PATH`、`CPATH`、`C_INCLUDE_PATH`、`CPLUS_INCLUDE_PATH`、`NVCC_PREPEND_FLAGS` 和 `NVCC_APPEND_FLAGS`。
- [x] 实现不可变 `ParseRecipe`、确定性 JSON 和内容哈希；AST 缓存键改为绑定 recipe 哈希。
- [x] 增加窄范围 `parse` CLI，显式接收 `--profile`、`--build-dir`、`--source`、`--entry`、`--source-root` 和 `--cache-dir`，输出 recipe、诊断、耗时、AST 节点数和缓存命中状态。
- [x] 用 `safe_zero_size.cu` 与 `LoadKernel` 重放；新旧 AST 节点计数和入口类型一致，设备和 CUDA 动态库访问均为 0。
- [x] 把 build 生成 commit 无法证明的情况标记为 `provenance-unverified`；只有同 commit 重建元数据或补齐可验证 sidecar 后才能标记 `provenance-verified`。

任务 4B 不增加算子覆盖，不降低 IR，不调用 Z3。通过条件是同一 recipe 可重复得到相同缓存键、入口类型和节点统计，并且任何环境或输入漂移都产生新 recipe 哈希或明确拒绝。

## 8. 任务 5：边界 IR 与 AST 降低

**文件：**

- 新建：`tools/phi_boundary_analyzer/ir.py`
- 新建：`tools/phi_boundary_analyzer/lowering.py`
- 新建：`test/tools/phi_boundary_analyzer/test_lowering.py`

实现顺序：

- [x] 先建立只含 `numel()`、维度读取、整数算术、比较、显式/隐式转换、分支、提前返回和 launch 形态调用的 CUDA fixture。
- [x] 先测试不可变 IR 能区分数学整数、有符号/无符号机器整数、布尔条件、Tensor 元数据、普通调用、launch 和 `Opaque`。
- [x] 先测试每个 IR 节点保存源码文件、行、列、Clang 类型名和整数位宽；`int64_t -> int` 不得退化为无类型转换。
- [x] 实现 `ir.py` 的最小节点集合，不加入循环展开、指针别名、模板实例化或 device 内存模型。
- [x] 先测试 `lowering.py` 只降低已声明语义子集；与边界相关但不支持的 AST 必须生成带原因的 `Opaque`，不能删除或标记安全。
- [x] 实现函数体、表达式、条件分支和调用的 AST 降低，并为无关声明提供可审计的跳过计数。
- [x] 在 fixture 和 `LoadKernel` 上记录 AST kind 覆盖率、IR 节点数、`Opaque` 原因和源码位置保真率。
- [x] 只有所有相关未知结构均进入 `Opaque` 或显式的未解析调用、整数位宽完全保留且测试通过，才进入 Z3 抽象域阶段。

任务 5 已通过第一小批门禁。这里的“显式未解析调用”是 `Call(resolved=False)`：工具知道调用名称，但 Clang 在模板阶段还没有选定具体重载。它与 `Opaque` 一样不能被后续阶段当作安全事实；任务 6 遇到它时必须停止该路径的确定性推导并输出 `UNKNOWN`。纯模板类型说明不会在运行时执行，因此可以带通俗原因只记录、不生成 IR。逐节点统计必须覆盖入口函数的全部 AST 节点，不允许出现无原因的跳过项。

## 9. 任务 6：抽象域与符号执行

**文件：**

- 新建：`tools/phi_boundary_analyzer/domains.py`
- 新建：`tools/phi_boundary_analyzer/executor.py`
- 新建：`test/tools/phi_boundary_analyzer/test_executor.py`

实现顺序：

- [x] 先测试 `INT32_MAX + 1` 转 `int32` 的精确回绕。
- [x] 定义 `TensorState`、`BoundarySeed` 和 `PathState`。
- [x] 实现 0-size 与大 Tensor seed。
- [x] 只探索可满足分支。
- [x] 路径、求解器或内联预算耗尽时记录不透明原因。

任务 6 第一小批已通过。Tensor 的 `numel` 和维度使用 Z3 数学整数，C++ 机器整数使用固定宽度位向量；从 Tensor 元数据进入 C++ 整数时显式执行 `Int2BV`，因此窄化和回绕不会丢失。执行器目前只解释 fixture 已覆盖的赋值、整数表达式、比较、转换、`if`、提前返回和 launch。`Opaque`、模板未解析调用、无函数体普通调用或预算耗尽都会留下 `UNKNOWN` 原因。执行结果提供 schema 版本为 1 的确定性 JSON 数据，但任务 6 不判断 CUDA 契约是否合法，也不输出 `BUG` 或 `CLEAN_REJECT`。

## 10. 任务 7：CUDA 契约与分类

**文件：**

- 新建：`tools/phi_boundary_analyzer/contracts.py`
- 新建：`tools/phi_boundary_analyzer/classify.py`
- 新建：`test/tools/phi_boundary_analyzer/test_classify.py`

必须先建立四类 fixture：零 grid、提前拒绝大 Tensor、int32 窄化、不透明第三方调用。

分类优先级固定为：

```text
可满足违规 -> BUG
相关不透明行为或预算耗尽 -> UNKNOWN
所有边界路径在危险点前拒绝 -> CLEAN_REJECT
所有可达危险点契约合法 -> SUPPORTED_STATIC
不存在可行边界路径 -> UNKNOWN
```

任务 7 第一小批已通过。fixture 覆盖零 grid、提前拒绝大 Tensor、相关 int32 窄化、不透明普通调用、合法 launch，并额外增加“发生窄化但不影响路径条件或 launch”的反例，避免明显误报。当前 CUDA 契约只检查 grid/block 各维严格大于 0，以及与路径条件或 launch 有数据依赖的机器整数窄化是否保持原值。分类器严格执行上述优先级；存在可满足违规时，即使其他路径为 `UNKNOWN`，整体仍输出 `BUG`。分类报告提供 schema 版本为 1 的确定性 JSON 数据。

当前 `SUPPORTED_STATIC` 只表示通过这两个已建模契约，不包含设备型号相关的最大 grid、最大 block、最大线程数、shared memory、stream、指针、第三方库或 device Kernel 内部访问规则。这些缺口在扩大真实算子范围前必须进入契约完整性清单，不能把第一小批结果解释为完整 CUDA 安全证明。

## 11. 任务 8：真实 PHI 可行性矩阵

代表性源码：

| 类别 | 源码 |
|---|---|
| 元素级 | `paddle/phi/kernels/gpu/activation_kernel.cu` |
| 归约 | `paddle/phi/kernels/gpu/reduce_kernel.cu` |
| 索引 | `paddle/phi/kernels/gpu/gather_kernel.cu` |
| 原生池化 helper | `paddle/phi/kernels/funcs/pooling.cu` |
| GPUDNN 池化 | `paddle/phi/kernels/gpudnn/pool_kernel.cu` |
| GPUDNN 卷积 | `paddle/phi/kernels/gpudnn/conv_kernel.cu` |
| Launch helper | `paddle/phi/backends/gpu/gpu_launch_config.h` |

决策规则：

- `GO`：七个源码都能解析；直接代表性注册都能映射；两类注入问题都能发现；不透明路径绝不通过。
- `CONDITIONAL_GO`：至少五个源码可解析，且包含一个 GPUDNN 源码；注入问题全部发现；剩余失败原因明确且可限界。
- `NO_GO`：无法在无代码生成条件下解析代表性 CUDA 源码、无法映射注册入口、漏掉注入问题，或不透明路径被误判通过。

报告必须记录解析覆盖、注册映射、IR 节点覆盖、结果数量、求解时间、`UNKNOWN` 原因和环境版本。

## 12. 开发台账要求

`docs/phi_boundary_analyzer/development-log.md` 是实施阶段的事实来源，每次修改至少更新：

1. 当前批次目标和非目标。
2. 任务与步骤状态。
3. 实际变更文件。
4. 已运行命令、退出码和关键结果。
5. 计划偏差与原因。
6. 已知风险和下一步门禁。

代码状态与台账冲突时，以代码和新鲜验证证据为准，并立即修正文档。

## 13. 阶段 0 完成检查

- [ ] 可行性报告没有未分类的缺失源码。
- [ ] 没有命令生成目标文件或链接 Paddle 库。
- [ ] 每个解析失败都包含可复现的纯语法命令。
- [ ] 独立注册清单与 AST 映射完成对账。
- [ ] 零 grid 和 int32 窄化问题都有具体反例。
- [ ] 删除 guard 会把 `CLEAN_REJECT` 变为 `BUG`。
- [ ] 相关不透明调用和预算耗尽输出 `UNKNOWN`。
- [ ] 决策明确为 `GO`、`CONDITIONAL_GO` 或 `NO_GO`。

只有 `GO` 或经人工接受的 `CONDITIONAL_GO` 才能进入完整清单、Host 边界分析、第三方契约、device 索引和 CI 治理的后续计划。
