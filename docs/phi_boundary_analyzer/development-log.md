# PaddlePhiAnalyzer 开发台账

## 1. 基本信息

- 仓库：`PaddlePhiAnalyzer`
- 路径：`/root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/PaddlePhiAnalyzer`
- 代码来源：原 Paddle worktree 的分析器实现快照；Paddle 源码仍作为外部只读输入
- 开始日期：2026-07-30
- 当前阶段：阶段 0，第三批任务 7 已完成，下一步进入任务 8 真实 PHI 小范围矩阵
- 总体设计状态：已获用户批准

## 1.1 当前进度摘要（2026-08-03）

本台账随分析器迁移到独立仓库。第 1 至第 14 节保留原 Paddle worktree 中的实验历史和证据路径；后续新增记录以本仓库为准。

截至本次记录，工具已经完成从“注册清单”到“符号执行和 CUDA 契约分类”的最小闭环：

| 阶段 | 状态 | 当前结论 |
|---|---|---|
| 任务 1-2：模型、CLI、注册清单 | 已完成 | 可稳定扫描直接注册并输出确定性 JSON |
| 任务 3-4A：编译命令、Clang AST、Header profile | 已完成 | `Clang 20.1.2 + CUDA 12.8.2 Header` 可解析 `LoadKernel` |
| 任务 4B：可复现解析证据 | 已完成 | recipe、环境净化、缓存和来源哈希已固化 |
| 任务 5：边界 IR | 已完成 | 真实 `LoadKernel` 的 543 个入口 AST 节点全部分类，未记账 0 个 |
| 任务 6：符号执行 | 已完成 | 已覆盖 0-size、`2147483648` 和未知循环的保守路径结果 |
| 任务 7：CUDA 契约与分类 | 已完成 | 六类边界 fixture 覆盖 `BUG`、`UNKNOWN`、`CLEAN_REJECT`、`SUPPORTED_STATIC` |
| 任务 8：真实 PHI 小范围矩阵 | 待开始 | 先分析 launch helper 和一个元素级 GPU Kernel |

在 Clang profile 可用时的最近一次完整验证为 `python -m pytest -q test/tools/phi_boundary_analyzer`：64 个测试通过；Ruff、`compileall`、Markdown/bash 检查和完整仓库 `pre-commit` 均通过。本次复核发现实验机状态已漂移，详见第 16 节。

## 1.2 是否侵入修改 Paddle

**结论：当前系统不需要侵入修改 Paddle 框架源码。** “读取”与“修改”是两件事，本工具只读以下输入：

- PHI `.cc/.cu/.h` 源码、注册宏和 YAML；
- 既有 `compile_commands.json` 或 Ninja 编译元数据；
- 解析专用 Header profile 和其 manifest。

分析过程全部在 `tools/phi_boundary_analyzer/` 的独立 Python 代码中完成：Clang 只生成 JSON AST，随后由本工具降低为边界 IR、执行 Z3 符号路径并套用 CUDA 契约。不会修改 Paddle 源文件，不插入宏、运行时 hook 或插桩，不改变注册逻辑，不链接或重新编译 Paddle，也不启动 GPU。

若后续发现真实缺陷，修复会作为单独的 Paddle 代码变更交由人工评审；分析器只输出源码位置、路径约束和反例，不自动回写框架。sidecar、契约和报告属于工具元数据，不属于 Paddle 侵入式改造。

## 2. 已确认决策

1. 首期只覆盖 PHI `GPU` 和 `GPUDNN`。
2. 采用 `SUPPORTED_STATIC`、`CLEAN_REJECT`、`BUG`、`UNKNOWN` 四级结果。
3. 不验证数值精度和算法正确性，只验证边界安全与提前拒绝。
4. 只采用 Clang AST 上的抽象解释与符号执行路线。
5. 默认不分配真实 Tensor、不执行 CUDA、不链接或构建 Paddle。
6. 允许 Clang 预处理和语义 AST 解析。
7. 只有确实无法推进语义解析时才允许增量构建，且必须记录原因。
8. 所有项目文档使用中文，代码标识和协议常量保留原文。
9. 实施从小范围开始，每批都使用文档和新鲜验证证据跟踪。
10. 首个解析专用 Header profile 选择 `Clang 20.1.2 + CUDA 12.8.2 Header`，运行 Toolkit 继续使用 CUDA 13.2。
11. Profile 优先通过软件包隔离解包建立；不修改 `/usr/local/cuda`、全局 `PATH`、`CUDA_HOME` 或 `LD_LIBRARY_PATH`。

## 3. 第一批实施记录

### 3.1 目标

- 建立分析器 Python 包骨架。
- 定义结果枚举、置信度、稳定清单 ID 和 Kernel 变体模型。
- 建立最小中文 CLI。
- 扫描直接 `PD_REGISTER_KERNEL` 与 `PD_REGISTER_GENERAL_KERNEL` 注册。
- 输出确定性 JSON 清单和显式诊断。

### 3.2 非目标

- 不安装或调用 Clang。
- 不调用 Z3。
- 不解析 CUDA AST。
- 不建立完整 PHI 清单。
- 不扫描宏生成的完整注册族。
- 不接入 CI。

### 3.3 状态

| 项目 | 状态 | 证据 |
|---|---|---|
| 总体设计中文化 | 已完成 | 总体设计文档已替换为中文 |
| 阶段 0 计划中文化 | 已完成 | 实施计划已替换为中文 |
| 结果模型测试 | 已转绿 | 4 个测试通过，pytest 退出码 0 |
| 结果模型实现 | 已完成 | 不可变模型、稳定 ID 和确定性字典已实现 |
| CLI 测试与实现 | 已转绿 | 与模型测试合计 6 个测试通过，pytest 退出码 0 |
| 注册扫描测试与实现 | 已转绿 | 第一批合计 10 个测试通过，pytest 退出码 0 |
| 真实源码只读扫描 | 已完成 | 141 个直接变体、2 条宏诊断，包含 `relu`、`pool2d`、`conv2d` |
| ruff 检查 | 已完成 | 自动修正后检查与格式验证通过 |
| 第一批验证 | 已完成 | 测试、ruff、compileall、真实扫描和文本检查均通过 |

## 4. 验证记录

### 4.1 结果模型红灯

- 命令：`python -m pytest test/tools/phi_boundary_analyzer/test_model.py -q`
- 退出码：2
- 结果：收集阶段出现 1 个错误。
- 关键原因：`ModuleNotFoundError: No module named 'tools.phi_boundary_analyzer'`。
- 判断：失败原因与“生产包尚未实现”的预期一致，可以进入最小实现。

### 4.2 结果模型绿灯

- 命令：`python -m pytest test/tools/phi_boundary_analyzer/test_model.py -q`
- 退出码：0
- 结果：4 个测试通过。

### 4.3 CLI 红灯

- 命令：`python -m pytest test/tools/phi_boundary_analyzer/test_cli.py -q`
- 退出码：1
- 结果：2 个测试失败。
- 关键原因：`No module named tools.phi_boundary_analyzer.cli`。
- 判断：帮助与未知命令测试均有效命中缺失行为，可以实现最小 CLI。

### 4.4 模型与 CLI 绿灯

- 命令：`python -m pytest test/tools/phi_boundary_analyzer/test_cli.py test/tools/phi_boundary_analyzer/test_model.py -q`
- 退出码：0
- 结果：6 个测试通过。

### 4.5 注册扫描红灯

- 命令：`python -m pytest test/tools/phi_boundary_analyzer -q`
- 退出码：2
- 结果：收集阶段出现 1 个错误。
- 关键原因：`No module named tools.phi_boundary_analyzer.inventory`。
- 判断：注册扫描测试已命中缺失功能，可以实现最小扫描器。

### 4.6 第一批测试绿灯

- 命令：`python -m pytest test/tools/phi_boundary_analyzer -q`
- 退出码：0
- 结果：10 个测试通过。

### 4.7 真实 PHI 源码只读扫描

- 输入：`activation_kernel.cu`、`pool_kernel.cu`、`conv_kernel.cu`。
- 退出码：0
- 结果：识别 141 个直接注册变体，产生 2 条宏定义诊断。
- 关键检查：`relu`、`pool2d`、`conv2d` 均进入清单。
- 限制：未进行预处理分支裁剪，也未展开 activation 注册宏，符合第一批范围。

### 4.8 首次 ruff 检查

- 命令：`ruff check tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer`
- 退出码：1
- 结果：发现 2 个可修正的 import 顺序问题。
- 处理：安装 `ruff 0.16.0`，按仓库配置修正 import 和格式。

### 4.9 第一批最终复验

- `python -m pytest test/tools/phi_boundary_analyzer -q`
  - 退出码：0
  - 结果：10 个测试通过。
- `ruff check tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer`
  - 退出码：0
  - 结果：全部检查通过。
- `ruff format --check tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer`
  - 退出码：0
  - 结果：7 个文件均已格式化。
- `python -m compileall -q tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer`
  - 退出码：0
- 真实 PHI 源码只读扫描
  - 退出码：0
  - 结果：141 个直接注册变体、2 条宏定义诊断。
  - 确认：输出按稳定 ID 排序，包含 `relu`、`pool2d`、`conv2d`。
- 中文文档与文本检查
  - 退出码：0
  - 结果：无占位符、无尾随空白、Markdown 代码围栏配对。

## 5. 计划偏差

原英文计划试图一次覆盖整个阶段 0。根据用户“小范围开始实现”的要求，实施被拆成四批。本批仅执行任务 1 和任务 2，Clang、IR、Z3 和真实 PHI 评估后移。

## 6. 已知风险

1. Paddle 注册宏存在多层宏生成，本批直接扫描只能形成保守清单。
2. C++ 尖括号既可表示模板也可表示比较运算，纯 token 扫描必须限制使用场景。
3. 扫描器不得把注释、字符串或宏定义模板误识别为真实注册。
4. 第一批清单不代表最终覆盖率，只验证稳定 ID、诊断和 CLI 数据流。

## 7. 下一门禁

第一批门禁已满足。启动 Clang 编译参数与 AST 前端前，仍需确认固定 Clang 版本和 CUDA Header 兼容策略：

- [x] 所有新增单测通过。
- [x] ruff 无新增诊断。
- [x] CLI JSON 输出确定且可复现。
- [x] 无法解析的注册产生显式诊断。
- [x] 开发台账包含红灯、绿灯和最终验证证据。
- [x] 固定 Clang 20 与当前 CUDA 13.2 Header 的兼容性已验证，结论为不兼容。
- [x] 候选解析专用 CUDA Header profile 已选定。
- [ ] 候选 profile 已安装并通过最小真实 PHI 解析验证。

## 8. 第二批：语义解析可行性

### 8.1 目标

- 读取 `compile_commands.json` 和 `ninja -t compdb` 输出。
- 将 NVCC 编译命令规范化为 Clang 纯语法命令。
- 固定 Clang 20，并验证与 CUDA 13.2 Header 的兼容性。
- 建立 JSON AST 前端、诊断和缓存。
- 对最小 fixture 和代表性 Paddle `.cu` 做只读解析评估。

### 8.2 非目标

- 不生成目标文件。
- 不运行 Ninja build target。
- 不链接 Paddle。
- 不初始化 CUDA。
- 不降低边界 IR，不调用 Z3。

### 8.3 启动核查

- `apt-cache` 提供 `clang-20 20.1.2`。
- 当前环境 CUDA Toolkit 为 13.2。
- 原 Paddle build 可通过 `ninja -t compdb` 输出真实 NVCC 命令。
- compdb 包含源码、include、define、C++ 标准、CUDA 架构和输出参数。
- 当前 worktree 没有本地 build 目录，第二批只读取原 checkout 的 build 元数据。

### 8.4 状态

| 项目 | 状态 | 证据 |
|---|---|---|
| 编译命令测试与实现 | 已完成 | 4 个测试通过，真实 compdb 命令无参数诊断 |
| Clang 20 安装 | 已完成 | `/usr/bin/clang++-20`，版本 20.1.2 |
| AST 前端测试与实现 | 已完成 | 4 个 AST 测试通过，支持缓存、过滤和错误保留 |
| 最小 fixture 解析 | 已完成 | CUDA 语法 AST 与入口过滤均通过 |
| 真实 `.cu` 解析 | `UNKNOWN` | Clang 20 与 CUDA 13.2 Header 系统性不兼容 |

### 8.5 编译命令 TDD 证据

- 首次红灯：缺少 `compile_db` 模块，pytest 退出码 2。
- 第一轮绿灯：compdb 加载和 NVCC 参数规范化 3 个测试通过。
- Ninja 入口红灯：缺少 `load_ninja_compdb`，pytest 退出码 2。
- Ninja 入口绿灯：任务 3 合计 4 个测试通过。
- 真实元数据：读取 5195 条 Ninja compdb 记录。
- `activation_kernel.cu`：找到 1 条精确 GPU 命令，规范化后未知参数诊断为 0。
- 安全约束：输出包含 `-fsyntax-only`，不包含 `-c`、`-o`、gencode 或链接参数。

### 8.6 Clang AST TDD 证据

- 安装：`clang-20 20.1.2`，没有生成或链接 Paddle 产物。
- 首次红灯：缺少 `clang_ast` 模块，pytest 退出码 2。
- 实现后首次运行：1 个错误测试通过，2 个成功路径测试因 CUDA Header 兼容失败。
- 调整为 `-nocudainc -nocudalib` 后，最小 fixture 成功生成 CUDA 语法 AST。
- 入口过滤：显式 runtime 条件下完整 AST 约 58 MB，过滤 `SafeKernel` 后约 25 KB，JSON 有效。
- 最终单测：4 个 AST 测试通过，覆盖函数、转换、调用、缓存、过滤和错误诊断。

### 8.7 真实 PHI 兼容性调查

目标：`paddle/phi/kernels/gpu/load_kernel.cu` 中的 `phi::LoadKernel`。

1. Clang 自动 CUDA runtime wrapper：失败。
   - Clang 20 只部分支持到 CUDA 12.8。
   - CUDA 13.2 `math_functions.hpp` 语法不兼容。
   - Clang wrapper 仍引用 CUDA 13.2 已移除的 `texture_fetch_functions.h`。
2. `-nocudainc -nocudalib`：最小 fixture 成功，真实 PHI 失败。
   - Clang 标准库 wrapper 在 `<algorithm>` 处缺少 `__host__`、`__device__`。
3. 显式预包含 `cuda_runtime.h`：最小 fixture 成功，真实 PHI 失败。
   - `cuda_wrappers/new` 与 libstdc++ placement new/delete 重定义。
4. 禁用 Clang `new/algorithm/cmath/complex` wrapper：真实 PHI 仍失败。
   - libstdc++ 缺少 `align_val_t`、`nothrow_t` 和数学声明，说明 wrapper 与标准库存在整体耦合。

依据系统化调试门禁，不继续叠加第四类本地兼容宏或伪头文件。当前 profile 结论为 `UNKNOWN(cuda-13.2-clang-20-incompatible)`。

### 8.8 下一工具链门禁

推荐优先级：

1. **推荐：Clang 20 + CUDA 12.8 解析专用 Header profile。** Clang 明确部分支持到 12.8，运行环境仍可保持 CUDA 13.2；分析只使用 Header，不链接、不运行 CUDA。
2. 更新到明确支持 CUDA 13.2 的更高版本 Clang；当前 Ubuntu 源没有可用版本。
3. 使用 NVCC 预处理输出再交给 Clang；会引入前端语义差异，只作为后备方案。

候选方案已选择为 `Clang 20.1.2 + CUDA 12.8.2 Header`，但尚未安装和验证。在 profile 通过最小 fixture 与 `LoadKernel` 门禁前，不启动边界 IR 与 Z3 实现，避免建立在不可解析的 AST 基础上。

### 8.9 第二批最终复验

- `python -m pytest test/tools/phi_boundary_analyzer -q`
  - 退出码：0
  - 结果：18 个测试通过。
- `ruff check tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer`
  - 退出码：0
  - 结果：全部检查通过。
- `ruff format --check tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer`
  - 退出码：0
  - 结果：11 个文件均已格式化。
- `python -m compileall -q tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer`
  - 退出码：0。
- 文档与产物检查
  - 退出码：0
  - 结果：无占位符、无尾随空白、Markdown 代码围栏配对。
  - 结果：worktree 中未产生 `.o`、`.so` 或 `.a` 文件。

第二批状态：编译元数据、命令规范化和 AST 前端基础设施完成；真实 PHI 源码在当前 Clang 20 + CUDA 13.2 Header profile 下明确标记为 `UNKNOWN`，已选择 CUDA 12.8.2 候选 profile，等待隔离安装与验证。

## 9. 解析专用 Header profile 设计记录

### 9.1 本轮目标

- 解释 profile 的技术边界，避免把它误解为运行环境降级或 CUDA mock。
- 固定首轮 Clang、CUDA Header、host 标准库和第三方 Header 分层。
- 编写可复现安装步骤、manifest 要求和实验顺序。
- 明确 profile 失败时输出 `UNKNOWN`，不再叠加本地伪宏。

### 9.2 当前环境证据

- Ubuntu 24.04.4 LTS，x86_64。
- `/usr/bin/clang++-20` 为 20.1.2。
- `/usr/local/cuda` 指向 `/usr/local/cuda-13.2`，NVCC 为 13.2.51。
- CUDA 软件源提供 `cuda-minimal-build-12-8 12.8.2-1`。
- CUDA 12.8 的 cudart、CCCL、cuBLAS、cuFFT、cuRAND、cuSOLVER、cuSPARSE 开发包可用。
- cuDNN CUDA 12 Header 包可用，但会与已安装的 CUDA 13 cuDNN Header 占用相同系统路径，因此只能下载后隔离解包。
- 当前未发现 Docker 或 Podman，容器方案不是首轮前置条件。

### 9.3 选定方案

首轮最初拟采用 `cuda-base-v1`。真实 `LoadKernel` 的传递头依赖更广，最终落地为 `clang20.1.2-cuda12.8.2-ubuntu24.04-x86_64-phi-common-v1`。软件包下载到共享存储并通过 `dpkg-deb -x` 解包，Clang 通过显式 `--cuda-path` 使用 profile；保留 `--cuda-host-only`、`-nocudalib` 与 `-fsyntax-only`。

Profile 是真实 Header、编译参数和版本证据的只读集合，不模拟 CUDA runtime，不加载库，不访问 GPU。完整设计和安装命令见 `docs/phi_boundary_analyzer/experimental-environment.md`。

### 9.4 下一小批门禁

- [x] Profile 定义、安装方式和 manifest 要求已文档化。
- [x] 隔离下载并解包 CUDA 12.8.2 `phi-common-v1` profile。
- [x] 记录软件包版本、哈希、Clang 版本和默认 CUDA 指向。
- [x] 让命令规范化器显式接收 profile。
- [x] 把 profile 内容哈希加入 AST 缓存键。
- [x] 解析最小 fixture。
- [x] 解析 `load_kernel.cu` 的 `phi::LoadKernel`。
- [x] 根据新鲜证据给出 `GO(semantic-frontend)`；暂不扩展 activation、pool 和 conv。

### 9.5 本轮变更

- 新增：`docs/phi_boundary_analyzer/experimental-environment.md`。
- 修改：总体设计，补充 profile 的正式定义和隔离原则。
- 修改：阶段 0 计划，增加任务 4A 和解析命令策略。
- 修改：开发台账，记录环境事实、候选方案和下一门禁。

本轮只编写文档，没有安装 CUDA 12.8，没有修改分析器代码，没有构建或链接 Paddle。

### 9.6 环境考察与验证证据

- APT 候选核查：CUDA 12.8 Update 2 的 `cuda-cudart-dev-12-8` 与 `cuda-cccl-12-8` 均为 12.8.90-1。
- APT 依赖模拟：`cuda-minimal-build-12-8` 会额外解析 NVCC、静态库和 `cuda-toolkit-12-config-common 12.9.79-1`。
- 方案修正：隔离 profile 改为通过 `apt-get download` 获取明确 Header 软件包白名单，不再解包 `cuda-minimal-build-12-8` 的完整依赖闭包。
- cuDNN 核查：`libcudnn9-headers-cuda-12 9.25.0.15-1` 可下载，但不能与系统 CUDA 13 cuDNN Header 并行安装。
- 容器核查：`nvidia/cuda:12.8.1-devel-ubuntu24.04` 存在；2026-07-30 的多架构 digest 为 `sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66`。
- Shell 文档检查：所有 `bash` 代码块通过 `bash -n`。
- Markdown 文档检查：无占位标记、无尾随空白、代码围栏配对。
- 回归测试：`python -m pytest test/tools/phi_boundary_analyzer -q` 为 18 个测试通过。
- 代码检查：ruff 检查通过，11 个 Python 文件格式符合要求。
- 产物检查：worktree 中未发现 `.o`、`.so` 或 `.a` 文件。

### 9.7 `phi-common-v1` 实施记录

- 实际 profile：`clang20.1.2-cuda12.8.2-ubuntu24.04-x86_64-phi-common-v1`。
- 内容：CUDA cudart、CRT、CCCL、cuBLAS、cuFFT、cuRAND、cuSOLVER、cuSPARSE 和 CUDA 12 对应的 cuDNN 9 Header。
- 完整性：9 个 `.deb` 的 SHA512 与 APT 元数据逐项一致；manifest 同时记录每个包的 SHA256。
- 体积：软件包归档约 1.1 GB，解包后的只读 sysroot 约 156 MB。
- Clang 探测：CUDA 根目录包含一个空 `bin/`，只满足目录布局检查，不安装或运行 NVCC。
- 额外 include：cuDNN multiarch Header 目录由 manifest 的 `include_dirs` 注入。
- profile 指纹：`a0e624bbeaa12c26cd43e8fd22f8787dc462caf727faa0183e6738eaa2c8d764`。
- 环境隔离：`/usr/local/cuda` 在实验后仍指向 `/usr/local/cuda-13.2`。
- 下载信任：镜像域名只允许用于传输加速，包内容以签名 APT 元数据中的 SHA512 为准。

### 9.8 `LoadKernel` 系统化调试与门禁结果

首轮真实解析仍出现 `cuda::std::complex` 缺失，随后伴随 `paddle/utils/variant.h` 模板错误。对比 NVCC compdb 与规范化命令后发现，分析器把所有包含 `third_party/cccl` 的 include 当作系统 CUDA 冲突路径删除了。新增回归断言先稳定复现红灯，再把冲突范围收窄到 `/usr/local/cuda`；Paddle 固定的 CCCL include 得以保留。

- 目标回归：1 个测试通过。
- `compile_db` 回归：4 个测试通过。
- 分析器完整回归：23 个测试通过。
- compdb：读取主 checkout 的 5195 条 Ninja 元数据，不执行任何 Ninja build target。
- 规范化：107 个参数，未映射诊断为 0，包含 `-fsyntax-only` 和 `-nocudalib`，不包含 `-c` 或 `-o`。
- 首次解析：3.043 秒，过滤 AST 为 3,841,492 字节、1107 个节点。
- 入口恢复：`LoadKernel` 类型完整，函数子树含 543 个节点、8 个 `CXXStaticCastExpr` 和 19 个 `CallExpr`。
- 缓存命中：约 0.011 秒。
- 设备隔离：同命令通过 `strace -f -e trace=%file` 复验，退出码 0，`/dev/nvidia*` 访问为 0。
- 产物：worktree 中未发现 `.o`、`.so` 或 `.a`。

结论为 `GO(semantic-frontend)`。该结论只允许进入小范围边界 IR 降低，不代表全 PHI 翻译单元可解析，也不验证真实 CUDA 执行、数值精度或算法正确性。下一批先固定 `UNKNOWN` 降低规则与源码位置保真，再决定是否扩展 activation、pool 和 conv。

### 9.9 本批最终验证

- `python -m pytest test/tools/phi_boundary_analyzer -q`：23 个测试通过。
- `ruff check tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer`：无诊断。
- `ruff format --check tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer`：13 个文件格式通过。
- `python -m compileall -q tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer`：退出码 0。
- Markdown 检查：代码围栏配对，所有 `bash` 代码块通过 `bash -n`。
- 空白检查：本项目新增代码和文档没有尾随空白。
- 产物检查：worktree 中没有 `.o`、`.so` 或 `.a` 文件。

本批没有构建或链接 Paddle，没有执行 NVCC，没有初始化 CUDA runtime，也没有运行任何 GPU Kernel。

## 10. 环境配置补全与下一阶段审计

### 10.1 本轮目标

- 把首轮实验实际使用的 host 工具链、Python 依赖、软件包白名单、目录布局、源码/build/profile 路径和内容哈希写入环境文档。
- 区分可行性证明与长期可复现分析输入，不能因 `LoadKernel` 已解析就忽略 build 元数据来源。
- 明确进入边界 IR 前的最小证据固化批次及退出门禁。

### 10.2 新发现的环境事实

- host 工具链为 Clang 20.1.2、GCC 13.3.0、glibc 2.39；Python 为 3.12.13。
- 当前 Python 已安装 PyYAML 6.0.3、networkx 3.6.1 和 z3-solver 4.15.4.0，但阶段 4A 未依赖它们。
- worktree 基线为 `0c4f2753507a8634aff45637ac77826d25ded5cd`。
- 提供既有 build 的主 checkout 当前 HEAD 为 `ebec4d82f1846e6b292ebb6a3725331a2b3c546a`，build 本身没有保存可验证的生成 commit。
- `ninja -t compdb` 输出、`build.ninja`、选中命令、规范化命令、目标源码和 profile manifest 的 SHA256 已全部记录到实验环境文档。
- `CUDA_HOME`、`CUDA_PATH`、`CPATH` 和 `CPLUS_INCLUDE_PATH` 未设置；宿主机 `LD_LIBRARY_PATH` 含 CUDA 13.2 路径。
- 首轮 `-nocudalib -fsyntax-only` 和 `strace` 证据仍有效，但正式前端必须净化子进程环境并把环境白名单绑定到缓存键。

### 10.3 计划调整

原计划在 Header profile 门禁后直接进入任务 5。审计后新增任务 4B“可复现解析证据”，先实现确定性 `ParseRecipe`、环境净化、输入哈希、窄范围 `parse` CLI 和来源状态。原因是 AST 降低一旦开始，其结果必须能追溯到唯一源码、唯一编译记录、唯一 profile 和唯一子进程环境；否则后续 `BUG`、`CLEAN_REJECT` 或 `UNKNOWN` 都无法可靠复现。

任务 4B 仍不构建 Paddle、不执行 NVCC、不访问 GPU、不增加算子范围，也不调用 Z3。完成后进入任务 5，第一小批只实现有类型边界 IR 与保守 AST 降低，所有相关未知节点统一进入 `Opaque`。

## 11. 阶段 4B：可复现解析证据

### 11.1 目标和非目标

本批目标是让每个 AST 结果都附带一份清楚的输入清单，并让同一条命令可以重复执行。非目标是扩大算子范围、实现 IR、调用 Z3 或验证计算精度。

### 11.2 实现内容

- 新增 `recipe.py`：记录源码、build、compdb、命令、profile、Clang 和环境哈希。
- 扩展 `compile_db.py`：保留 compdb 原始内容哈希和来源，并把主 checkout 的源码命令映射到当前 worktree。
- 扩展 `clang_ast.py`：只向 Clang 传递语言区域和临时目录变量；recipe 与实际命令、profile、入口或环境不一致时拒绝执行。
- 扩展 `cli.py`：新增 `parse` 子命令，输出 recipe、入口类型、AST 节点数、耗时、诊断和缓存状态。
- AST 缓存键加入 recipe 指纹和净化后的环境，避免输入变化后误用旧缓存。

### 11.3 测试过程

- `recipe.py` 首次红灯：模块不存在，测试收集失败。
- 环境净化首次红灯：前端没有独立子进程环境。
- recipe 缓存首次红灯：`parse()` 不接受 recipe。
- compdb 证据首次红灯：缺少带哈希读取和源码映射接口。
- CLI 首次红灯：帮助中没有 `parse`，命令被 argparse 拒绝。
- 执行前一致性首次红灯：缺少公开命令哈希和 recipe 环境核对。
- 最终完整测试：35 个测试通过。

测试覆盖缺少源码、profile manifest、`build.ninja` 和生成 include 目录时的明确失败，也覆盖九类 CUDA/编译器注入变量不进入 Clang 子进程。build commit 与源码 commit 相同时标记 `verified`；旧 build 没有 commit 证据时标记 `unverified`。

### 11.4 真实重放结果

- 最小 fixture：31 个 AST 节点、1 个显式转换、1 个调用，与阶段 4A 一致。
- `LoadKernel`：1107 个 AST 节点，入口类型与阶段 4A 一致。
- 最终 recipe 指纹：`aefcd712d1d758698e11ce41ac5e41c5fa4bc3bdfdf41a56f13f2c2dffd6478a`。
- Clang 实际环境只有 `LANG`、`LC_ALL` 和 `LC_CTYPE`。
- 第二次执行命中 AST 缓存，完整 CLI 耗时约 6.88 秒。
- `strace -f -e trace=%file`：没有访问 `/dev/nvidia*`，没有访问 `libcuda.so` 或 `libcudart.so`。
- worktree 中没有生成 `.o`、`.so` 或 `.a` 文件。

### 11.5 当前限制和下一步

当前 `provenance` 仍为 `unverified`，因为复用的旧 build 没有生成 commit 记录。这不影响小范围 IR 开发，但在全量扫描前必须使用同 commit 的 build 元数据或补充可信 sidecar。

一次 CLI 缓存命中仍需约 6.88 秒，主要时间用于重复校验 profile 包和读取 compdb。任务 5 先保持单入口、小 fixture 范围；未来批量扫描必须一次加载环境后分析多个入口，不能逐算子启动新进程。

下一批进入任务 5：先定义强类型边界 IR，再把已支持的 AST 节点保守降低到 IR。看不懂但可能影响边界判断的节点必须生成 `Opaque`，通俗地说就是“工具明确承认这里暂时无法判断”，不能当作安全路径忽略。

## 12. 任务 5：边界 IR 与保守 AST 降低

### 12.1 本批目标

本批只把 Clang AST 翻译成一套更小、更容易分析的边界 IR，不调用 Z3，也不判断算子是否存在 bug。IR 保留 Tensor 的 `numel()` 和维度读取、整数位宽、显式与隐式转换、条件分支、提前返回、普通调用和 CUDA launch 配置。

通俗地说，Clang AST 像一张非常详细的源码结构图，其中混有大量编译器自动补出的包装节点。边界 IR 只保留后续判断 0-size 和 int32 溢出需要的信息，但任何可能影响结果且暂时看不懂的结构都必须留下明确痕迹。

### 12.2 红灯记录

- 首次增加模板未解析调用测试后，调用名称被降低成 `<unknown>`，证明原实现会丢失 `UnresolvedLookupExpr` 的稳定名称。
- 首次增加跳过原因测试后，`UnresolvedLookupExpr` 出现在无原因的跳过列表，模板类型说明也没有可读解释。
- 首次增加逐节点记账测试后，结果没有逐类节点计数，也无法确认每个 AST 节点是否恰好进入一个类别。
- 修正 fixture 名称后重新运行，原有 3 个 lowering 测试通过，新增 3 个测试按预期失败。修正原因是 Clang 的 `ast-dump-filter` 使用子串匹配，两个入口名相互包含时会输出两个 JSON 对象；这属于测试输入问题，不是 lowering 行为。

### 12.3 实现规则

- `Call(resolved=True)` 表示 Clang 已确定调用目标；`Call(resolved=False)` 表示名称已知，但模板阶段尚未选定具体重载。
- `Opaque` 的通俗含义是“工具知道这里可能重要，但目前不会分析”。它不能被当成安全，也不能从路径中静默删除。
- 有意跳过的通俗含义是“这是类型说明，不会在运行时执行，因此只记录、不生成 IR”。当前只允许 `TemplateArgument` 和 `TemplateTypeParmType` 使用该规则。
- 每个 AST 节点按对象逐个记账，而不是只按节点种类做集合统计。这样，同一种 `CompoundStmt` 在已支持分支中可以是“已降低”，在不支持循环中可以同时属于 `Opaque`，两者不会互相抵消。
- 结果同时输出已降低、`Opaque`、有意跳过和未记账四类逐节点计数。进入下一阶段的硬门禁是未记账计数为 0。
- `int64_t -> int32` 的显式和隐式转换都保留；CUDA grid 中的 `int -> unsigned int` 转换也保留。

### 12.4 Fixture 结果

- fixture 覆盖 `numel()`、维度读取、零元素提前返回、64 位整数运算、32 位窄化、CUDA grid 转换、launch 参数和不支持的循环。
- 循环被降低为 `Opaque(reason='暂不支持循环')`；循环体中的 `CompoundStmt` 和 `BreakStmt` 也逐节点归入同一个未知子树。
- 模板 fixture 中 `DependentBoundaryCall<T>` 被保留为名称 `DependentBoundaryCall`、`resolved=False` 的普通调用。
- 模板参数节点带中文原因进入有意跳过，不生成运行时 IR。
- IR/lowering 相关测试最终为 9 个通过。

### 12.5 真实 `LoadKernel` 结果

本次继续使用 `phi-common-v1`、既有只读 build 元数据和 `-fsyntax-only -nocudalib --cuda-host-only`。入口函数子树共有 543 个 AST 节点、41 种 AST kind，精确分类结果如下：

| 类别 | 节点数 | 通俗解释 |
|---|---:|---|
| 已降低 | 50 | 已翻译成边界 IR 或已识别为透明包装 |
| `Opaque` 子树 | 491 | 已明确保留，但本阶段不分析内部含义 |
| 有意跳过 | 2 | 纯模板类型说明，不在运行时执行 |
| 未记账 | 0 | 不允许存在的无解释缺口 |

生成的函数体包含 3 个赋值、2 个二元运算、4 个调用、6 个转换、3 个表达式语句、2 个条件分支和 7 个 `Opaque`。全部 7 个 `Opaque` 都有源码行列信息。

7 个未知结构的原因是：3 个 `DoStmt` 暂不支持、2 个 `UnaryOperator` 暂不支持、1 个 `CXXConstructExpr` 暂不支持、1 个 `ConditionalOperator` 暂不支持。3 个模板阶段未选定重载的调用保留稳定名称，其中 2 个为 `DeserializeFromStream`，1 个为 `CastKernel`；它们都标记为 `resolved=False`，后续不得直接套用已解析函数契约。

### 12.6 验证与结论

- `python -m pytest -q test/tools/phi_boundary_analyzer`：45 个测试通过。
- `python -m ruff check tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer`：通过。
- `python -m ruff format --check tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer`：19 个文件通过。
- 本批没有调用 Z3，没有构建或链接 Paddle，没有执行 NVCC，没有运行 GPU Kernel。

任务 5 第一小批结论为 `GO(boundary-ir)`。下一阶段开始任务 6 的最小抽象域：只处理 fixture 已覆盖的整数、Tensor 元数据、条件和提前返回。遇到 `Opaque` 或 `resolved=False` 调用时输出 `UNKNOWN`，不猜测其结果。真实算子范围暂不扩大到 activation、pool 或 conv。

## 13. 任务 6：最小抽象域与符号路径执行

### 13.1 本批目标

本批把任务 5 生成的边界 IR 放进 Python 中解释，但不执行原始 C++ 或 CUDA。Tensor 的 `numel` 和维度用 Z3 数学整数表示，C++ 的 `int32`、`int64` 和无符号整数用固定宽度位向量表示。Z3 只回答“这组路径条件是否可能同时成立”，不计算神经网络结果，也不模拟 GPU。

本批不判断 launch 是否违规，不输出 `BUG`、`CLEAN_REJECT` 或 `SUPPORTED_STATIC`。这些属于任务 7。

### 13.2 红灯与实现顺序

- 第一个红灯在测试收集阶段出现：`domains.py` 不存在。随后实现机器整数回绕、`TensorState`、`BoundarySeed` 和最小 `PathState`，3 个测试转绿。
- 第二个红灯在测试收集阶段出现：`executor.py` 不存在。随后实现赋值、整数算术、比较、转换、分支、提前返回和 launch 记录。
- 第一次执行器绿灯尝试暴露两个模块导入错误，修正后 9 个值域/执行器测试通过。
- 稳定 JSON 数据测试先因 `ExecutionResult.to_dict()` 不存在而失败；增加 schema 版本 1 的确定性字典后，执行器测试最终为 10 个通过。

### 13.3 值域规则

- Tensor 元数据使用 Z3 `Int`。这是数学整数，不会自行回绕。
- 机器整数使用 Z3 `BitVec`。例如 `INT32_MAX + 1` 转有符号 `int32` 后得到 `-2147483648`；`-1` 转 `uint32` 后得到 `4294967295`。
- Tensor 元数据转机器整数时使用 `Int2BV`，明确保留位宽截断。
- `BoundarySeed` 当前只提供两个代表值：`zero-size` 把 `numel` 和第一维固定为 0；`int32-overflow` 把二者固定为 `2147483648`。
- 当前多 Tensor seed 会把所有 Tensor 同时设为同一种边界状态。它适合证明执行骨架，不代表已经覆盖多输入组合；任务 8 前必须增加按输入组合生成 seed 的策略。

### 13.4 路径执行规则

- `if` 的真分支加入条件，假分支加入条件的否定，然后分别交给 Z3。
- Z3 判定为不可满足的分支直接剪枝；可满足分支才继续执行。
- 提前返回会终止当前路径，后续 launch 和语句不再访问。
- launch 只记录 kernel 名称、grid、block、shared memory、stream 和参数表达式；本批不判断这些值是否合法。
- `Opaque` 和 `Call(resolved=False)` 立即给当前路径增加中文 `UNKNOWN` 原因。
- 普通调用只有在未来提供被调函数 IR 和内联策略后才能继续；当前内联预算默认为 0。

默认预算为 32 条路径、128 次求解器检查、单次求解 1000 毫秒、1000 个执行步骤和 0 层函数内联。路径、求解器或内联预算耗尽都会记录原因，不把未探索部分当成安全。

### 13.5 Fixture 实验结果

对 `BoundaryKernel` 同时输入两个 seed，得到以下结果：

| 项目 | 结果 |
|---|---:|
| 最终路径 | 2 |
| 检查的分支方向 | 6 |
| 不可满足并剪枝 | 3 |
| 求解器检查 | 6 |
| 预算不完整原因 | 0 |

`zero-size` 路径命中 `count == 0` 后提前返回，没有触达 launch，也没有 `UNKNOWN`。

`int32-overflow` 路径把 `numel` 和第一维固定为 `2147483648`，经过整数运算与 grid 转换后触达 `DeviceKernel`。该代表值对应的 launch grid 为 `(8388608, 1, 1)`、block 为 `(256, 1, 1)`。随后路径遇到 fixture 中暂不支持的 `while`，记录 `WhileStmt: 暂不支持循环`，因此不能被任务 7 直接判定为安全。

### 13.6 当前结论与下一步

- 分析器完整测试为 55 个通过，其中任务 6 测试为 10 个。
- 运行依赖已固定为 `z3-solver==4.15.4.0`。
- 本批只运行 Python、Clang 纯语法 fixture 和 Z3；没有构建 Paddle，没有执行 NVCC，没有链接 CUDA，也没有运行 GPU Kernel。

任务 6 第一小批结论为 `GO(symbolic-executor)`。下一阶段进入任务 7：为零 grid、int32 窄化、提前拒绝和未知调用定义 CUDA 边界契约，再按照固定优先级输出四级分类。真实 PHI 算子范围仍不扩大，先在小 fixture 上证明分类不会把 `UNKNOWN` 错判为安全。

## 14. 任务 7：CUDA 契约与四级分类

### 14.1 提交钩子阻塞与修复

开始任务 7 前，用户已暂存任务 1 至任务 6 的修改，但提交钩子失败。完整运行仓库 `pre-commit` 后确认失败与 Ruff 无关：

- `typos` 把 Clang 官方 AST 名称 `TemplateTypeParmType` 和 `ParmVarDecl` 中的 `Parm` 误判为拼写错误。
- `cpplint` 拒绝 CUDA fixture 中模拟 `dim3` 的隐式单参数构造，并拒绝 `long long`。
- copyright 钩子给旧 fixture 增加固定头部后，3 个测试仍硬编码旧源码行号，完整回归因此失败。

修复方式如下：

- 在仓库 `_typos.toml` 中把 `Parm` 登记为 Clang 术语。
- fixture 改用 `<cstdint>` 和 `int64_t`；`dim3` 构造只添加精确的 `NOLINT(runtime/explicit)`，不改变 CUDA launch 所需的隐式转换。
- AST 和注册扫描测试从 fixture 文本定位期望行号，不再依赖版权头长度。

修复后 `typos`、`clang-format`、`cpplint` 以及相关 lowering/executor 测试通过。

### 14.2 本批目标

本批第一次把“路径能到达 launch”转换为四级结果，但仍不运行 CUDA。契约层给已建模危险点生成违规谓词，Z3 判断违规是否在当前路径约束下可满足；分类层只消费契约结果和路径完整性。

固定优先级为：

```text
可满足违规 -> BUG
相关未知或预算耗尽 -> UNKNOWN
所有边界路径在危险点前返回 -> CLEAN_REJECT
所有可达危险点通过当前契约 -> SUPPORTED_STATIC
没有可行路径 -> UNKNOWN
```

### 14.3 当前契约

第一小批只实现三个稳定契约 ID：

| 契约 ID | 当前含义 |
|---|---|
| `cuda-launch.grid-positive` | grid 的 x、y、z 都不能为 0 |
| `cuda-launch.block-positive` | block 的 x、y、z 都不能为 0 |
| `machine-int.narrowing-preserves-value` | 与路径条件或 launch 有依赖的窄化必须保留原整数值 |

执行器为每次宽整数转窄整数保存源表达式、结果表达式、位宽、signedness 和源码位置。契约层只检查窄化结果出现在路径约束或 launch 参数表达式中的转换。未流入这些位置的无关转换不会单独产生 `BUG`。

### 14.4 Fixture 分类矩阵

| Fixture | Seed | 结果 | 检查点 | 关键证据 |
|---|---|---|---:|---|
| `ZeroGridCase` | `zero-size` | `BUG` | 6 | `grid[0] = 0` |
| `RejectLargeCase` | `int32-overflow` | `CLEAN_REJECT` | 0 | 大 Tensor 在 launch 前返回 |
| `NarrowIntCase` | `int32-overflow` | `BUG` | 7 | `2147483648 -> -2147483648` |
| `IrrelevantNarrowCase` | `int32-overflow` | `SUPPORTED_STATIC` | 6 | 窄化结果不影响路径或 launch |
| `OpaqueCallCase` | `int32-overflow` | `UNKNOWN` | 0 | `ThirdPartyBoundaryCall` 无可用函数体 |
| `LegalLaunchCase` | `int32-overflow` | `SUPPORTED_STATIC` | 6 | 当前 launch 正值契约全部通过 |

分类优先级另有组合测试：把零 grid 的 `BUG` 路径和第三方调用的 `UNKNOWN` 路径合并后，整体结果保持 `BUG`。空路径结果为 `UNKNOWN`，原因是“没有可行边界路径”。

### 14.5 输出与限制

`ClassificationReport.to_dict()` 输出 schema 版本 1，包含四级结果、契约 ID、seed、中文信息、源码位置、反例和值得保留的未知原因。窄化反例会按 C++ signedness 显示，因此 32 位位模式 `0x80000000` 输出为 `-2147483648`，不会误显示为无符号值。

当前尚未建模：

- 设备型号相关的最大 grid、block 和每 block 最大线程数。
- shared memory 上限、stream 合法性和 Kernel 指针参数。
- CUDA Runtime、cuDNN、cuBLAS 等第三方 API 参数契约。
- device Kernel 内部索引、内存访问和 grid-stride loop。
- 普通 helper 的函数体查找与受预算内联。

因此本批 `SUPPORTED_STATIC` 只能解释为“通过第一小批契约”，不能解释为完整 CUDA 安全。

### 14.6 验证与下一步

- 任务 7 分类测试为 9 个通过。
- 分析器完整测试为 64 个通过。
- 本批只运行 Clang 纯语法解析、Python 和 Z3，没有构建 Paddle、执行 NVCC、链接 CUDA 或运行 GPU Kernel。

任务 7 第一小批结论为 `GO(cuda-contract-classifier)`。下一阶段进入任务 8，但仍分小步：先选择 `gpu_launch_config.h` 和一个元素级源码，验证真实入口的契约覆盖缺口；只有未知原因可解释、不会误报通过时，再扩展 reduce、gather、pool 和 GPUDNN。任务 8 尚未开始，不把 fixture 结果宣称为真实 PHI 全量结论。

## 15. 下一阶段工作说明：任务 8

任务 8 的目标是做真实 PHI 的小范围可行性矩阵，而不是立即追求全量覆盖。第一步固定两个输入：`paddle/phi/backends/gpu/gpu_launch_config.h` 和一个元素级 GPU Kernel（优先 `activation_kernel.cu`）。对每个入口依次执行“读取 recipe -> 解析 AST -> 降低 IR -> 符号执行 -> 契约分类”，并记录每一步的覆盖数、耗时和 `UNKNOWN` 原因。

第一步的退出门禁：

1. 真实入口能够映射到注册清单，映射失败必须有诊断。
2. 解析、降低或契约缺口不得静默跳过，相关路径只能是 `UNKNOWN`。
3. 人为删除 guard 或引入窄化的变异 fixture 仍能分别得到 `BUG` 和 `CLEAN_REJECT` 的差异。
4. 全过程仍不构建、链接或运行 Paddle；若确需增量构建，必须先记录不可替代的原因、命令和产物。

## 16. 2026-08-03 环境复核与门禁状态

本次文档更新后重新执行测试时，系统中已不存在 `/usr/bin/clang++-20` 和 `/usr/bin/clang-20`，也没有发现其他 `clang++` 或 `clang` 路径。结果为 36 个测试通过、28 个测试因 `FileNotFoundError` 无法启动 Clang 而失败；失败集中在 AST、降低、执行器和分类测试，错误发生在测试初始化阶段，不是断言行为变化。

因此当前门禁状态是：

- Python 代码和不依赖 Clang 的测试仍可继续检查；
- 真实解析、IR 降低和分类回归暂时标记为 `BLOCKED(environment-missing-clang20)`；
- 不把本次 28 项失败归因于 Paddle 或分析器逻辑，也不在没有固定 profile 的情况下改用系统其他编译器；
- 恢复任务 8 前，必须按实验环境文档重新安装或挂载 Clang 20.1.2，并记录版本输出和 profile 指纹。
- 本次可执行的局部复核：`python -m compileall -q ...` 通过，模型、CLI、清单、编译命令和 recipe 测试共 23 个通过；当前 Python 环境没有 `ruff` 模块，无法重新运行 Ruff，只保留此前已通过的 Ruff 结果作为历史证据。

## 17. 独立仓库迁移记录（2026-08-03）

为避免 Paddle 主仓库分支中的暂存和提交钩子影响分析器迭代，已新建并重命名独立 Git 仓库：

```text
/root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/PaddlePhiAnalyzer
```

迁移内容包括分析器源码、15 个测试和 fixture、4 份中文设计/环境文档，以及独立的 `README.md`、`pyproject.toml`、`requirements-dev.txt` 和 `.gitignore`。没有复制 Paddle 源码、build 目录、CUDA profile、AST 缓存或任何编译产物；这些仍是外部只读输入或独立 sidecar。

新仓库使用 `main` 初始分支，尚未创建提交。仓库最终名称为 `PaddlePhiAnalyzer`，不再使用旧的短横线命名。迁移后的局部验证为：`compileall` 通过，模型/CLI/清单/编译命令/recipe 测试 23 个通过；完整测试 36 个通过、28 个因 `/usr/bin/clang++-20` 缺失而阻塞。原 Paddle worktree 保留原状，作为迁移前历史快照，不再作为新功能的提交目标。

## 18. 初始提交基线（2026-08-04）

本次以独立仓库内容建立首个 Git 基线。初始提交包含分析器源码、测试 fixture、总体设计、阶段计划、实验环境说明和开发台账，不包含外部 Paddle 源码、build 元数据、CUDA Header profile、AST 缓存或分析报告。

新鲜验证结果：

- Python 3.12.13；`python -m compileall -q tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer` 通过。
- 完整 pytest 为 36 个通过、28 个失败；28 个失败均在测试初始化时因 `/usr/bin/clang++-20` 缺失触发 `FileNotFoundError`，门禁仍为 `BLOCKED(environment-missing-clang20)`。
- Ruff 0.16.1 可运行；独立 `pyproject.toml` 已补齐迁移前使用的单引号格式规则，并修正当前版本新增发现的等价 lint 问题。
- 外部 Paddle 源码/build 和 CUDA 12.8 Header profile 路径存在，但本次未沿用旧实验结论；profile 因 Clang 缺失无法执行，build 来源与输入指纹也需要在任务 8 前重新校验。
- 仓库中未发现 `.o`、`.so`、`.a`、`.ptx` 或 `.cubin` 产物。

初始提交后的执行顺序保持不变：先在当前镜像安装固定 Clang、重新校验 profile 和外部输入，并取得 64 项完整回归；再实施任务 8 的 `gpu_launch_config.h` 与元素级 Kernel 小矩阵。通过门禁后扩展 reduce、gather、pool 和 GPUDNN，最后形成阶段 0 决策报告。阶段 0 通过后，后续阶段才进入完整注册清单、Host 边界、第三方 API 契约、device 索引和 CI 治理。
