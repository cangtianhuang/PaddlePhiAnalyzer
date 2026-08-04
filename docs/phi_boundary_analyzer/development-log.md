# PaddlePhiAnalyzer 开发状态

**更新时间：** 2026-08-04

**当前阶段：** 阶段 0，任务 1-7 已完成，任务 8 进行中

## 1. 项目目标与边界

本项目以外部只读方式分析 Paddle PHI `GPU` 和 `GPUDNN` Kernel，聚焦 0-size Tensor、大 Tensor、整数窄化和明显 CUDA 参数错误。

- 读取 Paddle 源码、注册信息、YAML 和既有编译元数据。
- 使用固定 Clang 生成 JSON AST，只执行 `-fsyntax-only`。
- 在 Python 中降低边界 IR、执行 Z3 符号路径并检查契约。
- 不修改、构建或链接 Paddle，不运行 NVCC 或 GPU Kernel。
- 不验证数值精度、算法正确性或完整 device 内存安全。
- 无法解析、建模或完整探索的相关路径必须输出 `UNKNOWN`。

四级结果含义：

| 结果 | 含义 |
|---|---|
| `BUG` | 存在可满足的已建模契约违规路径 |
| `UNKNOWN` | 解析、建模、契约或路径探索不完整 |
| `CLEAN_REJECT` | 边界输入在危险点前全部返回或拒绝 |
| `SUPPORTED_STATIC` | 当前模型覆盖的可达危险点全部通过契约 |

`SUPPORTED_STATIC` 只对当前模型负责，不是完整 CUDA 安全证明。

## 2. 当前进度

| 任务 | 状态 | 已交付能力 |
|---|---|---|
| 1. 模型与 CLI | 完成 | 稳定清单 ID、四级结果、`inventory`/`parse` CLI |
| 2. 注册清单 | 完成 | 直接注册扫描、确定性 JSON、显式宏诊断 |
| 3. 编译命令 | 完成 | compdb 读取、NVCC 到 Clang 纯语法命令规范化 |
| 4A. AST/profile | 完成 | Clang JSON AST、过滤、缓存、CUDA 12.8 Header profile |
| 4B. 解析证据 | 完成 | recipe、输入哈希、环境净化、来源状态 |
| 5. 边界 IR | 完成 | 类型、转换、分支、返回、调用、launch 和 `Opaque` |
| 6. 符号执行 | 完成 | Z3 整数/位向量、路径剪枝、预算和确定性结果 |
| 7. 契约分类 | 完成 | 零 grid/block、相关窄化和四级分类 |
| 8. 真实 PHI 矩阵 | 进行中 | 已开始来源、注册和入口可行性调查 |

## 3. 当前实现结论

### 3.1 AST 与证据

- 解析子进程只保留 locale 环境变量，清除 CUDA/编译器注入变量。
- recipe 绑定源码、build、compdb、规范化命令、profile、Clang 和环境哈希。
- 缓存键包含 recipe 指纹，输入漂移后不会复用旧 AST。
- AST 节点按“已降低、`Opaque`、有意跳过、未记账”分类；未记账必须为 0。

### 3.2 符号执行

- Tensor 元数据使用 Z3 `Int`，C++ 机器整数使用固定宽度 `BitVec`。
- `Int2BV` 显式保留整数窄化与回绕。
- 当前 seed 覆盖 `zero-size` 和 `int32-overflow`。
- 遇到 `Opaque`、未解析调用、无函数体 helper 或预算耗尽时记录 `UNKNOWN`。

### 3.3 当前契约

| 契约 ID | 检查内容 |
|---|---|
| `cuda-launch.grid-positive` | grid 三个维度均非 0 |
| `cuda-launch.block-positive` | block 三个维度均非 0 |
| `machine-int.narrowing-preserves-value` | 与路径或 launch 相关的窄化不丢失原值 |

Fixture 已覆盖四级结果，并验证 `BUG` 优先于其他路径的 `UNKNOWN`。

## 4. 当前镜像验证

2026-08-04 的新鲜结果：

- Ubuntu 24.04.4，Python 3.12.13，Z3 4.15.4.0。
- Clang 20.1.2 已从 Ubuntu 仓库安装。
- `/usr/local/cuda` 仍指向 CUDA 13.2；安装未修改 NVIDIA/CUDA 包。
- CUDA 12.8 profile 指纹：`a0e624bbeaa12c26cd43e8fd22f8787dc462caf727faa0183e6738eaa2c8d764`。
- `python -m pytest -q test/tools/phi_boundary_analyzer`：66 个测试通过。
- Ruff 0.16.1 检查和格式检查通过；`compileall` 通过。
- 仓库内没有 `.o`、`.so`、`.a`、`.ptx` 或 `.cubin` 产物。

真实 `LoadKernel` 只读重放结果：

- Paddle HEAD：`a8cdc3879da86b323f3b80e831e1986705164d40`。
- AST 节点：1107；参数诊断：0。
- build commit：`3058009c2d403d1bf3af3e49219de947699e6d68`，由 Paddle 生成的 `version.txt` 恢复。
- recipe 指纹：`1210e3f8c2a5ac6961938683e6d52d9c799c80e91a9310338c5864cfb7bd87d3`。
- provenance：`unverified`，因为 build commit 与当前源码 commit 不一致。

## 5. 已知缺口

1. 多 Tensor seed 当前会把所有输入设为同一边界值，任务 8 前需要组合生成策略。
2. 普通 helper 尚无函数体查找和受预算内联，真实路径可能较多地落入 `UNKNOWN`。
3. 尚未建模设备相关最大 grid/block、每 block 线程数、shared memory、stream 和指针参数。
4. 尚未建模 CUDA Runtime、cuDNN、cuBLAS 等第三方 API 契约。
5. 尚未分析 device Kernel 内部索引、grid-stride loop 和内存访问。
6. 注册扫描当前以直接注册为主，多层宏生成仍需保守诊断。
7. 当前 build commit 已知但与源码 HEAD 不一致；正式矩阵需要对齐源码/build。
8. Clang CUDA 模式不定义 `__NVCC__`，而部分 Paddle GPU 实现以 `__NVCC__` 为条件；不能未经验证直接注入该宏。

## 6. 下一步：任务 8

2026-08-04 已完成第一轮调查：

- `activation_kernel.cu` 识别 103 个直接注册变体，并对两组宏生成注册输出 2 条显式诊断。
- build 生成物记录 commit `3058009c...`，当前源码为 `a8cdc387...`；三个首批目标文件本身未变化，但传递 Header 和生成文件尚未证明一致。
- `activation_kernel.cu` 的 CUDA functor/elementwise 声明受 `__NVCC__` 条件保护；Clang CUDA 模式只定义 `__CUDACC__`/`__CUDA__`，当前结果为 `UNKNOWN(clang-nvcc-preprocessor-guard)`。
- 临时注入 `-D__NVCC__=1` 会使 CCCL 出现模板错误，并使 Eigen 拒绝缺失的 NVCC 版本宏；该方案已排除，不进入正式命令。
- 源码/build commit 不一致是独立的 provenance 门禁，因此当前调查结果不进入正式矩阵。

第一批固定输入：

- `paddle/phi/backends/gpu/gpu_launch_config.h`
- 一个元素级 GPU Kernel，优先 `activation_kernel.cu`

执行顺序：

1. 将源码 checkout 对齐到 build commit，或在当前 commit 重新生成编译元数据。
2. 将注册清单映射到真实入口，失败必须输出诊断。
3. 贯通 recipe、AST、IR、符号执行和契约分类。
4. 统计解析覆盖、IR 节点覆盖、耗时和全部 `UNKNOWN` 原因。
5. 用删除 guard、引入窄化的变异 fixture 验证 `CLEAN_REJECT` 与 `BUG` 差异。

首批门禁通过后，再扩展 reduce、gather、pool 和 GPUDNN。阶段 0 最终输出 `GO`、`CONDITIONAL_GO` 或 `NO_GO` 决策报告。

## 7. 后续阶段

只有阶段 0 为 `GO` 或人工接受的 `CONDITIONAL_GO` 才继续：

1. 完整 PHI GPU/GPUDNN 注册清单和 Host 边界分析。
2. CUDA Runtime、cuDNN、cuBLAS 等第三方库契约。
3. device 端索引与内存访问分析。
4. PR 增量扫描、定期全量扫描和 CI 治理。
