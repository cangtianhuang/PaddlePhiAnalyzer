# PaddlePhiAnalyzer

这是一个独立的、只读的 Paddle PHI 分析器仓库。当前首个能力模块聚焦 GPU/GPUDNN 算子在 0-size Tensor、大 Tensor 和整数窄化场景下的明显边界问题，后续可扩展到更多 PHI 静态分析能力。

## 工具边界

- 读取外部 Paddle 源码、YAML、注册信息和既有编译元数据。
- 使用固定版本 Clang 生成 JSON AST，不生成目标文件。
- 在 Python 中执行边界 IR 降低、Z3 符号路径探索和 CUDA 契约分类。
- 不修改 Paddle 源码，不插桩，不链接或构建 Paddle，不初始化 CUDA，不运行 GPU Kernel。
- 不验证数值精度和算法正确性，只检查边界路径、提前拒绝和明显 CUDA 参数错误。

分析器生成的 AST 缓存、recipe、manifest、契约和报告是本仓库之外的 sidecar，不会改变 Paddle 的构建输入。

## 当前状态

- 阶段 0 的任务 1 至 7 已完成：注册清单、编译命令规范化、可复现 Clang AST、边界 IR、Z3 符号执行和 CUDA 契约分类已形成最小闭环。
- fixture 已覆盖 `BUG`、`UNKNOWN`、`CLEAN_REJECT` 和 `SUPPORTED_STATIC` 四级结果；这只是当前静态模型内的结论，不代表完整 CUDA 安全证明。
- 任务 8 的真实 PHI 小范围矩阵尚未开始。当前镜像保留了 CUDA 12.8 Header profile，但缺少固定版本 Clang 20.1.2，依赖 Clang 的回归和真实源码分析暂时阻塞。

## 后续阶段

1. 在当前镜像安装 Clang 20.1.2，重新校验现存 CUDA 12.8 Header profile，并复验 64 项完整测试和解析输入指纹。
2. 以 `gpu_launch_config.h` 和 `activation_kernel.cu` 为首批真实输入，贯通注册映射、AST、IR、符号执行和契约分类，并完整记录 `UNKNOWN` 原因。
3. 门禁通过后扩展到 reduce、gather、pool 和 GPUDNN，形成阶段 0 可行性矩阵与 `GO`、`CONDITIONAL_GO` 或 `NO_GO` 决策。
4. 经阶段 0 决策后，再规划完整清单、Host 边界分析、第三方库契约、device 索引和 CI 治理。

## 目录

- `tools/phi_boundary_analyzer/`：分析器实现。
- `test/tools/phi_boundary_analyzer/`：单元测试和 CUDA 语法 fixture。
- `docs/phi_boundary_analyzer/`：中文开发台账和实验环境。
- `docs/superpowers/specs/`：总体设计。
- `docs/superpowers/plans/`：阶段计划。

## 开发环境

Python 3.10 或更高版本、`pytest`、`z3-solver`、固定版本 Clang 20.1.2 和匹配的 CUDA 12.8 Header profile。完整安装、profile manifest 和外部 Paddle 输入要求见 `docs/phi_boundary_analyzer/experimental-environment.md`。

## 测试

在仓库根目录运行：

```bash
python -m pytest -q test/tools/phi_boundary_analyzer
```

详细任务进度、验证证据和环境门禁见 `docs/phi_boundary_analyzer/development-log.md`。
