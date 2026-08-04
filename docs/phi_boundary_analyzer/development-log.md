# PaddlePhiAnalyzer 当前状态

**更新时间：** 2026-08-04

**当前目标：** `load / GPU / float / phi::LoadKernel`

## 1. 工作方式

一次只分析一个固定 Paddle commit 中的一个 Kernel 版本。完成当前目标并形成报告后，再人工选择下一个目标，不自动进行全量扫描。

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

检查命令：

```bash
python -m tools.phi_boundary_analyzer.cli target-check \
  --source-lock configs/paddle-source.lock.json \
  --target configs/analysis-target.json \
  --project-root .
```

## 4. 已有分析能力

- 读取 Kernel 注册并生成稳定编号。
- 从真实编译命令恢复头文件路径和宏定义。
- 使用固定 Clang 和 CUDA 12.8 头文件读取源码，不生成目标文件。
- 保留 Tensor 元素数量、整数类型转换、条件、返回和 GPU 启动信息。
- 使用约束求解器检查空 Tensor、大 Tensor 和整数变小路径。
- 检查 grid/block 为 0 和相关整数变小问题。
- 无法理解的相关源码会得到“无法判断”，不会被当作通过。

## 5. 当前环境

- Ubuntu 24.04.4，Python 3.12.13。
- Clang 20.1.2。
- 系统 CUDA 仍为 13.2，未修改驱动和 CUDA 软链接。
- 分析专用 CUDA 12.8 头文件校验通过。
- 分析器 71 项测试通过，Ruff 和 Python 语法检查通过。
- 真实 `target-check` 返回 `ready`，稳定编号为
  `load/GPU/ALL_LAYOUT/float/paddle/phi/kernels/gpu/load_kernel.cu:17`。

## 6. 当前缺口

1. 项目内 clone 还没有同 commit 的编译信息和生成文件。
2. 公共函数跟进范围目前有限。
3. 多输入 Tensor 的边界组合还不完整。
4. 设备最大线程数、共享内存和第三方接口规则还不完整。
5. 部分 Paddle GPU 源码只在 NVCC 条件下出现；简单伪造 `__NVCC__` 已验证不可行。

这些缺口都必须在报告中显示为“无法判断”，不能降低为通过。

## 7. 下一步

只为当前 `LoadKernel`：

1. 准备同 commit 的编译信息和必要生成文件。
2. 读取入口及其边界相关公共函数。
3. 根据真实参数生成空 Tensor 和大 Tensor 条件。
4. 检查每条可能路径并记录第一个危险操作或提前返回位置。
5. 生成一份人工可读、可以重复执行的报告。

`LoadKernel` 完成前不启动其他 Kernel。
