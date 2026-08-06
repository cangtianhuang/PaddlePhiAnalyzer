# PaddlePhiAnalyzer 实验环境

**更新时间：** 2026-08-06

**状态：** 当前镜像可用；Paddle 源码和单 Kernel 目标已固定

## 1. 当前镜像

| 组件 | 当前值 |
|---|---|
| 操作系统 | Ubuntu 24.04.4 LTS，x86_64 |
| Python | 3.12.13 |
| pytest | 9.1.1 |
| Ruff | 0.16.1 |
| z3-solver | 4.15.4.0 |
| Ninja | 1.13.0 Kitware jobserver 版本 |
| Clang | Ubuntu Clang 20.1.2 |
| 系统 CUDA | `/usr/local/cuda -> /usr/local/cuda-13.2` |
| NVCC | CUDA 13.2 |

Clang 20.1.2 已从 Ubuntu 官方软件包安装。安装没有新增、删除或升级 NVIDIA/CUDA 包；`/usr/local/cuda` 仍指向 CUDA 13.2。

不要修改 CUDA driver、`/usr/local/cuda`、全局 `PATH`、`CUDA_HOME` 或 `LD_LIBRARY_PATH` 来适配分析器。

## 2. 固定安装入口

环境脚本固定当前镜像所需的系统工具和 Python 依赖：

```bash
scripts/bootstrap-analysis-environment.sh --check
scripts/bootstrap-analysis-environment.sh --install
```

默认 `--check` 不安装软件。`--install` 固定安装：

```text
clang-20: 1:20.1.2-0ubuntu1~24.04.3
protobuf-compiler: 3.21.12-8.2ubuntu0.3
Python: /usr/local/bin/python 3.12.13
pytest: 9.1.1
Ruff: 0.16.1
z3-solver: 4.15.4.0
jsonschema: 4.26.0
```

Python 包安装在项目 `.venv`，不修改系统 Python。APT 安装前先模拟完整事务；只要出现 NVIDIA 或 CUDA 包变化，脚本就停止。安装前后还会比较 `/usr/local/cuda` 和驱动版本，并加载固定 Header profile 进行最终检查。

## 3. 固定 Paddle 源码

项目内独立 clone：

```text
.workspace/paddle/
```

版本锁 `configs/paddle-source.lock.json` 当前记录：

```text
仓库: https://github.com/PaddlePaddle/Paddle.git
分支: develop
commit: 7b50774466bd4325e3e3bb77484c28fa898902ed
clone: shallow
```

该 clone 只作为分析输入，不在其中修改 Paddle 源码。`develop` 后续有新提交也不会自动拉取；需要升级时，必须先建立新 clone 或显式切换版本，再同时更新版本锁和目标配置。

Paddle 当前记录 32 个第三方子模块，它们尚未初始化。后续只获取 `LoadKernel` 实际需要的子模块，不执行一次性全部初始化。

在新的项目副本中重建相同 clone 时，直接获取版本锁中的完整 commit，不按当时的 `develop` 最新位置推断：

```bash
git init --initial-branch=develop .workspace/paddle
git -C .workspace/paddle remote add origin \
  https://github.com/PaddlePaddle/Paddle.git
git -C .workspace/paddle fetch --depth 1 --filter=blob:none origin \
  7b50774466bd4325e3e3bb77484c28fa898902ed
git -C .workspace/paddle checkout -B develop FETCH_HEAD
```

外部 Agent 检查固定源码和目标时，先发现或创建运行，再使用返回的 `run_id`：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-list --project-root .
plugins/paddle-phi-analyzer/scripts/phi-tool run-create \
  --source-lock configs/paddle-source.lock.json \
  --target configs/analysis-target.json \
  --project-root .
plugins/paddle-phi-analyzer/scripts/phi-tool run-target-check \
  --run-id <run-id> \
  --project-root .
```

已有相同配置运行时跳过 `run-create`，使用 `run-status` 恢复。检查通过表示：仓库地址、分支、commit、clone 类型和工作树状态符合版本锁，并且目标注册唯一对应指定入口。它不表示 Kernel 已完成边界分析。

## 4. 当前单 Kernel 目标

```text
目标编号: load-gpu-float
注册: load / GPU / ALL_LAYOUT / float
入口: phi::LoadKernel
源码: paddle/phi/kernels/gpu/load_kernel.cu:17
Paddle commit: 7b50774466bd4325e3e3bb77484c28fa898902ed
```

本轮只为该目标读取依赖、准备编译信息并生成报告。旧外部 Paddle checkout、旧 build 和其他 Kernel 的实验结果都不是本轮输入。

## 5. CUDA 12.8 头文件环境

分析器不使用系统 CUDA 13.2 头文件读取 PHI，而是显式使用独立的 CUDA 12.8 头文件环境：

```text
/root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/
  phi-boundary-profiles/
    clang20.1.2-cuda12.8.2-ubuntu24.04-x86_64-paddle-7b507744-v1/
```

环境标识：

```text
clang20.1.2-cuda12.8.2-ubuntu24.04-x86_64-paddle-7b507744-v1
```

当前 manifest 指纹：

```text
f8ac10b096e8210abd621bb9b7fdd05629d66847a889ecf7d6f5e08555851d43
```

该 profile 绑定当前 Paddle commit，并复用已经校验的软件包和只读 sysroot，没有安装或修改 CUDA。环境包含真实供应商头文件和软件包哈希。分析命令使用 `-fsyntax-only` 和 `-nocudalib`，只读取源码，不生成目标文件或链接 CUDA。

校验命令：

```bash
python - <<'PY'
from pathlib import Path

from tools.phi_boundary_analyzer.profile import load_header_profile

manifest = Path(
    '/root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/'
    'phi-boundary-profiles/'
    'clang20.1.2-cuda12.8.2-ubuntu24.04-x86_64-paddle-7b507744-v1/'
    'manifest/profile.json'
)
profile = load_header_profile(manifest)
print(profile.profile_id)
print(profile.paddle_commit)
print(profile.fingerprint)
PY
```

## 6. 解析进程隔离

Clang 子进程只保留 locale 变量。分析器会移除可能改变头文件和链接路径的 CUDA、编译器环境变量。

规范化命令必须包含 `-fsyntax-only` 和 `-nocudalib`，且不得包含编译、目标文件输出或链接参数。

部分 Paddle GPU 源码只在 NVCC 条件下出现。直接伪造 `__NVCC__` 会改变第三方头文件行为，因此不能用这种方式得到“通过”结论；遇到相关入口时应显示“无法判断”并保留诊断。

## 7. 阶段 B 的环境工作

项目内 Paddle clone 没有现成的 `LoadKernel` 编译数据库。当前镜像探测结果：

- 目标头文件链不需要尚未初始化的第三方子模块。
- 缺少 `paddle/phi/core/framework/framework.pb.h`。
- 该文件可由当前 commit 的 `framework.proto` 和镜像中的 `protoc 3.21.12` 生成到分析目录，不写入 Paddle。
- 最小语法命令需要 `PADDLE_WITH_CUDA`、Paddle 源码根目录、生成目录和固定 profile。
- 加入这些输入后，Clang `-fsyntax-only` 已通过；仅保留 CUDA 12.8 支持提示和一个 `override` 警告。

当前已完成：

1. 确认 `LoadKernel` 不需要第三方子模块，只缺少生成文件。
2. 用 `run-build-prepare` 为锁定 commit 生成头文件和最小编译记录。
3. 将生成步骤限制为系统 `protoc`，没有调用编译器或构建工具。
4. 在运行目录记录命令、输入版本和产物摘要，并在状态查询时复核。
5. 用 `run-source-read` 执行固定的 Clang 只读命令，保存规范化 AST、解析记录和完整诊断。

不得复用其他 commit 的 build，不得编译或链接 Paddle 库，也不得运行 GPU Kernel。

## 8. 仓库验证

```bash
python -m pytest -q test/tools/phi_boundary_analyzer
python -m ruff check tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer
python -m ruff format --check \
  tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer
python -m compileall -q \
  tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer
```

每次提交前重新运行这些命令，并把实际结果写入开发状态。

最新验证结果和真实运行状态见 `development-log.md`。
