# PaddlePhiAnalyzer 实验环境

**更新时间：** 2026-08-04

**状态：** Clang/profile 门禁通过；外部源码与 build commit 待对齐

## 1. 当前环境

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

分析器不使用系统 CUDA 13.2 Header 解析 PHI。Clang 显式引用独立的 CUDA 12.8 Header profile，并使用 `-fsyntax-only -nocudalib`，不生成目标文件或链接 CUDA。

## 2. 安装 Clang 20

当前镜像使用 Ubuntu 官方软件包：

```bash
apt-cache policy clang-20
apt-get -s install clang-20
DEBIAN_FRONTEND=noninteractive \
  apt-get install -y --no-install-recommends clang-20
/usr/bin/clang++-20 --version
```

2026-08-04 的实际安装新增 8 个 Clang/LLVM 运行依赖并升级 `libllvm20`，没有安装、删除或升级 NVIDIA/CUDA 包。安装后 `/usr/local/cuda` 仍指向 CUDA 13.2。

不要通过修改 `/usr/local/cuda`、全局 `PATH`、`CUDA_HOME` 或 `LD_LIBRARY_PATH` 切换解析 Header。

## 3. CUDA 12.8 Header Profile

Profile 标识：

```text
clang20.1.2-cuda12.8.2-ubuntu24.04-x86_64-phi-common-v1
```

位置：

```text
/root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/
  phi-boundary-profiles/
    clang20.1.2-cuda12.8.2-ubuntu24.04-x86_64-phi-common-v1/
      manifest/profile.json
      packages/*.deb
      sysroot/usr/local/cuda-12.8/
```

Profile 包含真实 CUDA 12.8 cudart、CRT、CCCL 以及 cuBLAS、cuFFT、cuRAND、cuSOLVER、cuSPARSE 和 CUDA 12 对应的 cuDNN 9 Header。软件包版本和 SHA256 由 manifest 维护，不在本文重复保存。

当前 manifest 指纹：

```text
a0e624bbeaa12c26cd43e8fd22f8787dc462caf727faa0183e6738eaa2c8d764
```

校验 profile：

```bash
python - <<'PY'
from pathlib import Path

from tools.phi_boundary_analyzer.profile import load_header_profile

manifest = Path(
    '/root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/'
    'phi-boundary-profiles/'
    'clang20.1.2-cuda12.8.2-ubuntu24.04-x86_64-phi-common-v1/'
    'manifest/profile.json'
)
profile = load_header_profile(manifest)
print(profile.profile_id)
print(profile.fingerprint)
PY
```

`load_header_profile` 会检查 Clang、CUDA 根目录、必要 Header、全部归档 SHA256、额外 include 目录以及禁用代码生成/链接的声明。

## 4. 外部只读输入

当前路径：

```text
Paddle 源码：/root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/Paddle
Paddle build：/root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/Paddle/build
```

2026-08-04 的源码 HEAD 为：

```text
a8cdc3879da86b323f3b80e831e1986705164d40
```

Paddle 生成的 `paddle_inference_install_dir/version.txt` 和 `paddle_inference_c_install_dir/version.txt` 均记录 build commit：

```text
3058009c2d403d1bf3af3e49219de947699e6d68
```

该 commit 与当前源码 HEAD 不一致，因此 recipe 将 provenance 标记为 `unverified`。分析器会同时读取显式 `.phi-boundary-build-commit` 和上述生成文件，证据冲突时拒绝解析。正式可行性矩阵必须满足以下任一条件：

1. 使用与源码相同 commit 生成的 build，并写入 build commit sidecar。
2. 提供可信的生成 commit、compdb、`build.ninja` 和生成 Header 指纹证据。

分析器只运行 `ninja -t compdb` 读取元数据，不执行 build target。

## 5. 子进程隔离

Clang 子进程只保留以下 locale 变量：

```text
LANG=en_US.UTF-8
LC_ALL=en_US.UTF-8
LC_CTYPE=C.UTF-8
```

分析器会移除 `CUDA_HOME`、`CUDA_PATH`、`LD_LIBRARY_PATH`、`LIBRARY_PATH`、`CPATH`、`C_INCLUDE_PATH`、`CPLUS_INCLUDE_PATH`、`NVCC_PREPEND_FLAGS` 和 `NVCC_APPEND_FLAGS`。实际环境进入 recipe 和缓存键。

规范化命令必须包含 `-fsyntax-only` 和 `-nocudalib`，且不得包含 `-c`、`-o`、链接参数或目标文件输出。

Clang CUDA 模式定义 `__CUDACC__` 和 `__CUDA__`，但不定义 `__NVCC__`。部分 Paddle GPU 代码使用 `__NVCC__` 条件保护。临时 `-D__NVCC__=1` 探针会触发 CCCL 模板错误和 Eigen 的 NVCC 版本检查，因此该方案已排除。此类入口在新解析策略验证前标记为 `UNKNOWN(clang-nvcc-preprocessor-guard)`。

## 6. 验证命令

仓库验证：

```bash
python -m pytest -q test/tools/phi_boundary_analyzer
python -m ruff check tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer
python -m ruff format --check \
  tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer
python -m compileall -q \
  tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer
```

当前结果为 66 个测试通过，Ruff 和 `compileall` 通过。

真实 `LoadKernel` 解析重放：

```bash
PROFILE_ROOT=/root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/phi-boundary-profiles/clang20.1.2-cuda12.8.2-ubuntu24.04-x86_64-phi-common-v1
PADDLE_ROOT=/root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/Paddle

python -m tools.phi_boundary_analyzer.cli parse \
  --profile "${PROFILE_ROOT}/manifest/profile.json" \
  --build-dir "${PADDLE_ROOT}/build" \
  --source "${PADDLE_ROOT}/paddle/phi/kernels/gpu/load_kernel.cu" \
  --entry LoadKernel \
  --source-root "${PADDLE_ROOT}" \
  --cache-dir /tmp/paddle-phi-analyzer-ast-cache
```

2026-08-04 的结果：1107 个 AST 节点、0 个参数诊断，recipe 指纹为 `1210e3f8c2a5ac6961938683e6d52d9c799c80e91a9310338c5864cfb7bd87d3`。recipe 明确记录 build/source commit 不一致；该结果只证明当前语义前端可用，不构成正式矩阵输入。

## 7. 环境门禁

进入任务 8 前必须确认：

- [x] Clang 为 20.1.2。
- [x] 系统 CUDA 仍为 13.2，profile 独立使用 CUDA 12.8 Header。
- [x] manifest 和全部软件包哈希通过。
- [x] 66 项测试通过。
- [x] 真实 `LoadKernel` 可重放且无参数诊断。
- [ ] build commit 与源码 commit 一致。

最后一项不阻塞分析器代码开发，但阻塞把真实 PHI 结果提升为正式可行性矩阵结论。
