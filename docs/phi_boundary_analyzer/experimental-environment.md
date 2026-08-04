# PaddlePhiAnalyzer 实验环境

**状态：** profile 文件仍在，当前镜像缺少 Clang 20.1.2，任务 8 暂时阻塞

**日期：** 2026-07-30

**最近复核：** 2026-08-04（以当前镜像为准；历史实验结果不代表当前可执行状态）

**仓库说明：** 本文档位于独立的 `PaddlePhiAnalyzer` 分析器仓库；Paddle 源码、build 元数据和 Header profile 均为外部只读输入，不随本仓库复制。

**适用阶段：** 阶段 0，Clang 语义解析可行性门禁

## 0. 当前镜像基线

2026-08-04 的初始提交复核以当前镜像为唯一运行基线：

| 项目 | 当前值 |
|---|---|
| 操作系统 | Ubuntu 24.04.4 LTS，x86_64 |
| Python | 3.12.13 |
| pytest | 9.1.1 |
| Ruff | 0.16.1 |
| z3-solver | 4.15.4.0 |
| Ninja | 1.13.0 Kitware jobserver 版本 |
| 默认 CUDA | `/usr/local/cuda -> /usr/local/cuda-13.2` |
| NVCC | CUDA 13.2 |
| Clang 20 | 未安装；APT 候选为 20.1.2 |
| CUDA 12.8 Header profile | manifest 文件存在，尚未在当前镜像重新校验 |
| 外部 Paddle 源码/build | 路径存在，内容与来源状态尚未在当前镜像重新校验 |

当前完整测试为 36 个通过、28 个因 `/usr/bin/clang++-20` 缺失而失败。任务 8 前必须先安装固定 Clang、验证 profile manifest 和软件包哈希，再重放 parse recipe；本文后续记录的 2026-07-30 成功结果只作为历史证据，不能替代这些门禁。

## 1. 文档目的

本文说明“解析专用 Header profile”的含义、首个实验环境的技术选型、安装步骤、验证顺序和退出条件。该环境只服务于 Clang 预处理、类型检查和 JSON AST 生成，不用于构建 Paddle，也不用于运行 CUDA Kernel。

首个落地 profile 固定为：

```text
Clang 20.1.2
+ CUDA Toolkit 12.8.2 的真实 Header
+ Ubuntu 24.04 x86_64 的 host C++ 标准库
+ 从现有 Paddle build 元数据恢复的 include 与 define
+ CUDA 12 数学库与 cuDNN 9 Header
```

## 1.1 对 Paddle 源码的修改边界

本实验环境和分析器均为**只读、非侵入式**：不会改写 Paddle 的 `.cc/.cu/.h`、YAML 或注册宏，不插入插桩和运行时 hook，不要求重新编译或链接 Paddle。Clang 读取源码和 Header 后生成 JSON AST；Python 分析器在独立目录中完成 IR、符号执行和契约分类。

环境中允许生成 AST 缓存、recipe、manifest、报告等 sidecar 文件，但这些文件不进入 Paddle 源码，也不改变 Paddle 的构建输入。若后续需要修复问题，修复由人工在 Paddle 分支中单独提交，分析器不自动修改框架。

当前机器的运行 Toolkit 继续保持 CUDA 13.2。解析命令必须显式引用 profile，不能通过修改全局 `PATH`、`CUDA_HOME` 或 `/usr/local/cuda` 来隐式切换版本。

## 2. 什么是解析专用 Header profile

解析专用 Header profile 是一份有版本、可寻址、可复现的“语义解析环境描述”。它不仅是一个 CUDA `include` 目录，还包括下列内容：

1. 固定的 Clang 可执行文件及完整版本字符串。
2. 固定版本的 CUDA、CCCL 和必要第三方库 Header。
3. host 编译目标、C++ 标准和标准库版本。
4. 从真实 Paddle 编译命令保留的 include 顺序、宏定义和语言参数。
5. 只用于解析的 Clang 参数模板。
6. 软件包版本、文件哈希、Paddle commit 和 profile 标识。
7. 已验证翻译单元、诊断、耗时、AST 大小和门禁结论。

可以把它理解为“Clang 看源码时使用的只读 ABI/语义视图”。同一份 Paddle 源码可以在 CUDA 13.2 上运行和构建，但由 Clang 20 使用 CUDA 12.8 Header 进行静态语义恢复。因为本工具不链接 CUDA 库、不执行生成代码，所以解析 Header 版本和运行 Toolkit 版本可以隔离。

### 2.1 它不是什么

- 不是伪造 `__host__`、`__device__` 等宏的简化头文件集合。
- 不是 CUDA runtime、Driver 或 GPU 的行为模拟器。
- 不是 Paddle 的替代构建环境。
- 不是对 CUDA 12.8 二进制兼容性的声明。
- 不是通过忽略类型错误强行得到 AST 的容错模式。

我们使用真实 NVIDIA Header，是为了保留模板、重载、整数类型和 CUDA 语法。任何影响边界分析的解析缺口仍必须输出 `UNKNOWN`。

## 3. 为什么需要独立 profile

当前组合 `Clang 20.1.2 + CUDA 13.2 Header` 已确认不能稳定解析真实 PHI 翻译单元：

- Clang 20 的 CUDA 支持范围只部分覆盖到 CUDA 12.8。
- CUDA 13.2 已删除 Clang wrapper 仍引用的 Header。
- CUDA 13.2 的数学 Header 与 Clang 20 存在语法不兼容。
- 局部伪宏或替换标准库 wrapper 会继续引入类型缺失和重定义。

继续堆叠兼容宏会改变被分析程序的语义，且很难判断 AST 是否可信。固定一个 Clang 已知支持范围内的真实 CUDA Header 集合，风险更小，也更容易建立兼容矩阵。

## 4. Profile 分层

首轮实验按依赖范围分成三个层次，不能一开始把全部第三方 Header 混入同一个不可解释环境：

| 层次 | 内容 | 首轮用途 |
|---|---|---|
| `cuda-base` | CUDA runtime、Driver Header、CCCL、Clang 20 | 最小 fixture、`LoadKernel`、activation |
| `cuda-vendor` | `cuda-base` 加 cuBLAS、cuFFT、cuRAND、cuSOLVER、cuSPARSE Header | 依赖 CUDA 数学库 Header 的 GPU Kernel |
| `gpudnn` | `cuda-vendor` 加匹配 CUDA 12 major 的 cuDNN 9 Header 和 cuDNN frontend Header | pool、conv 等 GPUDNN Kernel |

每一层都有独立 profile 标识和哈希。低层通过后再增加依赖；高层失败不能反向污染低层的解析结论。

首轮实际 profile 标识为：

```text
clang20.1.2-cuda12.8.2-ubuntu24.04-x86_64-phi-common-v1
```

实际 `LoadKernel` 翻译单元的传递依赖超过最初设想的 `cuda-base` 层，因此首轮没有把可用性结论错误归因于一个过窄的基础层，而是建立了显式包含 CUDA CRT、CUDA 数学库和 cuDNN Header 的 `phi-common-v1`。所有软件包仍逐项写入 manifest；该 profile 只说明 PHI 常见头依赖能够被解析，不代表这些第三方库的全部 API 已被验证。

## 5. 2026-07-30 历史实验基线

2026-07-30 已只读核实：

| 项目 | 当前值 |
|---|---|
| 操作系统 | Ubuntu 24.04.4 LTS，x86_64 |
| Clang | `/usr/bin/clang++-20`，20.1.2 |
| 默认 CUDA | `/usr/local/cuda -> /usr/local/cuda-13.2` |
| NVCC | 13.2.51 |
| cuDNN | 9.20.0.48，CUDA 13 版本 |
| 容器工具 | 未发现 Docker 或 Podman |
| CUDA 12.8 软件源 | 可用，`cuda-toolkit-12-8` 候选版本 12.8.2 |

因为本机没有容器工具，首轮实验优先采用“软件包下载后解包到独立目录”。该方法不执行 `dpkg -i`，不会替换系统 cuDNN Header，也不会改变 `/usr/local/cuda` 的 alternatives。

### 5.1 已安装 profile 快照

实际目录为：

```text
/root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/phi-boundary-profiles/
  clang20.1.2-cuda12.8.2-ubuntu24.04-x86_64-phi-common-v1/
```

2026-07-30 的已核实内容如下：

| 项目 | 实际值 |
|---|---|
| Clang | 20.1.2 |
| CUDA Header | 12.8.2 |
| 软件包 | 9 个，均为 manifest 白名单 |
| 软件包归档大小 | 约 1.1 GB |
| 解包后的 Header sysroot | 约 156 MB |
| manifest SHA256 指纹 | `a0e624bbeaa12c26cd43e8fd22f8787dc462caf727faa0183e6738eaa2c8d764` |
| 默认 CUDA | `/usr/local/cuda-13.2`，未改变 |

Clang CUDA 探测器要求 `<cuda-root>/bin` 目录存在，因此 profile 中保留一个空 `bin/` 目录；其中没有安装或执行 NVCC。cuDNN Header 位于 multiarch 目录，由 manifest 的 `include_dirs` 显式注入。

### 5.2 实际工具链与 Python 环境

以下版本是首轮 `LoadKernel` 实验实际读取到的值，不是最低版本声明：

| 组件 | 实际版本或路径 |
|---|---|
| Linux 内核 | `6.8.0-71-generic`，x86_64 |
| Clang | `Ubuntu clang 20.1.2 (0ubuntu1~24.04.3)` |
| Clang target | `x86_64-pc-linux-gnu` |
| host GCC/libstdc++ | GCC 13.3.0 |
| glibc | 2.39 |
| Python | 3.12.13 |
| pytest | 9.1.1 |
| ruff | 0.16.0 |
| Ninja | 1.13.0 Kitware jobserver 版本 |
| strace | 6.8 |
| PyYAML | 6.0.3 |
| networkx | 3.6.1 |
| z3-solver | 4.15.4.0 |

阶段 4A 只使用 Python 标准库、pytest、ruff 和 Clang；PyYAML、networkx 与 Z3 已存在于当前 Python 环境，但直到后续清单图和符号执行阶段才允许成为运行依赖。正式分析器要在独立 `requirements.txt` 中固定版本，不能把“当前环境恰好已安装”当成可复现安装方式。

### 5.3 Profile 软件包白名单

实际 manifest 包含以下 9 个归档。SHA256 是 manifest 当前校验值；此外，所有归档的 SHA512 都已与签名 APT 元数据逐项比对通过。

| 软件包 | 版本 | SHA256 |
|---|---|---|
| `cuda-cccl-12-8` | 12.8.90-1 | `873dbdfc3c1aa2806145c94ba75d058f658974ffa2366c4bba9190440bacece4` |
| `cuda-crt-12-8` | 12.8.93-1 | `92a3c8eda8d3a3a8f3de71e0acf4edb8be568b20792e5bf7618898a72ffd6d10` |
| `cuda-cudart-dev-12-8` | 12.8.90-1 | `b9e927a530535631f789098080e5e59bcc3bc2ac368d7c7af51ea4fbfe8ad7eb` |
| `libcublas-dev-12-8` | 12.8.5.5-1 | `8b8800409b98c5b4493bb05b8cba3b941a1d10df843605da76f2ba89b49f1920` |
| `libcudnn9-headers-cuda-12` | 9.25.0.15-1 | `86f6db6b194f1256b70c281610bbae0a8c1e60b35dd8e82094cb405e98463b3b` |
| `libcufft-dev-12-8` | 11.3.3.83-1 | `a21550b0f4472ce8cafd804b43f967da307eceda923e40dd0cd7b2bd4bf7ca8a` |
| `libcurand-dev-12-8` | 10.3.9.90-1 | `ae205ddcfec808a265bccf4691973deca1be84d026d86949787e83109926cb7f` |
| `libcusolver-dev-12-8` | 11.7.3.90-1 | `792f92d87db33859debb33f815da5a131fc27bc438b9e4ccaf7b063cc82bd774` |
| `libcusparse-dev-12-8` | 12.5.8.93-1 | `855d97a8a31d8531240b2613cbcfbc421daaa24cd797f0dec77ba2a8d62213db` |

Profile 的有效目录布局为：

```text
<profile>/
  manifest/profile.json
  packages/*.deb
  sysroot/usr/local/cuda-12.8/
    bin/                         空目录，仅供 Clang 探测
    include -> targets/x86_64-linux/include
    lib64 -> targets/x86_64-linux/lib
    targets/x86_64-linux/include/
  sysroot/usr/include/x86_64-linux-gnu/cudnn*_v9.h
  investigation/cuda-nvvm-12-8_12.8.93-1_amd64.deb
```

`investigation/` 中的 NVVM 包只保存失败调查证据，不在 manifest 白名单内，没有解包进 sysroot，也没有进入 Clang 参数或缓存指纹。它不能被分析器隐式使用。

### 5.4 Paddle 源码、build 元数据与输入指纹

首轮实验涉及两个 checkout 位置和一个外部 profile：

| 角色 | 路径或标识 |
|---|---|
| 开发 worktree | `/root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/Paddle-worktrees/phi-boundary-static-analyzer` |
| 开发分支 | `design/phi-boundary-static-analyzer` |
| worktree 基线 commit | `0c4f2753507a8634aff45637ac77826d25ded5cd` |
| 复用的 build 目录 | `/root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/Paddle/build` |
| build 所属 checkout 当前 HEAD | `ebec4d82f1846e6b292ebb6a3725331a2b3c546a` |
| profile manifest | `<profile>/manifest/profile.json` |
| AST 临时缓存 | `/tmp/phi-boundary-analyzer-load-kernel-cache` |

Ninja compdb 提供 5195 条真实 NVCC 编译记录以及 build 中已生成的 Paddle/第三方 Header。实验不执行 Ninja target，只运行 `ninja -C <build> -t compdb` 读取元数据。选中 `load_kernel.cu` 后，将源码路径映射到 worktree，并把 worktree 根目录作为最高优先级的普通 `-I` 路径；build 目录和第三方安装目录继续只读复用。

本次证据的内容哈希如下：

| 输入 | SHA256 |
|---|---|
| `ninja -t compdb` 完整输出 | `6cc81b4bbf75f9e490ef17171ac75052720b445a2c86fc70ba4fad21fe89f150` |
| `build/build.ninja` | `0ea719edc881edfad1e2a7aa13767a1ee83d256a8c376ccd4dfa6810bff37e33` |
| 选中的原始编译记录 | `95ff77e7f950e071bdeb6bd7294b9a560614a2b927fc531717ea0899be67f6f2` |
| 规范化后的 Clang 记录 | `6ca1a179745f7433bc4901021e0d089a6cfaae4b01a174e64aae279c39c3ff9e` |
| worktree 中 `load_kernel.cu` | `bccb7af03622d97da53b29d6ed0d3445e921bc1164a177fc898cb22a12f2fc8f` |
| profile manifest | `a0e624bbeaa12c26cd43e8fd22f8787dc462caf727faa0183e6738eaa2c8d764` |

需要明确区分“当前 checkout HEAD”和“build 生成时的源码状态”。现有 build 没有保存可验证的生成 commit，因此主 checkout 当前 HEAD 与 worktree 基线不同，只能把这次结果用于语义前端可行性证明，不能声称它已经构成长期可复现的分析输入。下一阶段必须保存选中编译记录、build/compdb 哈希、源码映射和生成 Header 证据，或者在同一 commit 下重新生成只读 compdb；在此之前不得把结果提升为全量分析基线。

### 5.5 进程环境约束

首轮实验时的相关环境变量为：

| 变量 | 实际值 |
|---|---|
| `CUDA_HOME` | 未设置 |
| `CUDA_PATH` | 未设置 |
| `CPATH` | 未设置 |
| `CPLUS_INCLUDE_PATH` | 未设置 |
| `LD_LIBRARY_PATH` | `/usr/local/lib:/home/opt/nvidia_lib:/usr/local/cuda/lib64:/usr/lib64:/usr/local/lib:/usr/lib/x86_64-linux-gnu/` |

`-nocudalib -fsyntax-only` 和文件访问追踪证明本次 Clang 没有加载 CUDA 库或访问 `/dev/nvidia*`，但继承 CUDA 13.2 的 `LD_LIBRARY_PATH` 仍是不必要的环境噪声。正式解析子进程必须显式移除 `CUDA_HOME`、`CUDA_PATH`、`LD_LIBRARY_PATH`、`LIBRARY_PATH`、`CPATH`、`C_INCLUDE_PATH`、`CPLUS_INCLUDE_PATH`、`NVCC_PREPEND_FLAGS` 和 `NVCC_APPEND_FLAGS`，并把实际传入的环境白名单加入解析证据与缓存键。

## 6. 推荐安装：隔离解包

### 6.1 准备软件源

当前实验机以 `root` 用户执行，以下命令不使用 `sudo`。在普通账号环境中，应由管理员授予等价的 APT 权限。

Ubuntu 24.04 官方源提供 Clang 20。先检查候选版本：

```bash
apt-get update
apt-cache policy clang-20
apt-get install -y clang-20
/usr/bin/clang++-20 --version
```

如果 `cuda-keyring` 和 NVIDIA CUDA 源尚未配置，执行：

```bash
cd /tmp
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
dpkg -i cuda-keyring_1.1-1_all.deb
apt-get update
apt-cache policy cuda-cudart-dev-12-8 cuda-cccl-12-8
```

候选版本必须记录到 profile manifest。本文编写时 CUDA 12.8 Update 2 的 Header 组件版本为 `cuda-cudart-dev-12-8 12.8.90-1` 和 `cuda-cccl-12-8 12.8.90-1`，不能在未记录的情况下自动漂移到其他版本。

### 6.2 下载 CUDA 12.8 软件包但不安装

建议把 profile 放在共享存储的独立目录，不放进 Paddle 仓库：

```bash
export PHI_PROFILE_ROOT=/root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/phi-boundary-profiles
export PHI_PROFILE_ID=clang20.1.2-cuda12.8.2-ubuntu24.04-x86_64-phi-common-v1
export PHI_PROFILE_DIR=${PHI_PROFILE_ROOT}/${PHI_PROFILE_ID}

mkdir -p "${PHI_PROFILE_DIR}/packages"
mkdir -p "${PHI_PROFILE_DIR}/sysroot"
mkdir -p "${PHI_PROFILE_DIR}/manifest"

cd "${PHI_PROFILE_DIR}/packages"
apt-get -o APT::Sandbox::User=root download \
  cuda-cudart-dev-12-8=12.8.90-1 \
  cuda-crt-12-8=12.8.93-1 \
  cuda-cccl-12-8=12.8.90-1
```

该命令只下载明确列出的 Header 软件包，不解析或安装依赖。这样可以避免 `cuda-minimal-build-12-8` 额外下载 NVCC、静态库和 CUDA 12 通用配置包。下载完成后，以普通文件形式解包：

```bash
for package in "${PHI_PROFILE_DIR}"/packages/*.deb; do
  dpkg-deb -x "${package}" "${PHI_PROFILE_DIR}/sysroot"
done

find "${PHI_PROFILE_DIR}/sysroot" -path '*/cuda_runtime.h' -print
find "${PHI_PROFILE_DIR}/sysroot" -path '*/cuda/std/array' -print
mkdir -p "${PHI_PROFILE_DIR}/sysroot/usr/local/cuda-12.8/bin"
```

预期 CUDA 根目录位于：

```text
${PHI_PROFILE_DIR}/sysroot/usr/local/cuda-12.8
```

如果解包结果缺少该目录或关键 Header，停止实验并记录 `UNKNOWN(profile-layout-invalid)`，不能临时从 `/usr/local/cuda-13.2` 补文件。

### 6.3 可选 CUDA 数学库 Header

只有翻译单元确实包含相应 Header 时，才扩展 `cuda-vendor` profile：

```bash
cd "${PHI_PROFILE_DIR}/packages"
apt-get -o APT::Sandbox::User=root download \
  libcublas-dev-12-8=12.8.5.5-1 \
  libcufft-dev-12-8=11.3.3.83-1 \
  libcurand-dev-12-8=10.3.9.90-1 \
  libcusolver-dev-12-8=11.7.3.90-1 \
  libcusparse-dev-12-8=12.5.8.93-1

for package in ./*.deb; do
  dpkg-deb -x "${package}" "${PHI_PROFILE_DIR}/sysroot"
done
```

以上版本是 2026-07-30 当前软件源候选值。正式生成 profile 时要先运行 `apt-cache policy`，并把实际解析版本写入 manifest。

首个 `phi-common-v1` 已包含这些 Header，原因是 `LoadKernel` 所在真实 PHI 翻译单元会经过公共头文件形成传递依赖。后续 profile 仍应按被测翻译单元的闭包裁剪，不能把 `phi-common-v1` 当成所有算子的默认最小集合。

### 6.4 GPUDNN Header

本机已安装 CUDA 13 对应的 cuDNN Header，CUDA 12 与 CUDA 13 的 cuDNN Header 软件包会占用相同系统路径，不能并行执行 `apt-get install libcudnn9-headers-cuda-12`。必须只下载并解包到 profile：

```bash
cd "${PHI_PROFILE_DIR}/packages"
apt-get -o APT::Sandbox::User=root download \
  libcudnn9-headers-cuda-12=9.25.0.15-1
dpkg-deb -x \
  ./libcudnn9-headers-cuda-12_9.25.0.15-1_amd64.deb \
  "${PHI_PROFILE_DIR}/sysroot"

find "${PHI_PROFILE_DIR}/sysroot/usr/include" -name 'cudnn*.h' -print
```

cuDNN frontend 是独立的 Header-only 依赖。首轮优先复用真实 Paddle 编译命令中的既有 include 路径，并把路径、版本和目录哈希写入 profile；不得混用来源不明的最新版 Header。

## 7. 备选安装方式

### 7.1 宿主机并行安装

如果隔离解包后的目录布局不能被 Clang 识别，可以安装完整的版本化最小 Toolkit：

```bash
before_cuda=$(readlink -f /usr/local/cuda)
apt-get install -y cuda-minimal-build-12-8=12.8.2-1
after_cuda=$(readlink -f /usr/local/cuda)

printf '安装前：%s\n安装后：%s\n' "${before_cuda}" "${after_cuda}"
test "${before_cuda}" = "${after_cuda}"
test -f /usr/local/cuda-12.8/include/cuda_runtime.h
```

当前 alternatives 中 CUDA 13.2 的优先级高于 CUDA 12.8，理论上 `/usr/local/cuda` 会继续指向 13.2，但仍必须执行上述前后检查。分析器只接受显式路径 `/usr/local/cuda-12.8`。

不要把 CUDA 12.8 写入全局 `PATH`、`LD_LIBRARY_PATH` 或 `CUDA_HOME`，不要执行未带版本路径的 `nvcc`。

### 7.2 容器环境

安装 Docker 或 Podman 后，可以使用固定 digest 的 CUDA 12.8 `devel` 镜像作为可复现环境。基础镜像不含 Clang 20，需要先构建派生镜像：

```dockerfile
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66

RUN apt-get update \
    && apt-get install -y --no-install-recommends clang-20 python3 \
    && rm -rf /var/lib/apt/lists/*
```

构建后以无网络、无 GPU 设备的方式运行：

```bash
docker build \
  -t phi-header-profile:clang20-cuda12.8.1 \
  -f Dockerfile.phi-header-profile \
  .

docker run --rm \
  --network none \
  -v "${PADDLE_ROOT}:/workspace/Paddle:ro" \
  -v "${AST_CACHE}:/workspace/ast-cache" \
  -w /workspace/Paddle \
  phi-header-profile:clang20-cuda12.8.1 \
  /usr/bin/clang++-20 --version
```

容器不需要 `--gpus`，也不应挂载 `/dev/nvidia*`。上面的多架构镜像 digest 已于 2026-07-30 通过 Docker Hub API 核实；正式 profile 仍需记录实际拉取的架构 digest。当前机器没有 Docker/Podman，因此容器不是首轮实验的前置条件。

## 8. 解析命令策略

从 NVCC compdb 恢复 include、define 和 C++ 标准后，先使用 Clang 原生 CUDA Header 发现：

```text
/usr/bin/clang++-20
-x cuda
--cuda-host-only
--cuda-path=<profile-cuda-root>
-nocudalib
-fsyntax-only
-Xclang -ast-dump=json
-Xclang -ast-dump-filter
-Xclang <kernel-entry>
<保留的 Paddle include、define 和源码路径>
```

关键约束：

- `--cuda-path` 必须指向 profile，不能指向 `/usr/local/cuda`。
- 保留 `-nocudalib`，避免查找和使用 device bitcode；不产生目标文件。
- 不出现 `-c`、`-o`、链接器参数或 Paddle 库。
- 正式工具从 Clang 子进程环境中移除 `LD_LIBRARY_PATH` 等 CUDA/编译器注入变量，不加载 CUDA runtime。首轮可行性实验继承了宿主机 `LD_LIBRARY_PATH`，但 `-nocudalib` 和 `strace` 已确认没有 CUDA 库或设备访问。
- 不使用 `-Wno-everything` 隐藏语义错误。

只有原生发现失败且原因明确时，才实验显式 Header 模式：

```text
-nocudainc -nocudalib
-I<profile-cuda-root>/include
-include cuda_runtime.h
```

两种模式必须使用不同 profile/命令哈希，不能合并缓存结果。显式模式如果再次引发标准库 wrapper 冲突，直接输出 `UNKNOWN`，不增加伪宏 Header。

## 9. Manifest 与完整性记录

每个 profile 至少保存以下信息：

```yaml
schema_version: 1
profile_id: clang20.1.2-cuda12.8.2-ubuntu24.04-x86_64-phi-common-v1
clang:
  path: /usr/bin/clang++-20
  version: 20.1.2
cuda:
  version: 12.8.2
  root: <profile-cuda-root>
host:
  os: ubuntu-24.04
  arch: x86_64
paddle:
  commit: <git-commit>
parse:
  mode: clang-native-cuda-discovery
  codegen: false
  link: false
packages: []
include_order: []
defines: []
file_hashes: {}
validation: {}
```

`packages` 保存包名与完整版本；`file_hashes` 至少覆盖所有 `.deb` 和顶层版本文件；`validation` 保存翻译单元、入口、退出码、诊断摘要、耗时和 AST 大小。AST 缓存键必须包含 `profile_id` 或 manifest 内容哈希。

当前 manifest 对每个 `.deb` 保存 SHA256，并以 manifest 原始内容的 SHA256 作为 AST 缓存指纹。另一次独立核验将 9 个归档的 SHA512 与 `apt-cache show <包>=<版本>` 返回的 APT 元数据逐一比较，结果全部一致。若下载链路使用 `developer.download.nvidia.cn` 等镜像，它只能作为传输加速，不能成为信任来源；归档内容仍必须以签名 APT 仓库元数据中的 SHA512 为准。当前机器配置的软件源为 `developer.download.nvidia.com`。

建议生成基础证据：

```bash
/usr/bin/clang++-20 --version > "${PHI_PROFILE_DIR}/manifest/clang-version.txt"
for package in "${PHI_PROFILE_DIR}"/packages/*.deb; do
  printf '%s\t%s\n' \
    "$(dpkg-deb -f "${package}" Package)" \
    "$(dpkg-deb -f "${package}" Version)"
done > "${PHI_PROFILE_DIR}/manifest/packages.txt"
find "${PHI_PROFILE_DIR}/packages" -type f -name '*.deb' -print0 \
  | sort -z \
  | xargs -0 sha256sum \
  > "${PHI_PROFILE_DIR}/manifest/package-sha256.txt"
git rev-parse HEAD > "${PHI_PROFILE_DIR}/manifest/paddle-commit.txt"
```

## 10. 首轮实验顺序

实验按以下顺序执行，每一步失败都停止扩展范围：

1. **环境预检：** Clang 版本、profile 目录、关键 Header、默认 `/usr/local/cuda` 未改变。
2. **最小 fixture：** 解析 `safe_zero_size.cu`，确认 CUDA 函数、整数转换和调用节点进入 JSON AST。
3. **最小真实 PHI：** 解析 `paddle/phi/kernels/gpu/load_kernel.cu` 的 `phi::LoadKernel`。
4. **原生 GPU 扩展：** 依次解析 activation、reduction、indexing 和 pooling helper。
5. **GPUDNN 扩展：** 加入隔离的 cuDNN Header 后解析 pool，再解析 conv。
6. **矩阵结论：** 记录成功率、错误族、AST 大小、耗时、缓存命中和 `UNKNOWN` 原因。

首轮不会启动边界 IR 和 Z3 实现。只有最小 fixture 与 `LoadKernel` 都能在零代码生成条件下稳定解析，才进入 AST 降低实验。

## 11. 门禁标准

### 11.1 Profile 通过

- `clang++-20` 正确识别 CUDA 12.8 Header。
- 最小 fixture 和 `LoadKernel` 均生成可解析 JSON AST。
- `LoadKernel` 入口可按名称过滤并保留类型、转换和调用节点。
- 命令没有代码生成或链接参数。
- 过程中没有访问 `/dev/nvidia*`，没有初始化 CUDA。
- `/usr/local/cuda` 仍指向原 CUDA 13.2。
- 所有软件包、路径、参数和哈希已写入 manifest。

### 11.2 Profile 失败

出现以下任一情况即输出明确 `UNKNOWN`，不得通过本地伪 Header 绕过：

- Clang 与 CUDA 12.8 Header 仍存在系统性 wrapper 冲突。
- 真实 PHI 只能在忽略语义错误后产生 AST。
- 必须生成目标文件或链接 Paddle 才能恢复入口语义。
- profile 混入未记录的 CUDA 13.2 或系统 cuDNN Header。
- AST 丢失边界分析所需的整数类型、转换或调用节点。

## 12. 首轮结果与下一步

### 12.1 最小 fixture

`safe_zero_size.cu` 使用真实 `phi-common-v1` 成功生成过滤后的 JSON AST：共 31 个节点，包含 1 个 `CXXStaticCastExpr` 和 1 个 `CallExpr`。命令没有 `-c`、`-o` 或链接参数，worktree 中没有生成目标文件。

### 12.2 `LoadKernel` 真实 PHI 门禁

实验读取主 checkout 的 5195 条 Ninja compdb 元数据和已有生成 Header，把源码切换到当前 worktree，并把 worktree 根 include 放到原编译 include 之前。结果如下：

| 项目 | 结果 |
|---|---|
| 规范化参数 | 107 个 |
| 未映射参数诊断 | 0 个 |
| 首次解析耗时 | 3.043 秒 |
| 过滤 AST | 1107 个节点，3,841,492 字节 |
| `LoadKernel` 入口 | 543 个节点，8 个显式转换，19 个调用 |
| 入口类型 | `void (const Context &, const std::string &, int64_t, const std::vector<int64_t> &, bool, DenseTensor *)` |
| 缓存命中耗时 | 约 0.011 秒 |
| GPU 设备文件访问 | `strace -e trace=%file` 记录为 0 次 |

此前的 `cuda::std::complex` 缺失和 `variant.h` 模板错误，在保留 Paddle 编译命令中固定的 CCCL include 后同时消失。根因是命令规范化器错误删除了所有包含 `third_party/cccl` 的 include，而不是 CUDA 12.8 profile 本身缺失类型。

### 12.3 门禁结论

当前结论为 **`GO(semantic-frontend)`**：允许开始小范围 AST 到边界 IR 的降低实验。该结论只证明真实 PHI 入口能够在无代码生成、无链接、无 GPU 访问条件下恢复类型、转换和调用语义，不证明 activation、pool、conv 等其他翻译单元已覆盖，也不验证 CUDA 实际执行、算法正确性或数值精度。

进入 IR 前增加的“解析记录固化”工作已经完成，结果见下一节。activation、pool 和 conv 仍保持待办，只有在降低器的 `UNKNOWN` 语义和源码位置保真通过测试后再扩展。

## 13. 可重复执行的 `parse` 命令

### 13.1 这条命令解决什么问题

过去的实验由临时 Python 代码组织，虽然能成功解析，但别人很难准确知道当时用了哪份源码、哪条编译命令和哪些环境变量。现在可以直接运行 `parse` 子命令：

```bash
python -m tools.phi_boundary_analyzer.cli parse \
  --profile /root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/phi-boundary-profiles/clang20.1.2-cuda12.8.2-ubuntu24.04-x86_64-phi-common-v1/manifest/profile.json \
  --build-dir /root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/Paddle/build \
  --source /root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/Paddle-worktrees/phi-boundary-static-analyzer/paddle/phi/kernels/gpu/load_kernel.cu \
  --entry LoadKernel \
  --source-root /root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/Paddle-worktrees/phi-boundary-static-analyzer \
  --cache-dir /tmp/phi-boundary-analyzer-recipe-cache
```

这条命令仍然只读取 build 元数据并运行 Clang 语法检查。它不会执行 Ninja build target，不会运行 NVCC，不会生成目标文件，也不会加载 CUDA runtime。

### 13.2 `recipe` 是什么

`recipe` 是输出 JSON 中的一张“本次解析清单”。它不是新的编译格式，也不包含 AST；它只回答“这次结果由哪些输入产生”。主要字段含义如下：

| 字段 | 通俗解释 |
|---|---|
| `fingerprint` | 整张解析清单的 SHA256。任何关键输入变化，值都会变化。 |
| `source_sha256` | 被解析源码的内容哈希，用来识别源码是否改过。 |
| `source_root_mapping` | 原编译命令指向主 checkout，实际解析指向哪个 worktree。 |
| `build.compdb_origin` | 编译记录来自 `compile_commands.json` 还是 `ninja -t compdb`。 |
| `build.compdb_sha256` | 整份编译数据库的内容哈希。 |
| `commands.raw_sha256` | 原始 NVCC 编译记录的哈希。 |
| `commands.normalized_sha256` | 转成 Clang 纯语法命令后的哈希。 |
| `profile.fingerprint` | CUDA 12.8 Header profile 的清单哈希。 |
| `environment` | 真正传给 Clang 的少量环境变量。当前只有语言区域变量。 |
| `provenance` | build 来源能否被严格证明。`verified` 表示能证明，`unverified` 表示证据不完整。 |

`unverified` 不表示 AST 错误，也不表示解析失败。当前结果为 `unverified`，唯一原因是旧 build 没有保存“它由哪个 Paddle commit 生成”的记录。源码、命令、profile 和环境仍有完整哈希，所以它足以继续做小范围工具开发，但不能作为全量扫描的正式基线。

### 13.3 子进程环境

Clang 现在只继承以下已设置的语言区域和临时目录变量：

```text
LANG
LC_ALL
LC_CTYPE
TEMP
TMP
TMPDIR
```

`HOME`、`PATH`、`CUDA_HOME`、`CUDA_PATH`、`LD_LIBRARY_PATH` 以及各种 C/C++ include、library 和 NVCC 注入变量都不会传给 Clang。Clang 使用 manifest 中记录的绝对路径启动，因此不依赖系统 `PATH` 查找。

解析开始前，工具还会检查源码、`build.ninja`、profile manifest 和编译命令引用的 include 目录。缺失时直接说明哪个路径不存在，不会悄悄切换到 `/usr/local/cuda` 或其他系统目录。

### 13.4 阶段 4B 实验结果

| 项目 | 结果 |
|---|---|
| `safe_zero_size.cu` | 31 个 AST 节点，1 个显式转换，1 个调用 |
| `LoadKernel` | 1107 个 AST 节点，入口类型与阶段 4A 一致 |
| 最终 recipe 指纹 | `aefcd712d1d758698e11ce41ac5e41c5fa4bc3bdfdf41a56f13f2c2dffd6478a` |
| compdb 来源 | `ninja -t compdb`，5195 条记录 |
| Clang 环境 | `LANG`、`LC_ALL`、`LC_CTYPE` |
| AST 缓存 | 第二次执行 `from_cache=true` |
| `/dev/nvidia*` 访问 | 0 |
| `libcuda.so`、`libcudart.so` 访问 | 0 |
| 目标文件和 Paddle 库 | 未生成 |

一次新进程中的缓存命中总耗时约 6.88 秒。这个时间主要花在重新校验约 1.1 GB profile 软件包和重新读取 5195 条 compdb，而不是读取 AST 缓存。后续全量扫描必须在一个常驻进程中只加载一次 profile 和 compdb，再批量分析多个入口；不能为每个算子重新启动一次 CLI。

阶段 4B 已通过。下一步开始任务 5，只实现小范围的强类型边界 IR 和保守 AST 降低，不调用 Z3，也不扩展到 activation、pool 或 conv。

## 14. 任务 5 的实际实验环境

### 14.1 本批使用的路径

任务 5 没有引入新的系统软件，也没有更改 `/usr/local/cuda`。实际使用以下路径：

| 用途 | 路径 |
|---|---|
| 开发 worktree | `/root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/Paddle-worktrees/phi-boundary-static-analyzer` |
| Clang | `/usr/bin/clang++-20` |
| Header profile | `/root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/phi-boundary-profiles/clang20.1.2-cuda12.8.2-ubuntu24.04-x86_64-phi-common-v1` |
| 只读 build 元数据 | `/root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/Paddle/build` |
| 真实源码 | `<worktree>/paddle/phi/kernels/gpu/load_kernel.cu` |
| AST 缓存 | `/tmp/phi-boundary-analyzer-load-kernel-cache` |
| 小型 fixture | `<worktree>/test/tools/phi_boundary_analyzer/fixtures/boundary_lowering.cu` |

`<worktree>` 代表上表第一行的完整路径。任务 5 继续复用第 5 至 9 节记录的 Clang、CUDA Header、host 标准库、Python 和软件包版本，不需要安装额外依赖。

### 14.2 如何复现实验

先进入 worktree：

```bash
cd /root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/Paddle-worktrees/phi-boundary-static-analyzer
```

运行小范围测试和静态检查：

```bash
python -m pytest -q \
  test/tools/phi_boundary_analyzer/test_ir.py \
  test/tools/phi_boundary_analyzer/test_lowering.py
python -m ruff check \
  tools/phi_boundary_analyzer \
  test/tools/phi_boundary_analyzer
python -m ruff format --check \
  tools/phi_boundary_analyzer \
  test/tools/phi_boundary_analyzer
```

运行全部分析器测试：

```bash
python -m pytest -q test/tools/phi_boundary_analyzer
```

真实 `LoadKernel` 的 AST 输入仍由第 13.1 节的 `parse` 命令产生。当前 lowering 还没有单独的公开 CLI；本批通过测试代码调用 `lower_function()`，并把真实统计写入开发台账。任务 6 应先给“解析后降低”增加稳定 JSON 报告格式，再扩大真实入口数量，避免长期依赖临时实验脚本。

### 14.3 为什么这仍然不是 CUDA 执行

任务 5 在 Python 进程中遍历已经生成的 JSON AST，并创建 Python `dataclass` 对象。它不会把 C++ 转译成可执行 Python，也不会模拟每条 CUDA 指令；它只恢复与边界判断有关的控制流和元数据表达式。

唯一会读取 CUDA Header 的步骤仍是 Clang 纯语法解析，命令保留以下限制：

```text
--cuda-host-only
-fsyntax-only
-nocudalib
```

因此不会生成 PTX、目标文件或共享库，不会链接 `libcuda.so`、`libcudart.so`，也不会启动 GPU Kernel。`ninja -t compdb` 只输出既有编译命令记录，不执行 build target。

### 14.4 本批输出与门禁

| 项目 | 结果 |
|---|---|
| fixture 的 IR/lowering 测试 | 9 个通过 |
| 分析器完整测试 | 45 个通过 |
| `LoadKernel` 入口 AST | 543 个节点，41 种 kind |
| 已降低节点 | 50 |
| `Opaque` 子树节点 | 491 |
| 有意跳过节点 | 2，均有中文原因 |
| 未记账节点 | 0 |
| `Opaque` 源码位置缺失 | 0 |

进入任务 6 前不需要安装 Z3，因为任务 5 没有调用它。任务 6 开始后才使用当前环境中的 `z3-solver 4.15.4.0`，并在分析器独立依赖文件中固定版本。若该版本不可用，应先停止并更新环境记录，不能临时换版本后继续使用旧结果。

## 15. 任务 6 的 Z3 环境与复现步骤

### 15.1 依赖安装

任务 6 新增唯一运行时第三方依赖：

```text
z3-solver==4.15.4.0
```

版本固定在：

```text
tools/phi_boundary_analyzer/requirements.txt
```

推荐在独立 Python 虚拟环境中安装。当前 worktree 的复现命令为：

```bash
cd /root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/Paddle-worktrees/phi-boundary-static-analyzer
python -m venv /tmp/phi-boundary-analyzer-venv
source /tmp/phi-boundary-analyzer-venv/bin/activate
python -m pip install --upgrade pip
python -m pip install \
  -r tools/phi_boundary_analyzer/requirements.txt
python -c "import z3; print(z3.get_version_string())"
```

预期最后一条命令输出 `4.15.4`。当前开发环境实际软件包版本为 `z3-solver 4.15.4.0`。虚拟环境目录放在 `/tmp`，不会写入 Paddle 仓库。

如需运行测试和 Ruff，还要在该虚拟环境中安装开发工具：

```bash
python -m pip install pytest==9.1.1 ruff==0.16.0
```

这些是开发依赖，不是分析器运行依赖，因此没有写入运行时 `requirements.txt`。

### 15.2 本批执行命令

运行任务 6 的小范围测试：

```bash
python -m pytest -q \
  test/tools/phi_boundary_analyzer/test_executor.py
```

运行全部分析器测试：

```bash
python -m pytest -q test/tools/phi_boundary_analyzer
```

检查代码格式：

```bash
python -m ruff check \
  tools/phi_boundary_analyzer \
  test/tools/phi_boundary_analyzer
python -m ruff format --check \
  tools/phi_boundary_analyzer \
  test/tools/phi_boundary_analyzer
```

fixture 的 Clang 命令继续使用 `--cuda-host-only -fsyntax-only -nocudalib`。Z3 在 Clang 生成 JSON AST 并完成 IR lowering 后才运行，两者之间没有 CUDA runtime、链接器或 GPU 参与。

### 15.3 Z3 在这里做什么

Z3 不执行 C++，也不运行 CUDA Kernel。它接收类似下面的约束：

```text
input.numel == 0
count == Int2BV(input.numel, 64)
count == 0
```

然后只回答这些条件是否能同时成立。若不能成立，该分支被剪枝；若求解超时或返回 `unknown`，执行器保留 `UNKNOWN` 原因。

机器整数使用位向量是为了模拟 C++ 固定位宽转换，而不是为了模拟 CPU 或 GPU 指令。任务 6 不创建 Tensor 内存、不读取 Tensor 数据、不计算算子输出。

### 15.4 默认预算

| 预算 | 默认值 | 超限后的行为 |
|---|---:|---|
| 最大路径数 | 32 | 保留已探索路径并记录“路径数量预算耗尽” |
| 最大求解器检查 | 128 | 当前路径记录“求解器检查预算耗尽” |
| 单次求解器时间 | 1000 毫秒 | Z3 返回 `unknown` 时保留未知原因 |
| 最大执行步骤 | 1000 | 当前路径记录“执行步数预算耗尽” |
| 最大函数内联深度 | 0 | 普通调用记录“函数内联预算耗尽” |

这些默认值只适合小 fixture。将来扫描真实 PHI 时，必须在报告中记录实际预算，不能改变预算后复用旧分类结果。

### 15.5 输出格式与当前限制

`ExecutionResult.to_dict()` 输出 schema 版本 1，包含路径总数、分支与求解器统计、预算不完整原因，以及每条路径的 seed、约束、返回状态、launch 和 `UNKNOWN` 原因。Z3 表达式使用确定性的 S-expression 文本，结果可以直接交给 `json.dumps()`。

当前没有公开的 `execute` CLI。任务 7 应在加入分类时把解析、lowering、执行预算和分类结果合并为一个报告，避免用户手工拼接中间对象。在该 CLI 完成前，任务 6 的输出接口只用于测试和小范围实验。

## 16. 任务 7 的契约实验环境

### 16.1 依赖与执行边界

任务 7 没有新增 Python 或系统依赖，继续使用：

```text
Python 3.12.13
Clang 20.1.2
z3-solver 4.15.4.0
pytest 9.1.1
ruff 0.16.0
```

测试源码为：

```text
test/tools/phi_boundary_analyzer/fixtures/boundary_contracts.cu
```

该 fixture 使用 `--cuda-host-only -fsyntax-only -nocudalib` 生成 JSON AST。契约检查发生在 Python/Z3 中，不生成 PTX、目标文件或共享库，也不读取 GPU 设备。

### 16.2 复现命令

进入 worktree 并安装第 15.1 节的依赖后运行：

```bash
cd /root/paddlejob/share-storage/gpfs/system-public/lihaoyang08/Paddle-worktrees/phi-boundary-static-analyzer
python -m pytest -q \
  test/tools/phi_boundary_analyzer/test_classify.py
python -m pytest -q \
  test/tools/phi_boundary_analyzer
```

执行提交前格式检查：

```bash
git diff --cached --name-only -z | \
  xargs -0 pre-commit run --files
```

如果任务 7 的新文件尚未暂存，上述命令不会包含它们。可以显式检查本批文件：

```bash
pre-commit run --files \
  _typos.toml \
  tools/phi_boundary_analyzer/contracts.py \
  tools/phi_boundary_analyzer/classify.py \
  tools/phi_boundary_analyzer/domains.py \
  tools/phi_boundary_analyzer/executor.py \
  test/tools/phi_boundary_analyzer/test_classify.py \
  test/tools/phi_boundary_analyzer/fixtures/boundary_contracts.cu
```

### 16.3 当前报告接口

任务 7 提供两个 Python 接口：

```text
evaluate_contracts(execution)
classify_execution(execution)
```

`evaluate_contracts()` 返回可满足违规、契约未知原因和检查点数量；`classify_execution()` 按固定优先级生成四级结果。`ClassificationReport.to_dict()` 可以直接交给 `json.dumps()`。

当前仍没有把 parse、lowering、execute 和 classify 串联成公开 CLI。这项工作应在任务 8 扫描真实源码前完成，否则批量结果缺少统一 recipe、预算和契约版本信息。
