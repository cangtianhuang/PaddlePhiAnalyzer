# 开发环境

工具统一使用 workspace 中的 Python、Clang、protoc 和 CUDA headers。进入仓库后执行：

```bash
source /root/.venv-lihaoyang08/bin/activate
scripts/bootstrap-analysis-environment.sh --check
```

必要时使用：

```bash
scripts/bootstrap-analysis-environment.sh --install
```

环境锁定在 `configs/workspace-environment.json`，header profile 锁定在
`configs/header-profile.lock.json`。Paddle clone 位于 `.workspace/paddle/`，只读使用；
不编译、链接或运行 Paddle，不运行 NVCC/GPU，不修改 CUDA driver。

Plugin 包装器：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool --help
```

包装器只选择 workspace Python 并调用仓库 CLI。session 固定 target、commit、profile 和
环境 fingerprint；artifact 内容和 manifest 变化会被 lineage 校验拒绝。`.workspace`
中的 `paddle`、`toolchain`、`venv` 和环境元数据是环境，不属于可清理的分析结果。

修改代码后执行：

```bash
python -m pytest -q tests
python -m ruff check src/paddle_phi_analyzer tests
python -m ruff format --check src/paddle_phi_analyzer tests
python -m compileall -q src/paddle_phi_analyzer tests
```
