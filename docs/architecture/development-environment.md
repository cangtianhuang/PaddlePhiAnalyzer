# 开发环境

Agent 使用项目 workspace 中唯一的 Python venv，以及锁定的 Clang、protoc 和 CUDA headers。进入仓库后执行：

```bash
scripts/bootstrap-agent-environment.sh --check
source .workspace/venv/bin/activate
source scripts/workspace-env.sh
```

必要时使用：

```bash
scripts/bootstrap-agent-environment.sh --install
```

独立 uv 安装在 `.workspace/uv/uv`，依赖由 `pyproject.toml` 和 `uv.lock` 锁定，唯一 Python
环境是 `.workspace/venv`。环境锁定在 `configs/workspace-environment.json`，header profile 锁定在
`configs/header-profile.lock.json`。Paddle clone 位于 `.workspace/paddle/`，只读使用；
不编译、链接或运行 Paddle，不运行 NVCC/GPU，不修改 CUDA driver。

Plugin 包装器：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool --help
```

包装器只选择 workspace Python 并调用仓库 CLI。session 固定 target、commit、profile 和
环境 fingerprint；artifact 内容和 manifest 变化会被 lineage 校验拒绝。`.workspace`
中的 `paddle`、`toolchain`、`venv` 和环境元数据是环境，不属于可清理的分析结果。

改进分析器本身时走开发循环 skill
`plugins/paddle-phi-analyzer/skills/phi-dev-loop/SKILL.md`，不要把分析循环写进
runtime。

修改代码后执行：

```bash
source scripts/workspace-env.sh
.workspace/venv/bin/python -m pytest -q tests
.workspace/venv/bin/python -m ruff check src/paddle_phi_analyzer tests
.workspace/venv/bin/python -m ruff format --check src/paddle_phi_analyzer tests
.workspace/venv/bin/python -m compileall -q src/paddle_phi_analyzer tests
```

`frontend`/`modeling` 的 AST 测试和 capability smoke 会读取 `PADDLE_PHI_CLANG`、
`PADDLE_PHI_PROTOC` 与 `CUDA_HOME`。未加载 `scripts/workspace-env.sh` 时，工具查找会
退回当前目录或宿主机的 `clang++`，可能把环境配置错误误报为分析失败；因此所有测试、
CLI smoke 和报告重跑都必须在同一 shell 中先执行环境检查并 source 该脚本。
