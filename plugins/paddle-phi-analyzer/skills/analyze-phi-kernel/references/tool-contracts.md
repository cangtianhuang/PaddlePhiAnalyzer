# Agent 工具接口

## 调用方式

在仓库根目录执行：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool <command> [arguments]
```

包装脚本调用仓库中的 Python 包。只有 Plugin 目录不在源码仓库内时，才设置 `PADDLE_PHI_ANALYZER_ROOT`。

成功时向 stdout 写一个 JSON 对象并返回 0。工具失败时向 stderr 写一个 JSON 错误对象并返回 2。参数格式本身错误时可能输出 argparse 文本，因为此时还没有形成有效的工具调用。

## 通用外层结构

运行工具返回：

```json
{
  "schema_version": 1,
  "tool": "run-status",
  "tool_version": "0.1.4",
  "run_id": "...",
  "target_id": "load-gpu-float",
  "paddle_commit": "...",
  "status": "ok",
  "data": {},
  "diagnostics": [],
  "next_allowed_tools": [],
  "evidence_id": null
}
```

机器可读定义位于：

- `schemas/phi-boundary/tool-result-v1.schema.json`
- `schemas/phi-boundary/run-record-v1.schema.json`
- `schemas/phi-boundary/header-profile-lock-v1.schema.json`
- `schemas/phi-boundary/build-manifest-v1.schema.json`
- `schemas/phi-boundary/source-manifest-v1.schema.json`

只有跨运行查询，或在读取运行前发生错误时，`run_id`、`target_id` 和 `paddle_commit` 才能为 null。

`evidence_id` 是证据内容按固定 JSON 格式计算出的 SHA256 编号，计算时不包含编号字段本身。只读发现、状态查询和错误没有证据，因此该字段为 null。不能编造证据编号，也不能把证据复制到另一个运行。

## 命令

### 列出运行

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-list --project-root .
```

返回按创建时间排列的 `data.runs`。必须先执行该命令，以便恢复已有运行。

损坏或未完成的运行目录会出现在 `diagnostics` 中，外层 `status` 为 `blocked`。此时 `run-create` 会拒绝继续，避免新运行掩盖旧上下文；应先检查该目录，而不是由 Agent 自动删除。

### 创建运行

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-create \
  --source-lock configs/paddle-source.lock.json \
  --target configs/analysis-target.json \
  --project-root .
```

该命令保存两个配置的哈希，并创建：

```text
.workspace/runs/<run-id>/
  run.json
  events.jsonl
  evidence/
```

初始状态为 `CREATED`。创建运行不代表 Paddle 工作区已经通过检查。

相同配置哈希、目标和 commit 已有运行时，命令拒绝重复创建并返回已有 `run_id`。先使用 `run-status` 恢复；并发创建也只会成功一次。

### 查询状态

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-status \
  --run-id <run-id> \
  --project-root .
```

该命令不修改状态。只能根据 `next_allowed_tools` 选择下一步，不能仅根据文档推测尚未开放的工具。

`data.integrity=verified` 表示当前配置哈希、目标和 commit、证据内容编号、证据归属、事件顺序及最终状态一致。`evidence_count` 和 `event_count` 应相同。任何一项不一致都会返回错误，不得绕过或自动修补。

运行工具返回错误时，`next_allowed_tools` 只引导回 `run-list`，由外部 Agent 重新发现真实状态。

### 检查目标

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-target-check \
  --run-id <run-id> \
  --project-root .
```

该命令检查配置哈希、官方仓库地址、分支、commit、浅 clone 状态、Paddle 工作树、源码文件，以及唯一注册和入口匹配。成功后进入 `TARGET_VERIFIED` 并写入不可变证据。重复执行不会重复写状态事件，但会重新检查当前 Paddle 工作树。

### 准备编译资料

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-build-prepare \
  --run-id <run-id> \
  --project-root .
```

该命令在 `TARGET_VERIFIED`、`BUILD_READY` 或 `SOURCE_READY` 状态运行。它从固定 commit 的 `framework.proto` 生成当前目标缺少的头文件，并在运行目录写入最小编译记录、profile 信息和输入/产物哈希。它不调用 Clang、NVCC、CMake 或 Ninja，不生成目标文件，也不修改 Paddle。

成功后进入 `BUILD_READY`。重复执行会重新核对已有资料；文件、源码、proto、profile 或 commit 发生变化时返回错误，不会覆盖旧资料。

生成目录：

```text
.workspace/runs/<run-id>/build/
  generated/
  compile_commands.json
  build.ninja
  .phi-boundary-build-commit
  build-manifest.json
```

### 读取入口源码

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-source-read \
  --run-id <run-id> \
  --project-root .
```

该命令只在 `BUILD_READY` 或 `SOURCE_READY` 状态运行。它使用构建资料中的规范化 Clang 命令，读取目标入口的结构化 AST；同时保存解析记录、Clang 诊断和所有输入/产物哈希。它不生成目标文件、不链接、不运行 GPU。

成功后进入 `SOURCE_READY`。旧 `parse` 命令仍不是正式运行工具，不能替代该命令。

## 当前状态机

```text
CREATED -> TARGET_VERIFIED -> BUILD_READY -> SOURCE_READY
```

创建运行后只允许 `run-target-check`。到达 `TARGET_VERIFIED` 后允许目标复查和 `run-build-prepare`。到达 `BUILD_READY` 后允许 `run-source-read`。到达 `SOURCE_READY` 后可以复查前置资料，但输入、路径、分类和报告工具尚未开放，外部 Agent 必须停止。

## 旧命令

`inventory`、`target-check` 和 `parse` 早于运行状态接口，目前只用于开发和局部调试。它们的输出不是正式运行证据，外部 Agent 不能用它们绕过缺失的运行工具。
