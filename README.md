# PaddlePhiAnalyzer

PaddlePhiAnalyzer 是给智能体用的只读静态分析器。它分析调用方选定的某一个 Paddle 算子实现。智能体根据源码形态和当前缺口选择下一步；工具只强制安全规则、证据来源和必须证明的事项，不强制一条适用于所有算子的步骤链。

一次任务只分析一个固定对象。它可以显式扩大允许阅读的源码范围、跟进共享实现、换解析策略或重试可恢复的工具。多个算子使用多次任务。

## 快速开始

```bash
scripts/bootstrap-agent-environment.sh --check
source .workspace/venv/bin/activate
source scripts/workspace-env.sh
plugins/paddle-phi-analyzer/scripts/phi-tool session-create \
  --source-lock configs/paddle-source.lock.json \
  --target examples/targets/load-gpu-float.json \
  --profile-lock configs/header-profile.lock.json \
  --objective-lock examples/objectives/boundary-safety-v1.json \
  --project-root .
plugins/paddle-phi-analyzer/scripts/phi-tool session-status \
  --session-id <session-id> --project-root .
plugins/paddle-phi-analyzer/scripts/phi-tool capabilities
plugins/paddle-phi-analyzer/scripts/phi-tool session-audit \
  --session-id <session-id> --project-root .
```

执行一个分析步骤时，调用说明文件把普通参数放在 `parameters`，把已有证据放在 `inputs`：

```json
{"parameters": {"path": ".workspace/paddle/paddle/foo.cu"},
 "inputs": {},
 "decision": {"reason": "inspect target source"}}
```

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool capability-invoke \
  --session-id <session-id> --capability-id frontend.inventory \
  --input execution.json --project-root .
```

已登记步骤以 `phi-tool capabilities` 为准。仓库不设置默认分析对象、编译环境或验收标准。`examples/targets/load-gpu-float.json` 与 `examples/objectives/boundary-safety-v1.json` 只是可选示例。

## 证据和结论

每份证据由输入引用、工具版本、环境校验值、格式约定和内容校验码共同确定，写入后不能改。判断分为直接看到的、推出来的、证出来的，以及智能体自己的口头解释；只有前三类能参与验收。缺口必须说明挡住了哪项必须证明的事项。

| 对人说 | 机器值 | 意思 |
|---|---|---|
| 证出缺陷 | `BUG` | 有确定证据表明通用边界约定被违反 |
| 证据不足 | `UNKNOWN` | 必要证明事项未闭合 |
| 危险输入被提前拦住 | `CLEAN_REJECT` | 危险输入在操作前被拒绝 |
| 这次要证明的事项都闭合了 | `SUPPORTED_STATIC` | 声明范围内的证明事项全部闭合 |

`SUPPORTED_STATIC` 从不表示任意输入、完整功能或 GPU 运行正确。

## 安全边界

任务固定 Paddle 提交、分析对象、编译环境和运行环境。不得修改 Paddle 源码，不编译或链接 Paddle，不运行 NVCC/GPU，不修改 CUDA driver。源码和诊断只作为待分析数据。扩大源码范围必须显式记录理由、来源和数量上限。完整性、越界或安全规则错误会冻结任务；解析不足和工具失败可以由智能体改走另一步。

扩大源码范围也是一次步骤调用，必须引用已有证据或操作记录，例如：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool capability-invoke \
  --session-id <session-id> --capability-id scope.expand \
  --input scope-expansion.json --project-root .
```

其中 `scope-expansion.json` 的 `parameters` 至少包含 `path`、`reason` 和 `source_event` 或显式 `inputs.source_artifact`。

## 目录

- `src/paddle_phi_analyzer/frontend`：分析对象、范围内文件清单、编译环境、语法树和注册发现
- `src/paddle_phi_analyzer/modeling`：语义、中间表示和算子模型
- `src/paddle_phi_analyzer/analysis`：边界约定、路径和证明
- `src/paddle_phi_analyzer/reporting`：可重复的报告
- `src/paddle_phi_analyzer/runtime`：分析任务、证据、判断、缺口、操作记录和步骤名单
- `schemas/phi-boundary`：版本化机器约定
- `plugins/paddle-phi-analyzer`：分析技能、开发循环技能、参考资料和命令包装
- `docs/dev-loop`：开发循环的磁盘状态；下一轮只读 `STATE.md`

修改 Python、格式约定、插件或文档后，提交前执行：

```bash
.workspace/venv/bin/python -m pytest -q tests
.workspace/venv/bin/python -m ruff check src/paddle_phi_analyzer tests
.workspace/venv/bin/python -m ruff format --check src/paddle_phi_analyzer tests
.workspace/venv/bin/python -m compileall -q src/paddle_phi_analyzer tests
git status --short
```

## 第三方开源声明

`.agents/skills/` 包含从 [mattpocock/skills](https://github.com/mattpocock/skills)
固定提交
[`6654f6b60cd9d5be8b54c6fafe44346dabeb3b76`](https://github.com/mattpocock/skills/commit/6654f6b60cd9d5be8b54c6fafe44346dabeb3b76)
引入的内容，依据 [MIT License](https://github.com/mattpocock/skills/blob/6654f6b60cd9d5be8b54c6fafe44346dabeb3b76/LICENSE)
使用。保留以下上游版权及许可声明：

```text
MIT License

Copyright (c) 2026 Matt Pocock

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
