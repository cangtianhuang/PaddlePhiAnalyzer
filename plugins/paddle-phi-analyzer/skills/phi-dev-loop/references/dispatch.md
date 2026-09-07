# 分发

完成条件：每个子智能体的 prompt 必须写出所用档位 `low` / `mid` / `high`。Loop 智能体按下面的任务表选档。

Loop 智能体把工作交给子智能体。分析与修复必须新开，不 resume 刚改过框架的分析员。

## 模型分档

按任务难度选档。主机若能设模型或推理强度，按档设置；不能设则仍分发，prompt 里写明档位。

| 档 | 何时 | 主机提示 |
|---|---|---|
| `low` | 跑命令、跑选核脚本、读大量文件、写卡片/迭代说明、追加 tip | 最便宜的模型；推理强度最低 |
| `mid` | 对照卡片分流、删死代码、对齐文档 | 默认模型 |
| `high` | Explorer 分析、补通用能力、加深模块、halt 级设计 | 最强可用模型 |

Grok Build 若只能在 `grok-4.5` / `grok-4.6` 中选：`low` 用 `grok-4.5`，`mid` 省略以继承，`high` 用 `grok-4.6`。

## 任务 → 档

| 任务 | 档 | 子智能体读什么 | 交回 |
|---|---|---|---|
| GUARD | `low` | guards.md | 红绿表 |
| SELECT | `low` | select.md；只跑脚本 | 案例卡片路径 |
| ANALYZE | `high` | analyze-phi-kernel + 卡片 | 填好的卡片 |
| CLASSIFY | `mid` | classify.md + 卡片 | `next` |
| REPAIR | `high` | repair.md、tdd、相关 schema | 提交哈希、缺口类 |
| IMPLEMENT | `high` | implement.md、tdd、相关 schema | 提交哈希、已实现的 tip |
| HYGIENE 删除/文档 | `mid` | hygiene.md | 提交哈希 |
| HYGIENE 加深模块 | `high` | hygiene.md、codebase-design | 提交哈希 |
| EXPERIMENT | `low` | experiment.md | 0..n 条 tip，或 halt |
| RECORD | `low` | record.md | 更新后的 STATE |

Prompt 只粘贴该相 reference。不要把本循环全文塞进子智能体。

子智能体的唯一交付物是磁盘上的卡片、tip、提交或 STATE。Loop 智能体根据这些分流，不重读分析 artifact。
