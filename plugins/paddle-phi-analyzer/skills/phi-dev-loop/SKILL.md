---
name: phi-dev-loop
description: 无人值守改进 PaddlePhiAnalyzer。用户说继续开发循环、phi-dev-loop 时使用。
---

# 开发循环

仓库不托管分析循环。本技能托管**开发循环**：用真实算子实现当探针，补通用分析能力，直到该对象能给出可交付的缺陷分析报告。

循环智能体只读磁盘状态、分发子智能体、按卡片分流、要求提交。它不打开算子源码，不改 `src/`。下一轮只认 `docs/dev-loop/STATE.md` 与 `docs/dev-loop/state.json`。

先读 [dispatch.md](references/dispatch.md)（模型分档）和当前状态。停止条件非空则停止，用白话交给人。

对人汇报用日常语言。结论先说人话。

## 每轮

按 `state.json` 的 `phase` 进入，缺省从检查环境开始。一次只做一相，完成后再写状态。

1. **GUARD** — 读 [guards.md](references/guards.md)。环境检查通过、工作区干净、测试门已判定。
2. **HYGIENE** — 门为红时进入。读 [hygiene.md](references/hygiene.md)。一次只修一类，提交后工作区干净。
3. **SELECT** — 无开放案例时进入。读 [select.md](references/select.md)。写出分析对象与案例卡片。
4. **ANALYZE** — 读 [analyze.md](references/analyze.md)。**新开**分析子智能体，走 `analyze-phi-kernel`。交回卡片。
5. **CLASSIFY** — 读 [classify.md](references/classify.md)。只根据卡片分流。证据不足（`UNKNOWN`）不是收口。偶发思路按 [experiment.md](references/experiment.md) 写成建议或停止条件，不把探索写成停留阶段。
6. **REPAIR** — 读 [repair.md](references/repair.md)。**新开**实现子智能体，补一类通用能力或修工具故障。提交后工作区干净，回到分析（再新开分析员）。
7. **IMPLEMENT** — 人已同意 `tips.md` 里某条备忘时进入。读 [implement.md](references/implement.md)。**新开**实现子智能体，一次只实现一条已同意的 tip。提交后工作区干净。分析 cache 默认不开发。
8. **RECORD** — 读 [record.md](references/record.md)。更新已选算子库、案例、迭代说明、状态文件。会话内用白话汇报。

## 一轮完成

- 卡片、`state.json`、`STATE.md` 一致。
- 若改了框架：已单独提交，门禁通过，`git status --short` 为空。
- 对人的汇报已写出，迭代文档已落下。
- 下一相已写入 `phase`。需要等人时停止；否则可立即开下一轮。

## 硬边界

- 分析走已登记步骤；开发循环不规定产品调用顺序。
- 修复只补通用能力。按算子名分支的改动直接丢弃。
- 安全边界、决策记录、验收结果集合、步骤名单被要求删除：停下来等人。
- 介绍只写现在如何使用。一种证据一种格式；不认识的版本直接拒绝。不增加第二套命令入口，不给旧名字留别名。
