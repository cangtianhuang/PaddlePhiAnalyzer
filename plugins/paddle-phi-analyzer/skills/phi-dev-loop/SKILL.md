---
name: phi-dev-loop
description: 无人值守改进 PaddlePhiAnalyzer：选核试错、把 UNKNOWN 推向缺陷报告、补通用能力、整理代码、记录 tip。用户说继续开发循环、选核分析、loop 开发、phi-dev-loop 时使用。
---

# PHI 开发循环

仓库不托管分析循环。本 skill 托管**开发循环**：用真实 PHI Kernel 当探针，补通用分析能力，直到该核能给出可交付的缺陷分析报告。

Loop 智能体只读磁盘状态、分发子智能体、按卡片分流、要求提交。它不打开算子源码，不改 `src/`。下一轮只认 `docs/dev-loop/STATE.md` 与 `docs/dev-loop/state.json`。

先读 [dispatch.md](references/dispatch.md)（模型分档）和当前状态。`halt` 非空则停止，把 halt 用白话交给人。

## 每轮

按 `state.json` 的 `phase` 进入，缺省从 `GUARD` 开始。一次只做一相，完成后再写状态。

1. **GUARD** — 读 [guards.md](references/guards.md)。环境检查通过、工作区干净、红绿门已判定。
2. **HYGIENE** — 门为红时进入。读 [hygiene.md](references/hygiene.md)。一次只修一类，提交后工作区干净。
3. **SELECT** — 无开放案例时进入。读 [select.md](references/select.md)。写出 target 与案例卡片。
4. **ANALYZE** — 读 [analyze.md](references/analyze.md)。**新开**分析子智能体，走 `analyze-phi-kernel`。交回卡片。
5. **CLASSIFY** — 读 [classify.md](references/classify.md)。只根据卡片分流。`UNKNOWN` 不是收口。偶发思路按 [experiment.md](references/experiment.md) 写成 tip 或 `halt`，不把 `EXPERIMENT` 写成停留阶段。
6. **REPAIR** — 读 [repair.md](references/repair.md)。**新开**实现子智能体，补一类通用能力或修工具故障。提交后工作区干净，回到 `ANALYZE`（再新开分析员）。
7. **RECORD** — 读 [record.md](references/record.md)。更新 corpus、案例、迭代说明、`STATE`。会话内用白话汇报。

## 一轮完成

- 卡片、`state.json`、`STATE.md` 一致。
- 若改了框架：已单独提交，门禁通过，`git status --short` 为空。
- 对人的汇报已写出，迭代文档已落下。
- 下一相已写入 `phase`。`halt` 时停止；否则可立即开下一轮。

## 硬边界

- 分析走 Explorer capability；开发循环不规定产品调用顺序。
- 修复只补通用能力。按算子名分支的改动直接丢弃。
- 安全边界、ADR、acceptance 结果集合、capability catalog 删除：进入 `halt`，等人。
- 分析 cache 只作为 tip 记录，本循环不实现。
