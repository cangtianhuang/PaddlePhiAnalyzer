# EXPERIMENT

完成条件：至多几条极短 tip 追加到 `docs/dev-loop/tips.md`，或写出 `halt`。主循环的 `next` 与 `phase` 不变，除非 halt。

CLASSIFY 或 RECORD 时若出现偶发思路，作为旁路执行：分析 cache、整体架构、设计改动、新 capability。默认 **不开发**，只留 tip 等人后续决策。不要把 `phase` 写成 `EXPERIMENT`。

## tip 格式

每条一行，以 `- ` 开头：一句话，可执行，不带方案展开。已有相同意思则不重复。

当前已记录、且本循环不得实现的项：

- 分析 cache：按 artifact identity 复用 frontend/modeling 结果，降低重复选核的 Clang 开销。

## halt

出现以下情况则停止整个 loop，等人：

- 要改 ADR、acceptance 允许的结果集合、或删 capability catalog 项
- 要破安全边界
- 不改产品契约就无法再推进当前缺口类

halt 理由写入 `state.json` 的 `halt` 和 `STATE.md`，用白话。
