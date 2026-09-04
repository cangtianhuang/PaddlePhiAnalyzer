# ANALYZE

完成条件：新开的分析子智能体走完 `analyze-phi-kernel`，案例卡片字段齐全，正式结果或工具故障已记录。

## 分发

读取 `docs/dev-loop/cases/<case_id>.json`。若 `docs/dev-loop/work/<case_id>.json` 不存在，按卡片字段重写该 target 文件。

新开 high 档子智能体。Prompt 只包含：

1. `plugins/paddle-phi-analyzer/skills/analyze-phi-kernel/SKILL.md`（令其自行读取 references）
2. 本案例 target 路径、objective lock、source/profile lock
3. 卡片路径，要求分析结束后回写卡片
4. 下面的推进规则

不要把开发循环全文、整理规则或架构扫描交给分析员。框架刚改过则必须新开，不 resume。

## 推进

产品仍应诚实产出 `UNKNOWN`。对本循环，`UNKNOWN` 表示分析器还没做完，要继续推到可交付报告：`BUG`、`CLEAN_REJECT` 或 `SUPPORTED_STATIC`。

分析员必须用完当前 capability 里、且不越安全边界的恢复义务（扩 scope、function-model、trusted contract、重跑受影响下游）。可用的恢复路径没走完，卡片不算完成。

会话可以 `session-finalize` 一次 `UNKNOWN`，当作证据快照。案例在 corpus 里保持开放。

分析 cache 尚未实现；每次新 session。不要在分析器里偷偷缓存。

## 回写卡片

至少填写：`session_id`、`acceptance`、`gap_classes`、`repair_attempts`（不要自行增加，除非本相修了框架）、建议 `next`。`gap_classes` 用稳定短名，例如 `function-model-missing`、`loop-bound`、`trusted-contract-missing`、`tool-failure`。
