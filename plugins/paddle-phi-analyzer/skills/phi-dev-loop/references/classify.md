# CLASSIFY

完成条件：只根据卡片写出唯一 `next`，写入卡片和 `state.json`。

对照仓库根目录 `docs/dev-loop/card.schema.json`。字段不全则退回 ANALYZE。

## 分流

| 卡片 | `next` |
|---|---|
| `BUG` / `CLEAN_REJECT` / `SUPPORTED_STATIC` | `record`（案例关闭：已有可交付报告） |
| `TOOL_FAILURE` 或崩溃、契约校验失败 | `repair`（修工具） |
| `UNKNOWN`，分析中途中断，安全恢复义务还没走完 | `analyze`（新开分析员，同一卡片） |
| `UNKNOWN`，capability 图已走完，缺口是一类通用能力，且 `repair_attempts` < `max_repair_attempts` | `repair`（只修这一类） |
| `UNKNOWN`，同一 `gap_class` 已修满次数仍在 | `halt`（可能要动 ADR / catalog，等人） |
| 恢复义务越出安全边界（编译、跑 GPU、改 Paddle、猜宏展开） | `halt` |
| 建议按算子名写特例 | 丢弃该修复；追加 tip；卡片 `status=skipped`、`next=select`；然后 SELECT 另选一核 |
| 偶发架构/cache/设计想法，不阻塞 | 旁路写入 tip，再走上面的 `next` |

`UNKNOWN` 不得进入关闭。关闭只发生在三种可交付结果。

一次 `repair` 只带一个 `gap_class`。把它写入 `state.json` 的 `repair_gap_class`。
