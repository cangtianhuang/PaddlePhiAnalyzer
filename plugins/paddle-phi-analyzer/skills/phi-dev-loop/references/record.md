# RECORD

完成条件：corpus、案例、`state.json`、`STATE.md`、迭代文档一致；会话内已用白话汇报。

## 更新

- `docs/dev-loop/corpus.json`：写入或更新该核的身份、acceptance、gap_classes、status（仅 `BUG` / `CLEAN_REJECT` / `SUPPORTED_STATIC` 可 `closed`；按算子名写特例的案例为 `skipped`，不是关闭）。
- 案例卡片保持为该核的最新摘要。
- `docs/dev-loop/iterations/` 新增一篇短文，文件名 `<日期>-<case_id>.md`。
- `STATE.md` 用几行人话描述当前相、当前核、halt、下一件该做的事。
- 关闭案例时 `analyze_rounds_since_hygiene` +1；`phase=GUARD`。halt 时 `phase=GUARD` 且保留 `halt`。

## 对人说

不用黑话。说明：

1. 选了哪个核、为什么选。
2. 分析得到什么正式结果（缺陷 / 通过 / 证据不足仍在推 / 工具坏了）。
3. 框架因此改了什么，或为什么没改。
4. 代码是否比上一轮更直。
5. 下一轮磁盘上已经写好的状态。

然后可以清空会话。下一轮只读 `STATE.md` 与 `state.json`。
