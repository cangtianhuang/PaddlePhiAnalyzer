# SELECT

完成条件：磁盘上有一张新的或恢复的开放案例卡片，target 文件可被 `session-create` 读取，`state.json` 指向该 `case_id`；新卡片 `phase=ANALYZE`，恢复的卡片按 `card.next` 设置 `phase`。

不要让模型手写抽样。跑：

```bash
.workspace/venv/bin/python scripts/select_dev_loop_kernel.py --write
```

脚本先把 `next=select` 的开放卡片记为 `skipped`，再恢复其余仍开放、修复次数未满的案例。没有这类卡片时，才从锁定的 Paddle 源扫描具体 `PD_REGISTER_*`，遵守当前 objective 的 applicability，避开 corpus 里已覆盖的身份，优先未出现过的实现形态：`kernels/` 下第一层子目录；直接位于 `kernels/` 的文件共用形态 `kernels`。

`--write` 会写入：

- `docs/dev-loop/work/<case_id>.json`（gitignore）
- `docs/dev-loop/cases/<case_id>.json`
- 更新 `docs/dev-loop/state.json`
- 更新 `docs/dev-loop/corpus.json`（新选核时）

`examples/targets/*` 只是回归样例，不要当作默认分析对象。只有这个算子真正教会一项通用能力时，才由人决定是否放进 examples。

脚本因「符合 objective 的具体注册已全部覆盖」而失败时，写入 `halt`：候选耗尽，等人扩大 objective 或换 Paddle commit。
