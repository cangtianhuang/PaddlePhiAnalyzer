# HYGIENE

完成条件：本轮只消除一类卫生红门（见 guards.md 的 hygiene 类；toolchain / 环境失败是 halt，不在本相），已提交，工作区干净，门变绿或剩下的红与本类无关。

一次只选一类，按这个顺序：

1. 删死代码、过时入口、薄转发、未再注册的 schema。
2. 让文档、skill、`AGENTS.md` 与 registry 一致，去掉历史包袱。
3. 只有刚被本轮分析踩痛的模块才加深。词汇用 codebase-design：深模块、删除测试、薄封装。不要跑 improve-codebase-architecture 的全量候选修复。

提交后把 `analyze_rounds_since_hygiene` 置 0。然后回到 GUARD。
