# REPAIR

完成条件：一类通用缺口或工具故障已有失败测试并被通用实现修复，门禁通过，单独提交，工作区干净，`repair_attempts` +1，`phase=ANALYZE`。

## 分发

新开 high 档实现子智能体。Prompt 包含：缺口类、相关 schema、当前模块 seam、`tdd` skill、案例卡片。不包含完整分析会话，不包含算子源码全文。

实现约束：

- 先在预先存在的 seam 上写失败测试，再写刚好能过的通用实现。
- 用缺口类和证据形状说话，不用 kernel 名称。
- 文档、plugin skill、`AGENTS.md` 改到与 registry 一致。
- 提交后跑 AGENTS.md 里的开发门禁。
- 一次提交只闭合一类 gap。

提交后 `consecutive_repair_commits` +1。然后 **新开** ANALYZE，同一 `case_id`。
