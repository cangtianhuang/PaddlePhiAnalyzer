# 首次进入

完成条件：已用白话说明本项目做什么、列出可用工作流和怎么启动，并询问下一步。用户已给出明确任务时跳过本文，直接走对应 skill。

## 对用户说什么

PaddlePhiAnalyzer 是给智能体用的只读静态分析器。它分析调用方选定的某一个 Paddle PHI Kernel：入口、边界契约、有限路径和证明义务。分析器自己不编译、不跑 GPU、不改 Paddle 源码。Explorer 选择下一步能力，runtime 负责证据、完整性和验收。

正式结果只有四种：`BUG`（证出缺陷）、`CLEAN_REJECT`（危险输入被提前拒绝）、`SUPPORTED_STATIC`（声明范围内义务闭合）、`UNKNOWN`（证据还不够）。`UNKNOWN` 对产品是诚实结论；开发循环会继续补通用能力，直到能给出可交付报告。

当前常用工作流：

1. **分析一个已选定的 Kernel**  
   用户给出 target（或同意用某个夹具）时使用。走
   `plugins/paddle-phi-analyzer/skills/analyze-phi-kernel/SKILL.md`。  
   先检查环境：`scripts/bootstrap-agent-environment.sh --check`，再
   `session-create`（必须显式传入 source lock、target、profile lock、objective lock）。  
   `examples/targets/load-gpu-float.json` 只是回归夹具，不是默认分析对象。

2. **无人值守改进分析器**  
   用户说继续开发循环、选核试错、开始 loop 时使用。走
   `plugins/paddle-phi-analyzer/skills/phi-dev-loop/SKILL.md`。  
   下一轮只读 `docs/dev-loop/STATE.md`。循环会选核、分析、把 `UNKNOWN` 推向缺陷报告，并按需补通用能力。

3. **只是了解仓库**  
   架构索引：`docs/architecture/README.md`。领域词表：`CONTEXT.md`。开发环境：`docs/architecture/development-environment.md`。

介绍结束时问一句：要分析某个核、启动开发循环，还是先看文档。未选定之前不要创建 session，也不要改代码。
