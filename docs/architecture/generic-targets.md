# 通用目标与文件清单

PaddlePhiAnalyzer 将分析对象分为 `file`、`directory` 和 `kernel` 三种目标。
目标描述位于 `frontend.target`，任意文件或目录可以先通过 `inventory` 工具生成
确定性输入，再由语言前端和规则包继续分析。

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool inventory \
  --project-root . \
  --path <file-or-directory>
```

清单会记录项目内相对路径、语言标签、大小、SHA256、文本行数、MIME 类型，以及
文件数量/字节预算是否耗尽。遍历不跟随符号链接目录，并跳过 Git 和工具缓存目录。
目标路径必须位于项目根目录内；超出预算返回 `status=blocked`，已经收集的条目和
诊断仍保留。

`inventory` 只负责确定性文件事实，不把文件内容直接当成安全结论。对未知语言、
二进制或无法解析的文件，后续前端必须记录 `UNKNOWN` 或明确的不支持项。Kernel
目标仍通过现有单 Kernel 状态机处理，`LoadKernel` 是当前回归规则。
