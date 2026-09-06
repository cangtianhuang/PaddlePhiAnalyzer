# 分析示例

这些文件是命令示例和回归样例，不是默认值，也不会被工具自动发现。每次新建分析任务，调用方都必须选定源码版本锁定、分析对象、编译环境锁定，以及一份或多份验收标准锁定。

`load-gpu-float` 是 `phi::LoadKernel` 的回归样例。它不限制分析对象模型，也不限制验收器；另一个对象只要匹配对应验收标准，也可以使用。

新建任务示例：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool session-create \
  --source-lock configs/paddle-source.lock.json \
  --target examples/targets/load-gpu-float.json \
  --profile-lock configs/header-profile.lock.json \
  --objective-lock examples/objectives/boundary-safety-v1.json \
  --project-root .
```

多个 `--objective-lock` 会把多份验收标准绑定到同一次不可改的任务上。
