# 核心分析规范

核心分析回答固定 target 在空输入、超大输入、整数边界、内存大小和 GPU 启动配置上的
可证事实。Explorer 可以根据实现形态选择工具和探索顺序，但正式结论必须由 artifact
和 proof obligations 支持。

## 固定身份

session 绑定一个 target、Paddle commit、源码配置和 header profile。目标变化、版本变化
或 profile 变化必须创建新 session。共享实现可以加入当前 scope，但不会自动成为另一个
target。

## 事实与缺口

需要记录入口映射、输入和 dtype、shape/bytes/offset、整数转换、分支条件、内存操作、
第三方调用和 launch 配置。无法解析的宏、模板、重载、动态调用、外部实现和路径预算
必须生成 gap，不得用函数名或文本猜测补齐。

## 边界契约与路径

契约按输入、shape、bytes、offset、dtype、cast、内存和 launch 分类，并保存源码位置和
观察状态。符号求解只表示约束 `sat`/`unsat`/`unknown`；`sat` 不表示安全。循环上界、
未解析表达式、未知契约和路径预算均是 blocker。

## 结果

- `BUG`：确定性 claim 证明存在合法输入可到达通用契约违反。
- `UNKNOWN`：存在未闭合义务、未建模依赖或未覆盖路径。
- `CLEAN_REJECT`：危险输入在危险操作前被返回或报错。
- `SUPPORTED_STATIC`：声明范围内全部义务闭合；不表示完整功能正确。

报告必须保留所有相关 gap、输入条件、路径、artifact refs、源码位置和复现信息。
Explorer 的自然语言说明不能删除或改写这些资料。
