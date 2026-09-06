# PaddlePhiAnalyzer Context

PaddlePhiAnalyzer 分析调用方选定的某一个 Paddle 算子实现，并把结果组织成可追溯的证据链。外面的智能体选择下一步，分析引擎负责安全边界、完整性和正式结论。

## Language

**分析助手**:
选择下一步、输入和决策的外部调用者。仓库不规定固定分析流程。
_Avoid_: Explorer（对人说话时）, Executor, planner, workflow runner

**分析任务**:
一次由调用方显式绑定分析对象、验收标准和证据上下文的工作范围。机器标识是 `session`。仓库不提供默认分析对象或验收标准。
_Avoid_: run, job, pipeline

**分析对象**:
由调用方选定的 Paddle 提交、算子名称、后端、内存布局、数据类型、源文件和入口函数确定的那一个算子实现。机器类型是 `KernelTarget`。
_Avoid_: 任意文件或目录作为任务入口

**函数对象**:
在当前任务已授权阅读的源码范围内，由完整名字、签名、模板实参、数据类型、后端和源码位置确定的单个函数或模板实例。它是建模步骤的内部对象，不是新的任务入口。机器类型是 `FunctionTarget`。
_Avoid_: 把它当成新的分析任务

**函数事实记录**:
针对一个精确函数对象的不可改事实，包含来源、直接调用、副作用、完整性和结构化缺口。它描述证据，不替代正式验收。机器标识是 `FunctionModel`。
_Avoid_: inferred call graph, assertion

**可信外部约定**:
来源清楚、适用范围清楚、副作用清楚的外部边界证据。手工或智能体提交的口头说明默认不够格。机器标识是 `Trusted Contract`。
_Avoid_: manual fact, inferred contract

**依赖汇总**:
由多份函数事实记录和适用的可信外部约定聚合出的可追溯依赖摘要。任一未解析调用、冲突、缺失模型或数量上限截断都会使汇总不完整。机器标识是 `Dependency Closure`。
_Avoid_: guessed dependency graph

**允许阅读的源码范围**:
当前任务明确授权读取的源码集合。新加文件必须有来源、理由和数量上限。机器标识是 `scope`。
_Avoid_: project root, workspace scan

**证据记录**:
一份写死不能改的分析结果，带内容身份、来源输入和生成环境。机器标识是 `artifact`。
_Avoid_: bundle, inspection directory, temporary result

**判断**:
由证据支持的观察、推导或证明性陈述，可参与验收；口头解释不具备同等资格。机器标识是 `claim`。
_Avoid_: finding, assertion（当它其实有证据时）

**缺口**:
尚未补上的事实或必须证明的事项。缺口必须留在证据链中，不能被解释为通过。机器标识是 `gap`。
_Avoid_: warning, missing data（当它挡住验收时）

**正式验收**:
根据验收标准里必须证明的事项，对证据链给出正式结果：证出缺陷（`BUG`）、证据不足（`UNKNOWN`）、危险输入被提前拦住（`CLEAN_REJECT`）、这次要证明的事项都闭合了（`SUPPORTED_STATIC`）。机器标识是 `Acceptance`。
_Avoid_: pass, success, confidence score
