# PaddlePhiAnalyzer Context

PaddlePhiAnalyzer 分析调用方显式选择的 Paddle commit 中的 PHI Kernel，并把分析结果组织为可追溯的证据链。Explorer 选择分析能力，Runtime 负责边界、完整性和结论门禁。

## Language

**Explorer**:
选择分析能力、输入和决策的外部调用者。Explorer 不等同于固定的分析流程编排器。
_Avoid_: Executor, planner, workflow runner

**Session**:
一次由调用方显式绑定 KernelTarget、objective 和证据上下文的分析范围。Session 的生命周期、scope 和事件图共同约束一次分析的身份；仓库不提供默认 target 或 objective。
_Avoid_: run, job, pipeline

**KernelTarget**:
由调用方选定的 Paddle commit、Kernel 名称、backend、layout、dtype、source 和 entry 确定的分析对象。
_Avoid_: generic target, file target, directory target

**FunctionTarget**:
在 KernelTarget 已授权的 scope 内，由 qualified name、完整签名、模板实参、dtype、backend 和 source location 确定的单个函数或模板实例。它是建模 capability 的内部分析对象，不是新的 session 入口。
_Avoid_: generic session target, kernel-specific target

**FunctionModel**:
针对一个精确 FunctionTarget 的不可变事实记录，包含来源、直接调用、effects、完整性和结构化 gaps。它描述证据，不替代 acceptance。
_Avoid_: inferred call graph, assertion

**Trusted Contract**:
具有完整来源、适用范围和 effects 的 `observed` 或 `derived` 外部边界证据。手工或 agent 提交的 assertion 默认不具备该 authority。
_Avoid_: manual fact, inferred contract

**Dependency Closure**:
由多个 FunctionModel 和适用的 Trusted Contract 聚合出的可追溯依赖摘要。任一未解析调用、冲突、缺失模型或预算截断都会使 closure 不完整。
_Avoid_: guessed dependency graph

**Scope**:
Session 当前明确授权读取的源码集合。新增源码必须有来源、理由和预算。
_Avoid_: project root, workspace scan

**Artifact**:
不可变的分析证据节点，包含内容身份、来源输入和生成环境等 lineage 信息。
_Avoid_: bundle, inspection directory, temporary result

**Claim**:
由证据支持的观察、推导或证明性陈述，可参与 acceptance；解释性断言不具备同等证据权威。
_Avoid_: finding, assertion (when evidence-backed)

**Gap**:
尚未闭合的事实或证明义务。Gap 必须保留在证据链中，不能被解释为通过。
_Avoid_: warning, missing data (when it blocks an objective)

**Acceptance**:
根据 objective 的 proof obligations 对证据链给出的正式结果，包括 `BUG`、`UNKNOWN`、`CLEAN_REJECT` 和 `SUPPORTED_STATIC`。
_Avoid_: pass, success, confidence score

**Generic target**:
旧的任意文件或目录分析对象，已不属于本产品范围。
_Avoid_: KernelTarget
