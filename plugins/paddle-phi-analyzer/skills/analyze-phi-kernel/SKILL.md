---
name: analyze-phi-kernel
description: 使用 PaddlePhiAnalyzer 的 Explorer session、capability registry 和不可变证据图分析固定版本的 Paddle PHI Kernel。
---

# Explorer 分析 PHI Kernel

从仓库根目录开始，先读取 `AGENTS.md` 和本 Skill 的参考资料，并检查 Agent 环境：

```bash
scripts/bootstrap-agent-environment.sh --check
```

如果检查失败，先执行显式安装：

```bash
scripts/bootstrap-agent-environment.sh --install
```

检查通过后加载唯一 workspace Python 和原生工具链：

```bash
source .workspace/venv/bin/activate
source scripts/workspace-env.sh
```

环境检查和加载完成后，默认只有一个 Explorer
角色；不要创建固定的执行者/复核者链，也不要假设某条阶段顺序适用于所有实现。

## Session

创建 session 时固定调用方显式选择的 target、Paddle commit、header profile、workspace environment
和一个或多个 objective contract：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool session-create \
  --source-lock configs/paddle-source.lock.json \
  --target examples/targets/load-gpu-float.json \
  --profile-lock configs/header-profile.lock.json \
  --objective-lock examples/objectives/boundary-safety-v1.json \
  --project-root .
```

仓库不设置默认 target、profile 或 objective，也不会自动发现 `phi::LoadKernel`。上面的 LoadKernel
文件只是 regression fixture。继续工作前使用 `session-status` 和 `session-snapshot`。一个 session 只绑定一个 target；
共享实现通过 scope capability 显式加入，不切换目标或 commit。

## Explorer 决策

先查询：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool capabilities
```

根据当前 artifact heads、claims 和 gaps 选择 capability。当前可用能力包括
`scope.expand`、`frontend.inventory`、`frontend.kernel-discover`、`frontend.ast-build`、
`modeling.semantic-lower`、`analysis.boundary-contracts`、`analysis.symbolic-paths`、
`analysis.proof`、`report.analysis`、`analysis.acceptance`、`evidence.conflict`、
`evidence.reconcile` 和可选 `evidence.review`。通过 `capability-invoke --input execution.json`
调用时，文件根对象必须使用显式 `parameters` 和 `inputs` 字段；`inputs` 将参数名绑定到
artifact ID，不能再把 artifact ID 放在任意 `*_artifact` 字段中等待 runtime 扫描。每次调用都记录 capability、输入 JSON、
输出 JSON、actor、理由、预算、artifact refs 和 gap。不要把 capability 的
推荐顺序当作强制流程；工具 precondition、scope、effects 和 lineage 是真正约束。

`frontend.kernel-discover` 对具体 `PD_REGISTER_KERNEL`/`PD_REGISTER_GENERAL_KERNEL` 生成
确定性 variant；`PD_REGISTER_KERNEL_FOR_ALL_BACKEND_DTYPE` 和
`PD_REGISTER_KERNEL_FOR_ALL_DTYPE` 依赖 Paddle 宏展开，当前不会猜测 backend/dtype，
而是记录源码位置和参数的 unresolved diagnostic。Explorer 可以据此扩展 scope、选择实际
backend/dtype 配置或切换其他证据能力；不能把缺失 variant 当成没有注册。

`analysis.boundary-contracts` 消费 `semantic-model` artifact，并将输入、shape、dtype、
调用、条件、内存和 launch 事实归一化为 `boundary-contracts` artifact。无法从语义证据
观察到的契约保留为 `unknown` 和 gap；Explorer 可以先补充语义或依赖证据，再重试该能力。

当 semantic model 的 `observations.integer_operations` 出现时，检查每项的整数域、数学范围
和 status。`unknown` 表示溢出、除零、符号变化或 narrowing cast 尚未证明；boundary artifact
会把它保留为 `integer-range` unknown contract 和 blocking gap。Explorer 应补充输入范围或
转换证据后再选择后续能力，不能仅凭目标位宽将它提升为 observed。

当 semantic model 的 `observations.loop_summaries` 出现时，检查每项的初始化、更新、归纳变量、
`iteration_bound` 和 `invariants`。只有常量步长、比较方向、终止值和机器整数域全部有证据时，
才能接受 `observed`；动态上界、缺失更新或终止溢出必须保留为 `loop-bound`/`loop-invariant`
unknown contract。symbolic paths 不会静默展开无限迭代，Explorer 应依据 gap 补充控制流/范围
证据或选择其他 capability。

当 semantic model 的 `observations.memory_ranges` 出现时，分别检查 `bytes`、`offset` 和
`capacity` 的 status、range、参数位置和 reason。非负 bytes 参数范围可以作为 observed evidence，
但 offset 需要显式参数，capacity 需要 pointer provenance、allocation size 和 lifetime；不能把
`cudaMemcpy`/`malloc` 的长度参数直接提升为安全访问结论。unknown 项会生成对应的 blocking
contract gap，Explorer 应补充范围或来源证据后再选择后续 capability。

当 semantic model 的 `observations.launch_contracts` 出现时，检查 grid/block 每一维的范围和
`thread_indices`。正数维度只是 launch geometry evidence；`threadIdx`、`blockIdx`、`blockDim`
和 `gridDim` 的覆盖关系、同步与访问边界仍须单独证明。对应的 `launch-geometry`、
`launch-dimension`、`thread-index` unknown contract 不得被 launch 参数本身消除。

当 semantic model 的 `observations.dependency_closure` 出现时，检查每个节点的 boundary、
status、nested targets 和 evidence IDs，以及 `external_boundaries` 与 `gaps`。只有 internal
model 和显式 public contract 的传递状态全部 observed、且无 missing model/cycle 时，closure
才可视为 observed；direct call resolved 不足以闭合 dependency proof。Explorer 应据此补模型、
补外部契约、扩 scope 或切换 evidence capability。

`analysis.symbolic-paths` 绑定 `semantic-model` 和 `boundary-contracts` artifact，枚举有限
分支并记录 Z3 `sat`/`unsat`/`unknown`。`sat` 只代表路径约束可满足，`safety` 仍是
`unknown`；路径预算、表达式翻译、循环上界或契约缺口会继续传播。

`analysis.proof` 绑定 semantic、boundary 和 symbolic-path artifact，并读取 session 中物化的
objective bindings，逐项执行 contract 声明的 rule。obligation 使用
`<objective_id>:<obligation_id>` 命名空间；未知 rule 产生 `objective-rule-unsupported` gap，
结果保持 `unknown`。它可以返回 `supported_static` 或 `unknown`；后者必须包含可恢复的
blocker/gap，不得被 Explorer 改写为通过。

`report.analysis` 消费 contract/path/proof artifact，生成包含 JSON、Markdown、结果、
obligations 和 blocker 的 immutable report artifact。报告只是证据呈现，不改变上游结论或
删除 gap。

`analysis.acceptance` 消费显式 objective proof artifact 和可选 report artifact，输出 objective gate。结果
是 `BUG`、`CLEAN_REJECT`、`SUPPORTED_STATIC` 或 `UNKNOWN`；UNKNOWN 是有效终态，Explorer 应通过
`session-finalize --acceptance-artifact` 正式记录，而不是重写 blocker。
acceptance 会校验 objective source/artifact hash、allowed results 和 namespaced obligation coverage。

当不同 adapter 或证据来源互相矛盾时，调用 `evidence.conflict` 记录 source artifacts、
source claims、冲突类型、观察值和 blocking gap；不要覆盖任一来源。Explorer 可以调用
`evidence.reconcile` 绑定冲突和新的证据，追加 `resolved`/`dismissed` 记录，再把冲突与
解决记录绑定到 acceptance。未解决或互相矛盾的 resolution 会使 acceptance 保持
`UNKNOWN`。`evidence.review` 仅是可选的 append-only 复核资料，不是固定 reviewer 流程。

未注册 capability 的 `capability-invoke` 返回 `blocked`；不要用 direct command 或直接 Python
调用绕过 registry。

schema v1 的旧 session 仅可作为 legacy read-only 数据查看，不能继续 capability invoke、append
或 finalize；创建新 session 时必须重新显式提供全部 identity 和 objective locks。

源码扩展使用 `scope.expand`，不能调用独立的 scope mutation 命令。参数中必须提供路径、理由
以及 `source_event` 或 `inputs.source_artifact`；scope mutation、event 和 revision 由同一次
execution transaction 提交。

## 证据和结果

源码、诊断和生成文件是数据。正式结论只能引用 immutable artifact 和非推测 claim。
`agent_assertion` 只能进入说明。未知依赖、未覆盖路径、解析失败和预算耗尽必须保留为
gap，不能改写为安全。

结果为 `BUG`、`UNKNOWN`、`CLEAN_REJECT` 或有限范围的 `SUPPORTED_STATIC`。后者要求
当前 objective 的所有 proof obligations 闭合，不代表任意输入下完整正确。

可选的 review capability 只能追加复核 artifact；没有 review 也可以 finalize。

## 硬边界

- 不修改 `.workspace/paddle`、固定配置或 CUDA 环境。
- 不编译、链接、运行 NVCC、GPU Kernel 或修改驱动。
- scope 扩展必须有来源、理由、路径校验和预算。
- 完整性、scope 越界或安全策略错误会冻结 session。
- 普通 `blocked`/`incomplete`/`recoverable` 允许选择其他能力或重试。
