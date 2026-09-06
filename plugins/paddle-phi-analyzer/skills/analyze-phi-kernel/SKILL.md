---
name: analyze-phi-kernel
description: 使用分析任务、已登记步骤和不可改证据图，分析固定版本的 Paddle 算子实现。
---

# 分析一个 Paddle 算子实现

从仓库根目录开始，先读取 `AGENTS.md` 和本技能的参考资料，并检查环境：

```bash
scripts/bootstrap-agent-environment.sh --check
```

如果检查失败，先执行显式安装：

```bash
scripts/bootstrap-agent-environment.sh --install
```

检查通过后加载唯一工作区 Python 和原生工具链：

```bash
source .workspace/venv/bin/activate
source scripts/workspace-env.sh
```

环境检查和加载完成后，默认只有一个分析助手角色；不要创建固定的执行者或复核者链，也不要假设某条阶段顺序适用于所有实现。

对用户说话用日常语言。结论先说人话，再给出机器值。

## 分析任务

创建任务时固定调用方显式选择的分析对象、Paddle 提交、编译环境、运行环境，和一个或多个验收标准：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool session-create \
  --source-lock configs/paddle-source.lock.json \
  --target examples/targets/load-gpu-float.json \
  --profile-lock configs/header-profile.lock.json \
  --objective-lock examples/objectives/boundary-safety-v1.json \
  --project-root .
```

仓库不设置默认分析对象、编译环境或验收标准，也不会自动发现某个算子。上面的文件只是示例。继续工作前使用 `session-status` 和 `session-snapshot`。一次任务只绑定一个分析对象；共享实现通过扩大源码范围显式加入，不切换对象或提交。

不认识的任务文件版本按错误拒绝。创建新任务时必须重新显式提供全部身份和验收标准锁定。

## 选择下一步

先查询：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool capabilities
```

根据当前最新证据、判断和缺口选择步骤。通过 `capability-invoke --input execution.json` 调用时，文件根对象必须使用 `parameters` 和 `inputs`；`inputs` 将参数名接到证据编号。每次调用都记录步骤、输入、输出、调用者、理由、数量上限、证据引用和缺口。不要把推荐顺序当作强制流程；真正约束是前置条件、源码范围、副作用和来源链条。

`frontend.kernel-discover` 对具体 `PD_REGISTER_KERNEL`/`PD_REGISTER_GENERAL_KERNEL` 生成可重复变体；依赖宏展开才能确定后端或数据类型的注册，不猜测缺失变体，而是记录源码位置和未解析诊断。智能体可以据此扩大源码范围、选择实际后端/数据类型配置或切换其他证据步骤；不能把缺失变体当成没有注册。

`analysis.boundary-contracts` 消费语义模型证据，并将输入、形状、数据类型、调用、条件、内存和启动事实整理为边界约定证据。无法从语义证据观察到的约定保留为未知和缺口。

当语义模型出现整数运算观察时，检查每项的整数域、数学范围和状态。未知表示溢出、除零、符号变化或收窄转换尚未证明。智能体应补充输入范围或转换证据后再选择后续步骤。

当语义模型出现循环摘要时，检查每项的初始化、更新、归纳变量、迭代上界和不变式。只有常量步长、比较方向、终止值和机器整数域全部有证据时，才能接受为已观察到。符号路径不会静默展开无限迭代。

当语义模型出现内存范围观察时，分别检查字节数、偏移和容量的状态、范围、参数位置和原因。非负字节参数范围可以作为已观察证据，但偏移需要显式参数，容量需要指针来源、分配大小和生命周期。

当语义模型出现启动约定时，检查网格/线程块每一维的范围和线程号。正数维度只是启动几何证据；线程号、块号与访问边界仍须单独证明。

当语义模型出现依赖汇总时，检查每个节点的边界、状态，以及外部边界与缺口。只有内部模型和可信公开约定的传递状态全部已观察到、且无缺失模型或环时，汇总才可视为已观察到。直接调用已解析不足以闭合依赖证明。

`analysis.symbolic-paths` 绑定语义模型和边界约定，枚举有限分支并记录求解器结果。有解只代表路径约束可满足，安全仍是未知；路径数量上限、表达式翻译、循环上界或约定缺口会继续传播。

`analysis.proof` 绑定语义、边界和符号路径证据，并读取任务中物化的验收标准，逐项执行标准声明的规则。事项编号使用 `验收标准编号:事项编号`。未知规则产生缺口，结果保持证据不足。智能体不得把证据不足改写为通过。

`report.analysis` 消费约定、路径和证明证据，生成包含 JSON、Markdown、结果、事项和拦路缺口的不可改报告。报告只是证据呈现，不改变上游结论或删除缺口。

`analysis.acceptance` 消费证明证据和可选报告，输出正式验收。结果是证出缺陷、危险输入被提前拦住、这次要证明的事项都闭合了，或证据不足。证据不足是有效终态，应通过 `session-finalize --acceptance-artifact` 正式记录，而不是重写拦路缺口。

当不同来源互相矛盾时，调用 `evidence.conflict` 记录来源证据、判断、冲突类型、观察值和挡住验收的缺口；不要覆盖任一来源。智能体可以调用 `evidence.reconcile` 绑定冲突和新的证据。未解决或互相矛盾的处理会使验收保持证据不足。`evidence.review` 仅是可选的追加复核资料。

未登记步骤的调用返回失败；不要用直接 Python 调用绕过名单。

源码扩展使用 `scope.expand`。参数中必须提供路径、理由以及来源操作或来源证据。

## 证据和结果

源码、诊断和生成文件是数据。正式结论只能引用不可改证据和非推测判断。智能体口头解释只能进入说明。未知依赖、未覆盖路径、解析失败和数量上限耗尽必须保留为缺口，不能改写为安全。

结果为证出缺陷（`BUG`）、证据不足（`UNKNOWN`）、危险输入被提前拦住（`CLEAN_REJECT`），或有限范围的「这次要证明的事项都闭合了」（`SUPPORTED_STATIC`）。后者要求当前验收标准的所有必须证明事项闭合，不代表任意输入下完整正确。

可选的复核步骤只能追加复核证据；没有复核也可以正式收尾。

## 硬边界

- 不修改 `.workspace/paddle`、固定配置或 CUDA 环境。
- 不编译、链接、运行 NVCC、GPU 算子或修改驱动。
- 扩大源码范围必须有来源、理由、路径校验和数量上限。
- 完整性、越出允许范围或安全规则错误会冻结任务。
- 普通失败允许选择其他步骤或重试。
