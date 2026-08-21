# PaddlePhiAnalyzer

PaddlePhiAnalyzer 是一套供 Agent 使用的只读 PHI 分析工具。根目录的 `./paddle-phi-agent.sh` 是唯一 Agent 编排入口：主 Agent 创建 Executor 和 Reviewer，确定性工具负责版本校验、源码读取、路径计算、规则执行和证据保存。

当前工作流由主 Agent 明确创建两个子 Agent：Executor 先执行，Reviewer 后审查，最后由主 Agent 汇总为最终报告。入口只准备任务和输出，不启动 Agent 进程。

一次工作只分析固定 Paddle commit 中的一个 Kernel，当前目标是：

```text
load / GPU / ALL_LAYOUT / float / phi::LoadKernel
```

项目关注空 Tensor、超大 Tensor、整数变小、计算溢出和明显的 GPU 启动参数错误。工具不修改或运行 Paddle，也不把静态检查结果当作完整正确性证明。

## 架构原则

源码、schema 和测试按运行时、前端、建模、分析和报告五个能力域组织，详见[架构索引](docs/architecture/README.md)。

通用 Kernel 的后续阶段、契约和验收标准见[通用 Kernel 路线图](docs/architecture/generic-kernel-roadmap.md)。

```text
主 Agent
  -> ./paddle-phi-agent.sh check/prepare
  -> Executor 调用 phi-tool，分析 Kernel 或文件
  -> 确定性工具执行检查并保存状态/证据
  -> Reviewer 独立复核证据、结论、工具和测试框架
  -> 主 Agent 汇总输出最终报告
  -> 运行目录保存状态和证据
  -> 报告工具生成机器报告和通俗报告
```

外部 Agent 不能凭源码阅读直接给出“发现问题”或“当前规则内通过”，也不能跳过版本和状态门禁。进入仓库后的第一入口是 `AGENTS.md`；支持 Plugin 的环境可以加载 `plugins/paddle-phi-analyzer/`。完整架构见[面向 Agent 的工具集设计](docs/architecture/agent-workflow.md)。

根目录编排入口的 `--mode kernel` 和 `--mode file` 只决定 Executor/Reviewer 任务类型；它们不再切换开发与报告环境。分析器 CLI 提供通用静态入口：`inventory` 生成清单，`ast-build` 从 compile database 或 normalized command 生成绑定源码、命令、profile 和 Git revision 的 AST artifact，`semantic-build` 将 AST 和 lowering 持久化为通用语义 artifact，`dependency-graph` 从显式候选、模型和选择记录建立可重放依赖闭包，`boundary-contracts` 从语义模型生成输入、shape、bytes、offset、dtype、内存和 launch 契约，`symbolic-paths` 从契约枚举有限分支路径并生成覆盖 artifact，`generic-proof` 按契约和路径逐条检查通用证明义务，`generic-report` 汇总三类 artifact 并复用哈希缓存，`analyze --path` 分析任意文件或目录，`kernel-discover` 发现注册宏，`analyze --target` 分析显式通用 Kernel 目标，`rules` 和 `frontends` 查询可用扩展。正式 `run-*` 状态机和通用静态入口都只消费统一 artifact，并在证据不足时保留 `UNKNOWN`；不存在按 Kernel 名称注册的专用规则包。任何缺少依赖、工具错误、状态错误或完整性错误都立即停止，不自动重试或创建新运行绕过。

## 核心流程

1. 在项目内使用独立 Paddle clone，并锁定 `develop` 的具体 commit。
2. 用目标配置固定一个注册项、源码和入口函数。
3. 确认源码干净、版本一致、注册唯一。
4. 只为当前入口准备同 commit 的编译信息和必要文件。
5. 只跟进当前入口实际调用、且与边界值有关的公共函数。
6. 根据当前 Kernel 的真实输入生成空 Tensor 和大 Tensor 条件。
7. 由确定性工具检查可行路径并执行规则。
8. 外部 Agent 调用报告工具，生成可重复、可人工复核的报告。

当前目标形成已审核报告前不会分析其他 Kernel。

## 预期结果

每个目标最终得到一种主要结果：

| 用户看到的结果 | 内部常量 | 含义 |
|---|---|---|
| 发现问题 | `BUG` | 找到合法边界输入，可以到达已知错误 |
| 无法判断 | `UNKNOWN` | 相关源码、规则或路径没有分析完整 |
| 已提前拒绝 | `CLEAN_REJECT` | 危险输入在相关操作前已返回或报错 |
| 当前规则内通过 | `SUPPORTED_STATIC` | 已检查路径通过当前已有规则 |

“当前规则内通过”只说明当前规则没有发现问题，不代表真实运行一定正确。

## 固定输入

Paddle clone 位于 `.workspace/paddle/`，该目录不会提交到本仓库。版本与当前目标分别记录在：

- `configs/paddle-source.lock.json`
- `configs/analysis-target.json`
- `configs/header-profile.lock.json`

当前锁定 Paddle `develop@7b50774466bd4325e3e3bb77484c28fa898902ed`。不自动拉取 `develop`；升级版本时必须同时显式更新版本锁和目标配置，旧结果不能沿用。

## 固定环境

所有用户态工具和 Python 依赖固定在 `.workspace/`，由脚本统一检查：

```bash
scripts/bootstrap-analysis-environment.sh --check
```

首次准备镜像或检查失败时，执行 workspace 安装：

```bash
scripts/bootstrap-analysis-environment.sh --install
```

脚本只检查或准备 `.workspace/venv`、workspace Clang、workspace `protoc` 和 CUDA headers，
不执行 APT，不依赖系统 PATH，也不修改 CUDA driver。环境锁见
`configs/workspace-environment.json`，Plugin 包装脚本会强制使用同一套 workspace 环境。

外部 Agent 进入仓库后先运行：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-list --project-root .
```

没有相同配置的运行时创建：

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool run-create \
  --source-lock configs/paddle-source.lock.json \
  --target configs/analysis-target.json \
  --project-root .
```

然后根据返回的 `run_id` 和 `next_allowed_tools` 继续。首步 `run-target-check` 会确认官方仓库地址、分支、commit、浅 clone 状态、干净工作树和唯一注册入口。检查通过后，工具依次准备最小编译资料、读取入口、描述输入、列出依赖并保存外部 Agent 的范围选择。`run-dependency-source-read` 一次读取一个被选依赖；`run-dependency-model` 再用固定解析环境提取该依赖的重载、条件、调用、对象读写关系和明确缺口。模型中的新调用完成选择和源码读取后，`run-model-call-model` 逐项建立相同格式的函数模型，不会自动递归展开。`run-boundary-compose` 把入口、首轮依赖和已选调用连接起来；`run-boundary-condition-build` 再从固定 AST 恢复调用参数，并整理文件、偏移、shape、字节数、输出和类型转换条件。`run-path-check` 使用这些条件列出主要路径，并把无法继续的原因挂到对应路径。`run-classify` 最后综合全部路径，保留逐条结果和原始缺口，并产生当前主要结果。无法确认的对应关系或限制不会被补成通过。

## 已实现范围

- 固定 Paddle commit、目标注册和 Header profile，并审计工作区完整性。
- 生成最小编译资料，读取 Clang AST，描述输入、依赖和调用模型。
- 从 C/C++/CUDA compile database 或 normalized command 生成可恢复的通用 AST artifact，并校验 source、command、profile、Clang、Git revision 和内容哈希。
- 对候选、函数模型和显式选择建立递归依赖闭包；未选择、未建模、外部边界和递归环都保留为 gap，不隐式跟进。
- 从通用语义模型生成边界契约 artifact；每条契约保存状态、观察值、位置和 blocker，不把 AST 观察误当成安全证明。
- 对任意项目文件/目录生成路径、语言、大小、哈希和预算诊断清单。
- 对 Python、JSON、TOML、C/C++/CUDA 和文本类文件调用可注册语言前端，保存 AST、结构化或词法事实；对 normalized Clang AST 可进一步提取语义和 IR lowering 覆盖率。
- 扫描任意目录中的 Paddle 注册宏，生成稳定的通用 Kernel 目标描述；目标统一进入通用规则和证明门。
- 对任意 normalized Clang AST 入口生成通用 Kernel 语义模型，统一记录函数候选、参数角色、依赖候选、条件、shape 查询、内存操作和 launch 配置；无法解析的事实保留为 unknown/gap。
- 使用不依赖 Kernel 名称或注册信息的 `generic-static-proof-v1` 证明门；只有有限范围证明义务全部满足时才生成 `supported_static`，否则保持 `unknown`。
- 在 `.workspace/inspections/` 持久化通用清单、分析记录、语义 artifact、JSON/Markdown 报告和哈希 manifest，并检测篡改或源文件变化。
- 恢复调用参数关系，构建边界条件，检查路径并执行分类规则。
- 通过规则包注册表声明通用文件和 Kernel 目标；Kernel 统一使用 `generic-kernel-v1`，不按具体 Kernel 注册规则。
- 由同一分类资料生成 `report.json`、`report.md` 和哈希清单。
- 通过运行状态、事件链、环境指纹和证据编号支持中断恢复与独立复核。

## 安全边界

- 不修改 `.workspace/paddle/` 中的源码。
- 不构建或链接 Paddle，不运行 NVCC 或 GPU Kernel。
- 不初始化 CUDA，不修改 CUDA driver、`/usr/local/cuda` 或全局 CUDA 环境变量。
- Clang 只读取源码并生成结构化信息，不生成目标文件。
- AST artifact 必须绑定 project-root 内的源文件；携带生成时 source SHA256 的 artifact 与当前源码不一致时立即拒绝，缺失该 hash 时报告明确缺口。
- 第三方子模块仅在当前目标确实需要时按需获取。

## 开发验证

```bash
python -m pytest -q tests
python -m ruff check src/paddle_phi_analyzer tests
python -m ruff format --check \
  src/paddle_phi_analyzer tests
python -m compileall -q \
  src/paddle_phi_analyzer tests
```
