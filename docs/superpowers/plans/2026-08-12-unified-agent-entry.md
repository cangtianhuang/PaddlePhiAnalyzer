# 统一 Agent 入口开发计划

**设计依据：** `docs/superpowers/specs/2026-08-12-unified-agent-entry-design.md`  
**目标：** 将 Agent 编排收敛到项目根目录唯一入口，并删除 ducX、旧验收入口和公开旧 `parse` CLI。

## 阶段 1：建立基线和删除清单

1. 搜索并登记 `ducx`、`run-agent-acceptance-loop`、公开 `parse` 命令、命令别名和兼容字段的所有调用方、测试和文档。
2. 确认 `phi-tool run-*`、状态机、evidence、manifest、报告生成器和底层 AST 解析实现的正式消费者。
3. 为现有行为补充或固定契约测试，记录当前 pytest、ruff、format、compileall 基线。
4. 不删除代码，不改变正式运行目录。

**出口：** 清单完整；每个待删除符号都有“无消费者”证据；核心接口测试通过。

## 阶段 2：实现根目录统一入口

1. 新增 `paddle-phi-agent.sh`，只负责调用受测试的 Python 编排模块。
2. 新增 `tools/phi_boundary_analyzer/agent_workflow.py` 或等价模块，实现 `check`、`prepare`、`finalize`。
3. `check` 严格检查 Python、pytest、ruff、Plugin、配置、schema 和固定 profile；缺失即失败。
4. `prepare` 支持 `--mode kernel|file`，生成一次性工作目录、Executor/Reviewer prompt、manifest 和固定输出路径。
5. `finalize` 只校验退出码、日志、manifest 和结果文件，生成 JSON/Markdown summary，不生成分析结论。
6. 增加单元测试覆盖参数校验、目录布局、缺失日志、非零退出和重复 finalize。

**出口：** 根目录入口可独立运行；不引用 ducX；不启动子 Agent；测试覆盖严格失败行为。

## 阶段 3：迁移 Agent 任务模板和文档

1. 将 Executor/Reviewer prompt 从验收专用文本改为 Kernel/File 通用任务模板。
2. 更新 `AGENTS.md`，把根目录入口设为唯一编排入口，删除 ducX 说明。
3. 更新 README、Skill、tool-contracts、result-semantics 和开发日志，统一命令、角色和停止条件。
4. 将当前验收计划改写为统一入口的验收说明；保留历史事实，但不再把旧入口作为当前流程。

**出口：** 文档中只有一套 Agent 启动和报告流程；搜索不到有效 ducX 引用。

## 阶段 4：删除旧兼容层

1. 删除 `scripts/run-agent-acceptance-loop.sh` 和 `.py`，迁移其必要的测试到统一入口。
2. 删除公开旧 `parse` CLI、CLI 分支和只服务它的测试。
3. 清理无消费者的兼容字段、别名和旧错误路径；保留内部解析数据模型及正式流程依赖的解析函数。
4. 删除 `__pycache__`、临时验收缓存等生成文件；检查 `.gitignore` 覆盖运行产物。

**出口：** 旧入口和兼容命令不可调用；正式 `run-*` 流程无回归；删除项无剩余消费者。

## 阶段 5：端到端验证和收尾

1. 运行 `scripts/bootstrap-analysis-environment.sh --check` 和根目录入口 `check`。
2. 用临时 File 模式验证 Executor/Reviewer 编排和 summary。
3. 使用已有 `REPORTED` 样本验证 Kernel 模式回放；在解除当前限制后再执行新的正式 Kernel 分析。
4. 运行：

   ```bash
   python -m pytest -q test/tools/phi_boundary_analyzer test/test_agent_workflow.py
   python -m ruff check tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer
   python -m ruff format --check tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer
   python -m compileall -q tools/phi_boundary_analyzer test/tools/phi_boundary_analyzer
   ```

5. 使用 `rg` 检查 ducX、旧入口和公开旧 `parse` 无有效引用。
6. 更新开发日志，记录删除、保留、测试结果和已知限制。

**最终出口：** 根目录入口成为唯一 Agent 编排入口；Executor、Reviewer、主 Agent 职责清楚；错误严格停止；报告可追溯；完整测试通过。

## 文件范围

预计新增：

- `paddle-phi-agent.sh`
- `tools/phi_boundary_analyzer/agent_workflow.py`
- `test/test_agent_workflow.py`

预计修改：

- `AGENTS.md`
- `README.md`
- `plugins/paddle-phi-analyzer/skills/analyze-phi-kernel/SKILL.md`
- `plugins/paddle-phi-analyzer/skills/analyze-phi-kernel/references/tool-contracts.md`
- `plugins/paddle-phi-analyzer/skills/analyze-phi-kernel/references/result-semantics.md`
- `docs/phi_boundary_analyzer/development-log.md`
- `docs/superpowers/plans/2026-08-12-agent-framework-acceptance.md`

预计删除（阶段 4 执行前必须完成消费者确认）：

- `scripts/run-agent-acceptance-loop.sh`
- `scripts/run-agent-acceptance-loop.py`
- 公开 `parse` CLI 分支和专用测试
- 无消费者的兼容代码和生成缓存

## 风险控制

- 旧正式运行和证据只读，不迁移、不重写。
- 删除前使用 `rg`、测试和调用图确认没有正式消费者。
- 每阶段独立运行门禁；任一阶段失败即停止，不用新运行绕过。
- 不修改 `.workspace/paddle`、固定配置或 CUDA 环境。
