# GUARD

完成条件：环境可用、工作区干净（本相要求干净时）、红绿门已写成磁盘上的判定。

## 命令

```bash
scripts/bootstrap-agent-environment.sh --check
git status --short
```

检查失败则先 `--install`，再继续。加载：

```bash
source .workspace/venv/bin/activate
source scripts/workspace-env.sh
```

`state.json` 要求干净工作区时（进入 SELECT / ANALYZE / 下一相之前），`git status --short` 必须为空。REPAIR / HYGIENE 过程中允许脏，提交后必须再变空。

## 红绿门

任一为红 → `phase=HYGIENE`。全绿 → 按状态进入 SELECT / ANALYZE / REPAIR。

1. 本相应干净而工作区脏。
2. 下列命令未全部通过：

```bash
.workspace/venv/bin/python -m pytest -q tests
.workspace/venv/bin/python -m ruff check src/paddle_phi_analyzer tests
.workspace/venv/bin/python -m ruff format --check src/paddle_phi_analyzer tests
.workspace/venv/bin/python -m compileall -q src/paddle_phi_analyzer tests
```

3. `AGENTS.md`、README、plugin skill 列出的 capability 与 `phi-tool capabilities` 不一致。
4. 文档或代码仍出现已删除入口：direct CLI、generic file target、bundle 目录、兼容层。
5. 生产代码出现按某个 kernel 名称的分支，或只为兼容而留的转发模块。
6. `analyze_rounds_since_hygiene` ≥ 5。

门的判定写进案例卡片的 `notes` 或本轮迭代草稿；不要打分。
