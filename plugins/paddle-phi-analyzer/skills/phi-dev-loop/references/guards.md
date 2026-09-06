# GUARD

完成条件：环境可用、工作区干净（本相要求干净时）、红绿门已判定，halt 与 hygiene 分流已写到磁盘。

## 命令

```bash
scripts/bootstrap-agent-environment.sh --check
git status --short
```

检查失败则先 `--install`，再 `--check`。`--install` 之后 `--check` 仍失败：写 `state.json.halt`（白话），`phase=GUARD`，停止循环。加载：

```bash
source .workspace/venv/bin/activate
source scripts/workspace-env.sh
```

`source` 之后锁定 clang / protoc / CUDA 仍缺失（`PADDLE_PHI_CLANG` / toolchain）：同样 halt。Paddle clone 缺失或 commit 与 source lock 不一致：同样 halt。

`state.json` 要求干净工作区时（进入 SELECT / ANALYZE / 下一相之前），`git status --short` 必须为空。REPAIR / HYGIENE 过程中允许脏，提交后必须再变空。

## 红绿门

全绿 → 按 `case_id` / 开放卡片进入 ANALYZE / REPAIR，否则 SELECT。红项按下面分类，不要一律 `phase=HYGIENE`。

### Halt（HYGIENE 修不了，写 `state.json.halt` 用白话，`phase=GUARD`，停止循环）

- `scripts/bootstrap-agent-environment.sh --check` 在 `--install` 之后仍失败
- `source scripts/workspace-env.sh` 之后锁定 clang / protoc / CUDA 缺失（`PADDLE_PHI_CLANG` / toolchain）
- pytest 失败的 traceback / 信息指向缺失的 `clang++`、锁定编译器上的 FileNotFoundError、CUDA headers、或 bootstrap / environment lock——即环境，不是分析器源码
- Paddle clone 缺失或 commit 与 source lock 不一致（环境，不是代码卫生）

pytest 命令保持不变。跑完后分类失败：toolchain / 环境 → halt；否则 → hygiene。

```bash
.workspace/venv/bin/python -m pytest -q tests
.workspace/venv/bin/python -m ruff check src/paddle_phi_analyzer tests
.workspace/venv/bin/python -m ruff format --check src/paddle_phi_analyzer tests
.workspace/venv/bin/python -m compileall -q src/paddle_phi_analyzer tests
```

### HYGIENE（分析器 / 文档债，循环能修 → `phase=HYGIENE`）

1. 本相应干净而工作区脏。
2. ruff / format / compileall 在 `src/` 与 `tests/` 上失败。
3. pytest 失败看起来像产品测试（断言、分析器模块 import、schema），而不是缺失 toolchain。
4. `AGENTS.md`、README、plugin skill 列出的 capability 与 `phi-tool capabilities` 不一致。
5. 文档或代码仍出现已删除入口：direct CLI、generic file target、bundle 目录、兼容层。
6. 生产代码出现按某个 kernel 名称的分支，或只为兼容而留的转发模块。
7. `analyze_rounds_since_hygiene` ≥ 5。

门的判定（含 halt vs hygiene）写进案例卡片的 `notes` 或本轮迭代草稿；不要打分。
