# 探索备忘

循环内偶发思路记在这里，等人决策。默认不开发。

- 分析 cache：按 artifact identity 复用 frontend/modeling 结果，降低重复选核的 Clang 开销。
- CUDA 函数体：在不编译、不猜宏展开的前提下，用纯语法解析抽出函数体，失败就诚实记缺口。
- 确定性约定缺 memory/sync/exception 副作用时，不要升成可信约定，保留为未闭合缺口。
- 同短名不同完整名（如 DDim::size 与 IntArrayBase::size）不要合成一条边，按完整名分开。
