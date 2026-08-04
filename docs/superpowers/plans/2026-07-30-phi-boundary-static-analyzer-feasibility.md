# `LoadKernel` 首次完整分析计划

**更新时间：** 2026-08-04

## 1. 本次唯一目标

```text
Paddle: develop@7b50774466bd4325e3e3bb77484c28fa898902ed
注册名: load
后端: GPU
布局: ALL_LAYOUT
数据类型: float
入口: phi::LoadKernel
源码: paddle/phi/kernels/gpu/load_kernel.cu
```

本次不分析 activation、reduce、pool、GPUDNN 或其他 Kernel。发现共享代码时只跟进 `LoadKernel` 实际依赖的部分。

## 2. 已完成

- [x] 在 `.workspace/paddle/` 独立 clone 官方 Paddle `develop`。
- [x] 用 `configs/paddle-source.lock.json` 固定 commit。
- [x] 用 `configs/analysis-target.json` 固定单 Kernel 目标。
- [x] 检查 remote、分支、commit、干净工作树和唯一注册匹配。
- [x] Clang 20.1.2、CUDA 12.8 头文件环境和分析器测试可用。

## 3. 下一步

### 3.1 准备同版本编译信息

- [ ] 检查 clone 中 `LoadKernel` 需要的子模块和生成文件。
- [ ] 为固定 commit 生成或取得对应编译命令。
- [ ] 确认不编译、链接或运行 Paddle。
- [ ] 记录编译命令、生成文件和头文件摘要。

### 3.2 读取入口和公共函数

- [ ] 解析 `phi::LoadKernel`。
- [ ] 列出它实际调用、且与边界值有关的公共函数。
- [ ] 所有看不懂的相关源码都输出“无法判断”。
- [ ] 确认源码位置在宏和模板展开后仍可追踪。

### 3.3 建立 `LoadKernel` 输入条件

- [ ] 从函数参数、注册信息和输入检查确定合法条件。
- [ ] 建立空 Tensor 场景。
- [ ] 建立 `INT32_MAX` 前后的大 Tensor 场景。
- [ ] 只保留与 `LoadKernel` 行为相关的输入组合。

### 3.4 检查路径

- [ ] 检查空 Tensor 是否安全返回。
- [ ] 检查大小和索引计算是否发生整数变小或溢出。
- [ ] 检查内存、GPU 启动和外部调用前是否有保护。
- [ ] 为无法完成的路径记录具体原因。

### 3.5 验证结果

- [ ] 删除安全检查的变异样例能够变为“发现问题”。
- [ ] 不相关的复杂代码不会导致误报。
- [ ] 未完成分析的路径不能得到“当前规则内通过”。
- [ ] 报告包含 Paddle commit、目标、输入示例、源码位置和复现命令。

## 4. 本次完成条件

`LoadKernel` 获得一个人工可读、可重复的结论，并且所有相关路径要么已检查，要么明确说明无法判断的原因。本次完成后再由人工确定下一个 Kernel，不自动开始全量扫描。
