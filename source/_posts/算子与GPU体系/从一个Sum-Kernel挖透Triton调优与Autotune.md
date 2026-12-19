---
title: 从一个 Sum Kernel 挖透 Triton 调优与 Autotune
date: 2026-12-19 17:40:00
updated: 2026-12-19 17:40:00
categories:
  - 算子与GPU体系
tags:
  - Triton
  - Autotune
  - Reduction
  - 算子优化
index_img: /img/bg4.png
excerpt: 从最简按行求和演进到工程化单阶段与两阶段（Split-N）归约，结合寄存器、128-bit 向量化、ILP 与 Occupancy 账本，讲透 Triton 编程边界与 @triton.autotune 的调优本质。
mermaid: false
category_bar: false
published: true
---

本文通过一个按行求和（Row-wise `sum`）归约 Kernel，从最简实现演进到工程化单阶段与两阶段版本，梳理 Triton 的基本写法、显存边界，以及 `@triton.autotune` 到底在调什么。

## 一、最简 Sum Kernel：先跑通 Triton

假设输入 `x` 是连续的二维张量 `(M, N)`，且一整行能塞进单个 Block：

```python
import torch
import triton
import triton.language as tl

@triton.jit
def sum_naive_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    val = tl.load(x_ptr + row_idx * N + cols, mask=mask, other=0.0)
    tl.store(out_ptr + row_idx, tl.sum(val, axis=0))

def triton_sum_naive(x: torch.Tensor) -> torch.Tensor:
    M, N = x.shape
    out = torch.empty((M,), device=x.device, dtype=x.dtype)
    BLOCK_SIZE = triton.next_power_of_2(N)
    sum_naive_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
    return out
```

三个要点：

1. **两个世界**：`triton_sum_naive` 在 Host（CPU）用 `triton.xxx` 分配显存、算 `BLOCK_SIZE`、配 `grid`；`@triton.jit` 在 Device（GPU）用 `tl.xxx` 走“领工号 → 加载 → 归约 → 写回”（Kernel 内调试用 `tl.device_print`，不能用 `print`）。
2. **为什么 `BLOCK_SIZE` 要是 2 的幂**：`BLOCK_SIZE` 标为 `tl.constexpr`（编译期常量）且取 2 的幂，编译器才能静态分配每线程寄存器，并无分支映射到 32 线程 Warp 与折半归约指令。
3. **为什么要 `mask`**：`N` 不是 2 的幂时，`mask = cols < N` 防越界读 HBM（读串下一行或崩溃），再配 `other=0.0` 防越界槽位残留脏值污染求和。

> **核心概念：Block 与 `BLOCK_SIZE`**
>
> `grid=(M,)` 启动了 `M` 个独立 Block（Program），这里每个 Block 负责一行。
> **`BLOCK_SIZE` 始终指单个 Block 单次搬进片上的元素个数**，和是否用来切分 `grid` 无关：
> ```python
> # 场景 A：切分 grid（多 Block 空间并行）
> grid = (triton.cdiv(N, BLOCK_SIZE),)
> # 场景 B：不切 grid（单 Block 块内循环或一次吃满，仍是 BLOCK_SIZE）
> for start in range(0, N, BLOCK_SIZE): ...
> ```

但如果输入不是二维，该怎么写呢？

## 二、工程化单阶段 Sum：高维展平、Stride 与分块循环

其实更多维的输入（如 `(B, S, D)` 或 `(B, H, S, D)`），工程上也是在 Host 侧用 `x.reshape(-1, N)` 拍扁成二维 `(M, N)`，复用同一套 Kernel。

> 注：`reshape` 与 `view` 的区别在于——前几维连续可合并时两者都是零拷贝视图；前几维不连续（如 `transpose(0, 1)`）时 `view` 会直接报错，而 `reshape` 会隐式触发一次 copy kernel 拷成连续内存。

下面看工程可用的单阶段实现：

```python
@triton.jit
def sum_last_dim_kernel(
    x_ptr, out_ptr, N,
    stride_xm, stride_xn, stride_out,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    row_start_ptr = x_ptr + row_idx * stride_xm

    col_offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    for start_col in range(0, N, BLOCK_SIZE):
        cols = start_col + col_offsets
        mask = cols < N
        ptrs = row_start_ptr + cols.to(tl.int64) * stride_xn
        val = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        acc += val

    row_sum = tl.sum(acc, axis=0)
    tl.store(
        out_ptr + row_idx * stride_out,
        row_sum.to(out_ptr.dtype.element_ty),
    )

def triton_sum(x: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    assert x.is_cuda
    orig_shape = x.shape
    N = orig_shape[-1]
    x_2d = x.reshape(-1, N)
    M = x_2d.shape[0]

    out_dtype = dtype if dtype is not None else x.dtype
    out = torch.empty(orig_shape[:-1], device=x.device, dtype=out_dtype)
    if M == 0:
        return out

    out_1d = out.view(-1)  # 新申请的 out 必然连续，零拷贝展平
    sum_last_dim_kernel[(M,)](
        x_2d, out_1d, N,
        x_2d.stride(0), x_2d.stride(1), out_1d.stride(0),
        BLOCK_SIZE=1024,
    )
    return out
```

### 1. 为什么处处传 Stride？

1. **M 维按 `stride_xm` load**：即便 `reshape(-1, N)` 零拷贝成功，物理行距也未必等于 `N`。比如从 `(M, 1024)` 切出 `buf[:, :1000]`，逻辑列数是 1000，物理行步长 `stride_xm` 仍是 1024；硬乘 `N` 会读串下一行。同时 `row_idx` 转 `tl.int64`，防止大张量偏移超过 `int32` 上限。
2. **N 维（归约维）按 `stride_xn` load**：转置最后一维（如 `x.T` / `transpose(-2, -1)`）或跳步切片（如 `x[:, ::2]`）都会让归约维本身不连续（`stride_xn ≠ 1`），必须显式乘 `stride_xn` 才能取对地址。
3. **新申请的 `out` 也按 `stride_out` 写回**：防御性解耦。虽然这里 `torch.empty` 出的 `out` 连续（`stride_out == 1`），但传参几乎零开销；一旦外部显存池或 CUDA Graph 传入预分配切片（如 `stats[:, 0]`，`stride_out = 3`）或转置输出视图（顺手融掉 `.transpose().contiguous()`），Kernel 一行不用改就能直接支持。

{% raw %}
<div class="ai-svg-card">
  <div class="ai-widget-header" style="margin-bottom:0.75rem;">
    <span class="ai-widget-badge">MEMORY LAYOUT</span>
    <span class="ai-widget-title">非连续张量的物理显存寻址：切片空洞 vs 转置跨步</span>
  </div>
  <svg viewBox="0 0 720 272" role="img" aria-label="非连续张量物理显存寻址示意图：切片空洞与转置跨步">
    <defs>
      <marker id="arr-ok" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--ai-ok)"/>
      </marker>
      <marker id="arr-err" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--ai-danger)"/>
      </marker>
      <marker id="arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--ai-accent)"/>
      </marker>
    </defs>

    <!-- Scenario A -->
    <text x="24" y="24" font-size="13" font-weight="700" fill="var(--ai-text-primary)">场景 A：行尾截短切片 buf[:, :3]（原宽 4 → stride_xm = 4, stride_xn = 1）</text>
    <!-- 12 HBM cells: x=24, step=56, w=54, h=38, y=36 -->
    <g font-family="var(--ak-mono)" text-anchor="middle">
      <!-- Row 0: 0,1,2 -->
      <rect x="24" y="36" width="54" height="38" rx="5" fill="var(--ai-accent-bg)" stroke="var(--ai-accent)" stroke-width="1.3"/>
      <text x="51" y="51" font-size="10" fill="var(--ai-text-secondary)">[0]</text>
      <text x="51" y="67" font-size="11" font-weight="700" fill="var(--ai-accent)">r0,c0</text>
      <rect x="80" y="36" width="54" height="38" rx="5" fill="var(--ai-accent-bg)" stroke="var(--ai-accent)" stroke-width="1.3"/>
      <text x="107" y="51" font-size="10" fill="var(--ai-text-secondary)">[1]</text>
      <text x="107" y="67" font-size="11" font-weight="700" fill="var(--ai-accent)">r0,c1</text>
      <rect x="136" y="36" width="54" height="38" rx="5" fill="var(--ai-accent-bg)" stroke="var(--ai-accent)" stroke-width="1.3"/>
      <text x="163" y="51" font-size="10" fill="var(--ai-text-secondary)">[2]</text>
      <text x="163" y="67" font-size="11" font-weight="700" fill="var(--ai-accent)">r0,c2</text>
      <!-- Hole 3 -->
      <rect x="192" y="36" width="54" height="38" rx="5" fill="var(--ai-card-surface)" stroke="var(--ai-card-border)" stroke-dasharray="4 3"/>
      <text x="219" y="51" font-size="10" fill="var(--ai-text-secondary)">[3]</text>
      <text x="219" y="67" font-size="10" fill="var(--ai-text-secondary)">空洞</text>
      <!-- Row 1: 4,5,6 -->
      <rect x="248" y="36" width="54" height="38" rx="5" fill="rgba(5,150,105,0.12)" stroke="var(--ai-ok)" stroke-width="1.3"/>
      <text x="275" y="51" font-size="10" fill="var(--ai-text-secondary)">[4]</text>
      <text x="275" y="67" font-size="11" font-weight="700" fill="var(--ai-ok)">r1,c0</text>
      <rect x="304" y="36" width="54" height="38" rx="5" fill="rgba(5,150,105,0.12)" stroke="var(--ai-ok)" stroke-width="1.3"/>
      <text x="331" y="51" font-size="10" fill="var(--ai-text-secondary)">[5]</text>
      <text x="331" y="67" font-size="11" font-weight="700" fill="var(--ai-ok)">r1,c1</text>
      <rect x="360" y="36" width="54" height="38" rx="5" fill="rgba(5,150,105,0.12)" stroke="var(--ai-ok)" stroke-width="1.3"/>
      <text x="387" y="51" font-size="10" fill="var(--ai-text-secondary)">[6]</text>
      <text x="387" y="67" font-size="11" font-weight="700" fill="var(--ai-ok)">r1,c2</text>
      <!-- Hole 7 -->
      <rect x="416" y="36" width="54" height="38" rx="5" fill="var(--ai-card-surface)" stroke="var(--ai-card-border)" stroke-dasharray="4 3"/>
      <text x="443" y="51" font-size="10" fill="var(--ai-text-secondary)">[7]</text>
      <text x="443" y="67" font-size="10" fill="var(--ai-text-secondary)">空洞</text>
      <!-- Row 2: 8,9,10 -->
      <rect x="472" y="36" width="54" height="38" rx="5" fill="rgba(217,119,6,0.12)" stroke="var(--ai-warn)" stroke-width="1.2"/>
      <text x="499" y="51" font-size="10" fill="var(--ai-text-secondary)">[8]</text>
      <text x="499" y="67" font-size="11" font-weight="700" fill="var(--ai-warn)">r2,c0</text>
      <rect x="528" y="36" width="54" height="38" rx="5" fill="rgba(217,119,6,0.12)" stroke="var(--ai-warn)" stroke-width="1.2"/>
      <text x="555" y="51" font-size="10" fill="var(--ai-text-secondary)">[9]</text>
      <text x="555" y="67" font-size="11" font-weight="700" fill="var(--ai-warn)">r2,c1</text>
      <rect x="584" y="36" width="54" height="38" rx="5" fill="rgba(217,119,6,0.12)" stroke="var(--ai-warn)" stroke-width="1.2"/>
      <text x="611" y="51" font-size="10" fill="var(--ai-text-secondary)">[10]</text>
      <text x="611" y="67" font-size="11" font-weight="700" fill="var(--ai-warn)">r2,c2</text>
      <!-- Hole 11 -->
      <rect x="640" y="36" width="54" height="38" rx="5" fill="var(--ai-card-surface)" stroke="var(--ai-card-border)" stroke-dasharray="4 3"/>
      <text x="667" y="51" font-size="10" fill="var(--ai-text-secondary)">[11]</text>
      <text x="667" y="67" font-size="10" fill="var(--ai-text-secondary)">空洞</text>
    </g>

    <!-- Arrows for Scenario A -->
    <path d="M 51 78 L 51 96 L 275 96 L 275 79" fill="none" stroke="var(--ai-ok)" stroke-width="1.8" marker-end="url(#arr-ok)"/>
    <text x="292" y="100" font-size="11.5" font-weight="600" fill="var(--ai-ok)">✓ 正确：row_idx * stride_xm = 1 × 4 = 4（精准命中第 1 行）</text>
    <path d="M 51 96 L 51 116 L 219 116 L 219 79" fill="none" stroke="var(--ai-danger)" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#arr-err)"/>
    <text x="292" y="120" font-size="11.5" fill="var(--ai-danger)">✗ 错误：row_idx * N = 1 × 3 = 3（踩进切片空洞，整行读错位）</text>

    <line x1="24" y1="138" x2="694" y2="138" stroke="var(--ai-card-border)" stroke-width="1"/>

    <!-- Scenario B -->
    <text x="24" y="160" font-size="13" font-weight="700" fill="var(--ai-text-primary)">场景 B：转置视图 x.T（原形状 3×4 → 逻辑 4×3，stride_xm = 1, stride_xn = 4）</text>
    <g font-family="var(--ak-mono)" text-anchor="middle">
      <rect x="24" y="172" width="54" height="38" rx="5" fill="var(--ai-accent-bg)" stroke="var(--ai-accent)" stroke-width="1.6"/>
      <text x="51" y="187" font-size="10" fill="var(--ai-text-secondary)">[0]</text>
      <text x="51" y="203" font-size="11" font-weight="700" fill="var(--ai-accent)">r0,c0</text>
      <rect x="80" y="172" width="54" height="38" rx="5" fill="var(--ai-card-surface)" stroke="var(--ai-card-border)"/>
      <text x="107" y="195" font-size="10" fill="var(--ai-text-secondary)">[1]</text>
      <rect x="136" y="172" width="54" height="38" rx="5" fill="var(--ai-card-surface)" stroke="var(--ai-card-border)"/>
      <text x="163" y="195" font-size="10" fill="var(--ai-text-secondary)">[2]</text>
      <rect x="192" y="172" width="54" height="38" rx="5" fill="var(--ai-card-surface)" stroke="var(--ai-card-border)"/>
      <text x="219" y="195" font-size="10" fill="var(--ai-text-secondary)">[3]</text>

      <rect x="248" y="172" width="54" height="38" rx="5" fill="var(--ai-accent-bg)" stroke="var(--ai-accent)" stroke-width="1.6"/>
      <text x="275" y="187" font-size="10" fill="var(--ai-text-secondary)">[4]</text>
      <text x="275" y="203" font-size="11" font-weight="700" fill="var(--ai-accent)">r0,c1</text>
      <rect x="304" y="172" width="54" height="38" rx="5" fill="var(--ai-card-surface)" stroke="var(--ai-card-border)"/>
      <text x="331" y="195" font-size="10" fill="var(--ai-text-secondary)">[5]</text>
      <rect x="360" y="172" width="54" height="38" rx="5" fill="var(--ai-card-surface)" stroke="var(--ai-card-border)"/>
      <text x="387" y="195" font-size="10" fill="var(--ai-text-secondary)">[6]</text>
      <rect x="416" y="172" width="54" height="38" rx="5" fill="var(--ai-card-surface)" stroke="var(--ai-card-border)"/>
      <text x="443" y="195" font-size="10" fill="var(--ai-text-secondary)">[7]</text>

      <rect x="472" y="172" width="54" height="38" rx="5" fill="var(--ai-accent-bg)" stroke="var(--ai-accent)" stroke-width="1.6"/>
      <text x="499" y="187" font-size="10" fill="var(--ai-text-secondary)">[8]</text>
      <text x="499" y="203" font-size="11" font-weight="700" fill="var(--ai-accent)">r0,c2</text>
      <rect x="528" y="172" width="54" height="38" rx="5" fill="var(--ai-card-surface)" stroke="var(--ai-card-border)"/>
      <text x="555" y="195" font-size="10" fill="var(--ai-text-secondary)">[9]</text>
      <rect x="584" y="172" width="54" height="38" rx="5" fill="var(--ai-card-surface)" stroke="var(--ai-card-border)"/>
      <text x="611" y="195" font-size="10" fill="var(--ai-text-secondary)">[10]</text>
      <rect x="640" y="172" width="54" height="38" rx="5" fill="var(--ai-card-surface)" stroke="var(--ai-card-border)"/>
      <text x="667" y="195" font-size="10" fill="var(--ai-text-secondary)">[11]</text>
    </g>

    <!-- Hop arcs for Scenario B -->
    <path d="M 51 214 Q 163 246 271 215" fill="none" stroke="var(--ai-accent)" stroke-width="1.7" marker-end="url(#arr-acc)"/>
    <path d="M 275 214 Q 387 246 495 215" fill="none" stroke="var(--ai-accent)" stroke-width="1.7" marker-end="url(#arr-acc)"/>
    <text x="163" y="244" text-anchor="middle" font-size="11" font-family="var(--ak-mono)" font-weight="600" fill="var(--ai-accent)">+stride_xn (= 4)</text>
    <text x="387" y="244" text-anchor="middle" font-size="11" font-family="var(--ak-mono)" font-weight="600" fill="var(--ai-accent)">+stride_xn (= 4)</text>
    <text x="360" y="264" text-anchor="middle" font-size="11.5" fill="var(--ai-text-secondary)">逻辑第 0 行的三个元素在 HBM 中隔 4 格分布，归约维不连续（会破坏合并访存）</text>
  </svg>
</div>
{% endraw %}

### 2. 为什么要分块循环与 `fp32` 向量累加？

1. **固定 `BLOCK_SIZE` + `for` 循环防爆资源**：若沿用 `next_power_of_2(N)`，`N = 100000` 时 `BLOCK_SIZE = 131072`，转 `fp32` 达 512 KB，直接撑爆单 SM 256 KB 寄存器上限。改成固定 `BLOCK_SIZE` 分趟滑动，即可支持任意长度 `N`。
2. **`BLOCK_SIZE` 与 `for` 循环的分工**：`for` 循环不是 Grid 的另一个 Block 维度——**Grid 负责空间并行（同时派多少个 Block），块内 `for` 循环负责时间串行（同 1 个 Block 复用固定大小的片上寄存器分趟刷完这一行）**。
3. **把 `tl.sum` 放到循环外（少通信）**：若在循环内写 `row_sum += tl.sum(val, axis=0)`，每趟都会触发块内跨线程归约通信。把 `acc` 设为 `(BLOCK_SIZE,)` 向量，循环内只做零通信的逐元素 `acc += val`，出循环再做唯一一次 `tl.sum`。
4. **转 `fp32` 累加（保精度）**：`fp16` 上限仅 65504 极易溢出，`bf16` 尾数位少、长行累加会出现“大数吃小数”。全程用 `fp32` 在片上累加，写回时再按 `out_ptr.dtype.element_ty` 自适应转回目标精度（若把求和换成 `max`，尾部 `other` 需改成 `-float('inf')`）。

{% note info %}
**思考：单阶段什么时候会跑不满 GPU？**

至此，这个 Kernel 基本上可以工程化使用了。现在问一个问题：对于 `M = 4096, N = 1000` 和 `M = 10, N = 1_000_000`，这套 Kernel 分别会启动多少个 Block？

因为 `grid = (M,)`，前者启动 4096 个 Block，后者只启动 10 个 Block。已知**一个 Block 只能跑在一个 SM 上**（以 A100 的 108 个 SM 为例）：前者 4096 个 Block 排进队列，多波次（Wave）就能把整卡 SM 吃满；后者整张卡只有 10 个 SM 在干活，超过 90% 的 SM 全在空转，性能会非常差。

要解决这种“小 `M` 大 `N`”跑不满 SM 的问题，就需要下一节的两阶段归约（Split-N）。
{% endnote %}

## 三、工程化两阶段 Sum（Split-N）：小 `M` 大 `N` 怎么吃满 SM

当 `M` 远小于 SM 数量且 `N` 很大时（如全局求和 `M = 1`，或 LLM Decode 小 Batch），把归约维 `N` 横向劈成 `num_splits` 份，用二维网格 `grid = (M, num_splits)` 把所有 SM 喂满，分两步归约：

{% raw %}
<div class="ai-svg-card">
  <div class="ai-widget-header" style="margin-bottom:0.75rem;">
    <span class="ai-widget-badge">SCHEDULING</span>
    <span class="ai-widget-title">单阶段（时间串行）vs 两阶段 Split-N（空间并行 + 网格跨步循环）</span>
  </div>
  <svg viewBox="0 0 720 318" role="img" aria-label="单阶段时间串行与两阶段Split-N空间并行对比示意图">
    <defs>
      <marker id="arr-s2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--ai-text-secondary)"/>
      </marker>
    </defs>

    <!-- Top Panel: Single Stage -->
    <rect x="14" y="10" width="692" height="118" rx="10" fill="var(--ai-card-surface)" stroke="var(--ai-card-border)"/>
    <text x="28" y="32" font-size="12.5" font-weight="700" fill="var(--ai-text-primary)">单阶段 · grid = (M,)（大 M 场景，如 M = 4096）：1 个 Block 靠 for 循环刷完一整行</text>

    <rect x="28" y="48" width="102" height="48" rx="6" fill="var(--ai-accent-bg)" stroke="var(--ai-accent)" stroke-width="1.4"/>
    <text x="79" y="68" text-anchor="middle" font-size="11.5" font-weight="700" font-family="var(--ak-mono)" fill="var(--ai-accent)">Block pid0</text>
    <text x="79" y="85" text-anchor="middle" font-size="10" fill="var(--ai-text-secondary)">片上 acc (fp32)</text>

    <line x1="132" y1="72" x2="152" y2="72" stroke="var(--ai-text-secondary)" stroke-width="1.4" marker-end="url(#arr-s2)"/>

    <g font-family="var(--ak-mono)" text-anchor="middle">
      <rect x="156" y="48" width="98" height="48" rx="5" fill="var(--ai-accent-bg)" stroke="var(--ai-accent)"/>
      <text x="205" y="68" font-size="11" font-weight="700" fill="var(--ai-accent)">t = 0</text>
      <text x="205" y="84" font-size="10" fill="var(--ai-text-secondary)">0 .. B-1</text>

      <rect x="262" y="48" width="98" height="48" rx="5" fill="var(--ai-accent-bg)" stroke="var(--ai-accent)"/>
      <text x="311" y="68" font-size="11" font-weight="700" fill="var(--ai-accent)">t = 1</text>
      <text x="311" y="84" font-size="10" fill="var(--ai-text-secondary)">B .. 2B-1</text>

      <rect x="368" y="48" width="98" height="48" rx="5" fill="var(--ai-accent-bg)" stroke="var(--ai-accent)"/>
      <text x="417" y="68" font-size="11" font-weight="700" fill="var(--ai-accent)">t = 2</text>
      <text x="417" y="84" font-size="10" fill="var(--ai-text-secondary)">2B .. 3B-1</text>

      <rect x="474" y="48" width="98" height="48" rx="5" fill="var(--ai-accent-bg)" stroke="var(--ai-accent)" stroke-dasharray="4 3"/>
      <text x="523" y="68" font-size="11" font-weight="700" fill="var(--ai-accent)">t = ...</text>
      <text x="523" y="84" font-size="10" fill="var(--ai-text-secondary)">... N-1</text>
    </g>

    <line x1="576" y1="72" x2="612" y2="72" stroke="var(--ai-text-secondary)" stroke-width="1.4" marker-end="url(#arr-s2)"/>
    <text x="594" y="64" text-anchor="middle" font-size="9.5" font-family="var(--ak-mono)" fill="var(--ai-text-secondary)">tl.sum</text>

    <rect x="616" y="54" width="76" height="36" rx="6" fill="rgba(5,150,105,0.14)" stroke="var(--ai-ok)" stroke-width="1.4"/>
    <text x="654" y="76" text-anchor="middle" font-size="11" font-weight="700" font-family="var(--ak-mono)" fill="var(--ai-ok)">out[pid0]</text>
    <text x="364" y="114" text-anchor="middle" font-size="11" fill="var(--ai-text-secondary)">单块循环复用同一片上 acc 向量（零跨线程通信），出循环做唯一一次 tl.sum</text>

    <!-- Bottom Panel: Two Stage Split-N -->
    <rect x="14" y="142" width="692" height="166" rx="10" fill="var(--ai-card-surface)" stroke="var(--ai-card-border)"/>
    <text x="28" y="164" font-size="12.5" font-weight="700" fill="var(--ai-text-primary)">两阶段 Split-N（小 M 大 N，如 M = 10, N = 10⁶）：Stage 1 grid = (M, S) 跨 SM 空间并行</text>

    <!-- Grid-Stride Loop row strip: 6 chunks -->
    <g font-family="var(--ak-mono)" text-anchor="middle">
      <rect x="28" y="182" width="64" height="38" rx="5" fill="var(--ai-accent-bg)" stroke="var(--ai-accent)" stroke-width="1.4"/>
      <text x="60" y="198" font-size="10.5" font-weight="700" fill="var(--ai-accent)">S0 · t0</text>
      <text x="60" y="212" font-size="9.5" fill="var(--ai-text-secondary)">0..B-1</text>

      <rect x="98" y="182" width="64" height="38" rx="5" fill="rgba(5,150,105,0.14)" stroke="var(--ai-ok)" stroke-width="1.4"/>
      <text x="130" y="198" font-size="10.5" font-weight="700" fill="var(--ai-ok)">S1 · t0</text>
      <text x="130" y="212" font-size="9.5" fill="var(--ai-text-secondary)">B..2B-1</text>

      <rect x="168" y="182" width="64" height="38" rx="5" fill="rgba(217,119,6,0.14)" stroke="var(--ai-warn)" stroke-width="1.4"/>
      <text x="200" y="198" font-size="10.5" font-weight="700" fill="var(--ai-warn)">S2 · t0</text>
      <text x="200" y="212" font-size="9.5" fill="var(--ai-text-secondary)">2B..3B-1</text>

      <rect x="238" y="182" width="64" height="38" rx="5" fill="var(--ai-accent-bg)" stroke="var(--ai-accent)" stroke-width="1.4"/>
      <text x="270" y="198" font-size="10.5" font-weight="700" fill="var(--ai-accent)">S0 · t1</text>
      <text x="270" y="212" font-size="9.5" fill="var(--ai-text-secondary)">3B..4B-1</text>

      <rect x="308" y="182" width="64" height="38" rx="5" fill="rgba(5,150,105,0.14)" stroke="var(--ai-ok)" stroke-width="1.4"/>
      <text x="340" y="198" font-size="10.5" font-weight="700" fill="var(--ai-ok)">S1 · t1</text>
      <text x="340" y="212" font-size="9.5" fill="var(--ai-text-secondary)">4B..5B-1</text>

      <rect x="378" y="182" width="64" height="38" rx="5" fill="rgba(217,119,6,0.14)" stroke="var(--ai-warn)" stroke-width="1.4"/>
      <text x="410" y="198" font-size="10.5" font-weight="700" fill="var(--ai-warn)">S2 · t1</text>
      <text x="410" y="212" font-size="9.5" fill="var(--ai-text-secondary)">5B..6B-1</text>
    </g>

    <!-- Grid-stride arc for S0 -->
    <path d="M 60 222 Q 165 248 268 223" fill="none" stroke="var(--ai-accent)" stroke-width="1.5" stroke-dasharray="4 2"/>
    <text x="165" y="247" text-anchor="middle" font-size="10.5" font-family="var(--ak-mono)" fill="var(--ai-accent)">步长 = num_splits × BLOCK_SIZE</text>

    <!-- Arrow to partial_sums -->
    <line x1="444" y1="201" x2="460" y2="201" stroke="var(--ai-text-secondary)" stroke-width="1.4" marker-end="url(#arr-s2)"/>

    <!-- partial_sums box -->
    <rect x="464" y="176" width="98" height="72" rx="6" fill="var(--ai-card-bg)" stroke="var(--ai-card-border)" stroke-width="1.3"/>
    <text x="513" y="193" text-anchor="middle" font-size="10.5" font-weight="700" font-family="var(--ak-mono)" fill="var(--ai-text-primary)">partial (fp32)</text>
    <g font-family="var(--ak-mono)" text-anchor="middle" font-size="10" font-weight="700">
      <rect x="471" y="201" width="25" height="22" rx="3" fill="var(--ai-accent-bg)" stroke="var(--ai-accent)"/>
      <text x="483.5" y="216" fill="var(--ai-accent)">p0</text>
      <rect x="500.5" y="201" width="25" height="22" rx="3" fill="rgba(5,150,105,0.14)" stroke="var(--ai-ok)"/>
      <text x="513" y="216" fill="var(--ai-ok)">p1</text>
      <rect x="530" y="201" width="25" height="22" rx="3" fill="rgba(217,119,6,0.14)" stroke="var(--ai-warn)"/>
      <text x="542.5" y="216" fill="var(--ai-warn)">p2</text>
    </g>
    <text x="513" y="240" text-anchor="middle" font-size="9.5" font-family="var(--ak-mono)" fill="var(--ai-text-secondary)">pid0*S + pid1</text>

    <!-- Arrow Stage 2 -->
    <line x1="566" y1="212" x2="614" y2="212" stroke="var(--ai-text-secondary)" stroke-width="1.4" marker-end="url(#arr-s2)"/>
    <text x="590" y="202" text-anchor="middle" font-size="9.5" font-family="var(--ak-mono)" fill="var(--ai-text-secondary)">Stage 2</text>

    <!-- Output -->
    <rect x="618" y="194" width="76" height="36" rx="6" fill="rgba(5,150,105,0.14)" stroke="var(--ai-ok)" stroke-width="1.4"/>
    <text x="656" y="216" text-anchor="middle" font-size="11" font-weight="700" font-family="var(--ak-mono)" fill="var(--ai-ok)">out[pid0]</text>

    <!-- SM parallel legend chips -->
    <g font-size="10.5" fill="var(--ai-text-secondary)">
      <rect x="28" y="266" width="92" height="26" rx="5" fill="var(--ai-accent-bg)" stroke="var(--ai-accent)"/>
      <text x="74" y="283" text-anchor="middle" font-family="var(--ak-mono)" fill="var(--ai-accent)">S0 → SM #a</text>
      <rect x="130" y="266" width="92" height="26" rx="5" fill="rgba(5,150,105,0.14)" stroke="var(--ai-ok)"/>
      <text x="176" y="283" text-anchor="middle" font-family="var(--ak-mono)" fill="var(--ai-ok)">S1 → SM #b</text>
      <rect x="232" y="266" width="92" height="26" rx="5" fill="rgba(217,119,6,0.14)" stroke="var(--ai-warn)"/>
      <text x="278" y="283" text-anchor="middle" font-family="var(--ak-mono)" fill="var(--ai-warn)">S2 → SM #c</text>
      <text x="338" y="283">同一行拆给多 SM 并行吃满带宽，Stage 2 直接复用单阶段 Kernel</text>
    </g>
  </svg>
</div>
{% endraw %}

下面是 Stage 1 Kernel 与按 SM 数量自动路由的 Host Wrapper（Stage 2 直接复用第二节的 `sum_last_dim_kernel`）：

```python
@triton.jit
def sum_stage1_kernel(
    x_ptr, partial_ptr, N, num_splits,
    stride_xm, stride_xn, stride_pm, stride_pn,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1).to(tl.int64)

    row_start_ptr = x_ptr + row_idx * stride_xm
    col_offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # 网格跨步循环（Grid-Stride Loop）
    start_col = split_id * BLOCK_SIZE
    step_col = num_splits * BLOCK_SIZE
    for col_base in range(start_col, N, step_col):
        cols = col_base + col_offsets
        mask = cols < N
        ptrs = row_start_ptr + cols.to(tl.int64) * stride_xn
        val = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        acc += val

    local_sum = tl.sum(acc, axis=0)
    tl.store(
        partial_ptr + row_idx * stride_pm + split_id * stride_pn,
        local_sum,
    )

def triton_sum_smart(x: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    assert x.is_cuda
    orig_shape = x.shape
    N = orig_shape[-1]
    x_2d = x.reshape(-1, N)
    M = x_2d.shape[0]

    out_dtype = dtype if dtype is not None else x.dtype
    out = torch.empty(orig_shape[:-1], device=x.device, dtype=out_dtype)
    if M == 0:
        return out

    out_1d = out.view(-1)
    num_sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    BLOCK_SIZE = 1024

    # 每个 split 至少处理 4 * BLOCK_SIZE 个元素才值得拆分
    max_useful_splits = max(1, triton.cdiv(N, BLOCK_SIZE * 4))
    desired_splits = triton.cdiv(num_sms * 4, M)
    num_splits = min(desired_splits, max_useful_splits)

    if num_splits <= 1:
        sum_last_dim_kernel[(M,)](
            x_2d, out_1d, N,
            x_2d.stride(0), x_2d.stride(1), out_1d.stride(0),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

    partial = torch.empty((M, num_splits), device=x.device, dtype=torch.float32)
    sum_stage1_kernel[(M, num_splits)](
        x_2d, partial, N, num_splits,
        x_2d.stride(0), x_2d.stride(1), partial.stride(0), partial.stride(1),
        BLOCK_SIZE=BLOCK_SIZE,
    )
    stage2_block = min(1024, triton.next_power_of_2(num_splits))
    sum_last_dim_kernel[(M,)](
        partial, out_1d, num_splits,
        partial.stride(0), partial.stride(1), out_1d.stride(0),
        BLOCK_SIZE=stage2_block,
    )
    return out
```

### 1. 寻址与切分

1. **二维网格怎么算地址**：维度 0 仍是一行一工，行首地址用 `row_idx * stride_xm`（不是乘 `BLOCK_SIZE`）；维度 1 是分块号 `split_id`，写 `partial` 偏移必须是 `row_idx * stride_pm + split_id * stride_pn`（连续布局即 `pid0 * num_splits + pid1`，漏加 `split_id` 会互相覆盖第 0 格）。`M` 够大时 `num_splits <= 1` 自动退回单阶段，避免多一次 HBM 读写与 Launch 开销。
2. **为什么用固定 `num_splits` + 网格跨步循环，而不是无循环切 `K = cdiv(N, BLOCK_SIZE)`**：若 `N = 10_000_000, BLOCK_SIZE = 1024`，无循环会切出 `K = 9766`，`partial` 变胖且 Stage 2 仍要循环近万次；网格跨步循环**把 `num_splits` 锁定在刚好喂满 SM 的规模**（几十到几百），各 split 负载均衡，Stage 2 一趟即可归约完。

### 2. 为什么默认两阶段，而不直接 `tl.atomic_add`？

用 `tl.atomic_add` 把 `local_sum` 直接累加进 `out` 确实也是可行方案——它能省掉一次 Kernel Launch 和 `partial` 显存分配，在争用不严重且不要求确定性时实测甚至可能更快。但通用归约库默认仍选两阶段（且 `partial` 强制用 `fp32` 防提前截断），主要是三点工程考量：① `M` 极小时几百个 Block 抢写同一个地址会在 L2 原子单元严重排队，两阶段反更稳更快（Stage 2 仅几微秒）；② 满足精度对齐的确定性要求；③ 容易泛化到 Softmax / FlashDecoding 等多统计量联合归约（原子加写不了）。

{% note warning %}
**附：既然是“原子操作”，为什么反而会导致结果随机？**

单线程内不存在竞态，不需要原子操作；GPU 的原子操作解决的是多线程并发写同一地址的冲突（按作用域分同 Block 共享内存原子与跨 Block 全局内存原子；Triton 块内归约由 `tl.sum` 接管，手写 `tl.atomic_add` 基本都用于跨 Block 写 HBM）。

**原子操作只保证“互斥不丢数”，不保证“谁先谁后”**。不同 SM 上的 Block 到达同一地址的先后顺序每次运行都随机，而浮点加法不满足结合律（`(a + b) + c ≠ a + (b + c)`）。以 `fp32`（约 7 位有效数字）为例：
- 顺序 1：`(1e8 + (-1e8)) + 1.0 = 0.0 + 1.0 = 1.0`
- 顺序 2：`(1e8 + 1.0) + (-1e8) = 1e8 - 1e8 = 0.0`（`1.0` 被大数吃掉）

两阶段归约把局部和存进固定槽位 `partial[0..K-1]`，Stage 2 每次按完全固定的树状顺序汇总，因此结果 bit-wise 可复现——这也是精度对齐和确定性模式下必须禁用原子加的根本原因。
{% endnote %}

### 3. 片上片外边界与调参限制

1. **`local_sum` 与 `partial_sums` 的边界**：
   - `local_sum` 在片上：经 `tl.sum` 塌缩成寄存器标量，片上没有 `stride`/连续性概念；块内归约若用到 SRAM，Bank Conflict 的 Swizzling 由 Triton 自动处理。
   - `partial_sums` 在片外 HBM：合并访存只在**同一 Warp 内 32 个线程访问连续地址**时触发。Stage 1 读 `x` 吃满合并加载；写 `partial_sums` 时每个 Block 仅写 1 个标量（4 B），跨 Block 不存在合并写，但读写比高达上万比一，这笔耗时可忽略。
2. **`num_splits` 不能直接放进 Stage 1 的 `@triton.autotune`**：一是 `partial = torch.empty((M, num_splits), ...)` 在 Host 侧提前分配，`autotune` 不会动态改缓冲区形状；二是 `@triton.autotune` 只测单个 Kernel，看不到 `num_splits` 增大后 Stage 2 变慢的开销。工程上通常在 Host 用 SM 启发式公式计算，若需搜索则在 Host 侧打包两阶段做端到端 benchmark。

到这里，单阶段与两阶段的算法骨架已经定型。但前面所有代码都硬编码了 `BLOCK_SIZE = 1024`，也没动过另一个关键参数 `num_warps`——下面进入底层的硬件调优账本。

## 四、硬件账本：寄存器、向量化、ILP 与 Occupancy

Triton 默认 `num_warps = 4`。要把调优从盲猜参数变成算账，只需要算清下面四个硬件机制。

### 1. `BLOCK_SIZE` 越大，单线程是更轻松还是更累？

在 Triton 里，`num_warps` 决定单个 Block 的物理线程总数（1 Warp = 32 线程，`num_warps = 4` 即 128 线程），`BLOCK_SIZE` 决定单趟搬运的元素个数。两者直接给出单线程负载：

$$\text{单线程元素数} = \frac{\text{BLOCK\_SIZE}}{\text{num\_warps} \times 32}$$

当 `num_warps` 固定时，**`BLOCK_SIZE` 越大，每个线程背在手里的数据越多，寄存器压力越大**（不是越轻松）。例如 `num_warps = 4`、`BLOCK_SIZE = 8192` 时，每线程要负责 64 个元素——单是 `fp32` 累加器 `acc` 就占 64 个 32-bit 寄存器，加上同时存活的 `val`、指针与掩码，轻松冲到 150+ 寄存器/线程。

{% note warning %}
**寄存器的两个硬件视角：Spilling vs Occupancy**

评估寄存器压力必须同时看两道红线（以 A100 为例）：
- **单线程逻辑上限（255 个 32-bit 寄存器）→ 管溢出（Register Spilling）**：一旦单线程需求超过 255，编译器被迫把溢出的变量丢到 Local Memory（实际落到 HBM/L2），算子瞬间多出额外显存读写，性能断崖下跌；若片上资源直接超限则会报 `Out of Resources`。
- **单 SM 物理总池（65,536 个 32-bit 寄存器 / 256 KB）→ 管驻留 Block 数（Occupancy）**：哪怕单线程只用 160 个（远未溢出），整个 SM 也最多只能同时塞下 `65536 / 160 ≈ 409` 个线程（对 128 线程的 Block 仅能驻留 3 个，Occupancy 跌到 20%）。一旦这 3 个 Block 同时在等 HBM，SM 只能空转。
{% endnote %}

### 2. 128-bit 向量化加载与 ILP：为什么 1D `sum` 常要拉到 `1024~4096`？

GPU 底层单次最宽的加载指令是 128-bit（16 字节），即单线程一次最多搬 8 个 `fp16` 或 4 个 `fp32`。只要 `stride_xn == 1` 且起始地址/块大小满足 16 字节对齐（必要时用 `tl.multiple_of` / `tl.max_contiguous` 提示编译器），Triton 编译器会自动发射 `LDG.E.128` 宽加载指令。

算两笔账就能看出为什么 1D `sum` 的 `BLOCK_SIZE` 往往不能太小：
- **吃满单条宽加载的门槛**：`num_warps = 4`（128 线程）读 `fp16` 时，每人发 1 条 128-bit load（8 个 `fp16`），整块一次齐射就是 `128 × 8 = 1024` 个元素。若设 `BLOCK_SIZE = 256`，每人只搬 2 个 `fp16`（32-bit），连 128-bit 宽加载都没吃满。
- **继续拉大到 `2048~4096` 的收益**：借助单线程 ILP 重叠隐藏 HBM 延迟，同时把 `for` 循环本身的分支和地址更新开销砍到 1/4。

{% note info %}
**什么是单线程 ILP（指令级并行）？**

HBM 单次访存延迟约 400 个时钟周期。GPU 的 `LDG.E.128 R0, [addr]` 是**非阻塞异步发射**——发完指令只给目标寄存器 `R0` 打一个记分牌（Scoreboard）“数据未就绪”标记，流水线不会立刻停住。只要下一条指令 `LDG.E.128 R4, [addr+...]` 不去读 `R0`，Warp 调度器紧接着就能连续发出第 2、3、4 条，直到后面 `FADD` 真正消费 `R0` 时才停下来等。

当 `BLOCK_SIZE = 4096`、`num_warps = 4`（每人 32 个 `fp16`）时，每线程连发 4 条互不依赖的 `128-bit` load 同时在途（in-flight），把单次 400 周期的等待重叠掩盖——它与多线程切换（Occupancy）共同构成 GPU 隐藏显存延迟的两条腿。
{% endnote %}

{% raw %}
<div class="ai-svg-card">
  <div class="ai-widget-header" style="margin-bottom:0.75rem;">
    <span class="ai-widget-badge">LATENCY HIDING</span>
    <span class="ai-widget-title">单线程 ILP 时间轴对比：串行 1 条 Load vs 记分牌连发 4 条 Load（num_warps = 4, fp16）</span>
  </div>
  <svg viewBox="0 0 720 226" role="img" aria-label="单线程ILP异步发射4条128-bit Load与串行1条Load的时间轴对比">
    <!-- Time axis header -->
    <g font-family="var(--ak-mono)" font-size="10" fill="var(--ai-text-secondary)">
      <line x1="126" y1="22" x2="696" y2="22" stroke="var(--ai-card-border)" stroke-width="1"/>
      <text x="126" y="15">0</text>
      <line x1="330" y1="18" x2="330" y2="216" stroke="var(--ai-card-border)" stroke-dasharray="3 3"/>
      <text x="330" y="15" text-anchor="middle">~400 cycles</text>
      <line x1="590" y1="18" x2="590" y2="216" stroke="var(--ai-card-border)" stroke-dasharray="3 3"/>
      <text x="590" y="15" text-anchor="middle">~800 cycles</text>
    </g>

    <!-- Lane 1: BLOCK_SIZE = 1024 -->
    <text x="16" y="54" font-size="11.5" font-weight="700" font-family="var(--ak-mono)" fill="var(--ai-text-primary)">BLOCK=1024</text>
    <text x="16" y="70" font-size="10" fill="var(--ai-text-secondary)">每线程 1 条 Load</text>

    <g font-family="var(--ak-mono)" font-size="10" text-anchor="middle">
      <rect x="126" y="42" width="30" height="28" rx="4" fill="var(--ai-accent)" />
      <text x="141" y="60" fill="#fff" font-weight="700">L0</text>

      <rect x="158" y="42" width="170" height="28" rx="4" fill="var(--ai-card-surface)" stroke="var(--ai-card-border)" stroke-dasharray="4 3"/>
      <text x="243" y="60" fill="var(--ai-text-secondary)">等 HBM 返回 (~400c)</text>

      <rect x="330" y="42" width="54" height="28" rx="4" fill="rgba(5,150,105,0.16)" stroke="var(--ai-ok)"/>
      <text x="357" y="60" fill="var(--ai-ok)" font-weight="700">算+循环</text>

      <rect x="388" y="42" width="30" height="28" rx="4" fill="var(--ai-accent)"/>
      <text x="403" y="60" fill="#fff" font-weight="700">L1</text>

      <rect x="420" y="42" width="170" height="28" rx="4" fill="var(--ai-card-surface)" stroke="var(--ai-card-border)" stroke-dasharray="4 3"/>
      <text x="505" y="60" fill="var(--ai-text-secondary)">再等一轮 HBM (~400c)</text>

      <rect x="592" y="42" width="54" height="28" rx="4" fill="rgba(5,150,105,0.16)" stroke="var(--ai-ok)"/>
      <text x="619" y="60" fill="var(--ai-ok)" font-weight="700">算+循环</text>
    </g>

    <line x1="16" y1="88" x2="696" y2="88" stroke="var(--ai-card-border)" stroke-width="1"/>

    <!-- Lane 2: BLOCK_SIZE = 4096 -->
    <text x="16" y="138" font-size="11.5" font-weight="700" font-family="var(--ak-mono)" fill="var(--ai-accent)">BLOCK=4096</text>
    <text x="16" y="154" font-size="10" fill="var(--ai-text-secondary)">每线程 4 条 Load</text>
    <text x="16" y="169" font-size="10" fill="var(--ai-text-secondary)">(记分牌异步连发)</text>

    <g font-family="var(--ak-mono)" font-size="10" text-anchor="middle">
      <!-- L0 -->
      <rect x="126" y="104" width="28" height="20" rx="4" fill="var(--ai-accent)"/>
      <text x="140" y="118" fill="#fff" font-weight="700">L0</text>
      <rect x="156" y="104" width="172" height="20" rx="4" fill="var(--ai-accent-bg)" stroke="var(--ai-accent)"/>
      <text x="242" y="118" fill="var(--ai-accent)">in-flight (~400c)</text>

      <!-- L1 -->
      <rect x="142" y="129" width="28" height="20" rx="4" fill="var(--ai-accent)"/>
      <text x="156" y="143" fill="#fff" font-weight="700">L1</text>
      <rect x="172" y="129" width="172" height="20" rx="4" fill="var(--ai-accent-bg)" stroke="var(--ai-accent)"/>
      <text x="258" y="143" fill="var(--ai-accent)">in-flight (~400c)</text>

      <!-- L2 -->
      <rect x="158" y="154" width="28" height="20" rx="4" fill="var(--ai-accent)"/>
      <text x="172" y="168" fill="#fff" font-weight="700">L2</text>
      <rect x="188" y="154" width="172" height="20" rx="4" fill="var(--ai-accent-bg)" stroke="var(--ai-accent)"/>
      <text x="274" y="168" fill="var(--ai-accent)">in-flight (~400c)</text>

      <!-- L3 -->
      <rect x="174" y="179" width="28" height="20" rx="4" fill="var(--ai-accent)"/>
      <text x="188" y="193" fill="#fff" font-weight="700">L3</text>
      <rect x="204" y="179" width="172" height="20" rx="4" fill="var(--ai-accent-bg)" stroke="var(--ai-accent)"/>
      <text x="290" y="193" fill="var(--ai-accent)">in-flight (~400c)</text>

      <!-- Burst compute -->
      <rect x="382" y="104" width="106" height="95" rx="6" fill="rgba(5,150,105,0.16)" stroke="var(--ai-ok)" stroke-width="1.4"/>
      <text x="435" y="146" fill="var(--ai-ok)" font-weight="700">连续 FADD × 4</text>
      <text x="435" y="164" fill="var(--ai-text-secondary)" font-size="9.5">+ 仅 1 次循环跳转</text>
    </g>

    <!-- Right annotation -->
    <g font-size="11" fill="var(--ai-text-primary)">
      <text x="502" y="142" font-weight="700" fill="var(--ai-ok)">4 笔 HBM 等待几乎完全重叠</text>
      <text x="502" y="162" font-size="10.5" fill="var(--ai-text-secondary)">搬运 4 倍数据，耗时却接近 1 趟；</text>
      <text x="502" y="180" font-size="10.5" fill="var(--ai-text-secondary)">同时把 for 循环开销压到 1/4。</text>
    </g>
  </svg>
</div>
{% endraw %}

> 辨析：为什么 GEMM 常见 `BLOCK_SIZE = 64~256`，而 1D `sum` 常选 `1024~4096`？因为 GEMM 是二维 Tile，边长 `128 × 64` 实际是 8192 个元素；1D `sum` 只有一维，`BLOCK_SIZE = 128` 就是实打实的 128 个元素，两者量级完全不同。

### 3. `num_warps` 跷跷板与 `dtype` 边界

- **`num_warps` 调大**（如 `4 → 8`，128 → 256 线程）：配合大 `BLOCK_SIZE`（2048/4096）把单线程寄存器压力砍半，保住不溢出并维持 Occupancy。
- **`num_warps` 过大**（如 `BLOCK_SIZE = 128` 却配 `num_warps = 8`）：256 线程里 128 个全程空转，白白占掉 SM 的 Warp 并发槽位（A100 上限 64 Warp/SM），把单 SM 可驻留的有效 Block 数直接砍半，且 `tl.sum` 跨 8 Warp 归约多一层同步开销。

因为硬件容量和总线位宽按字节算，而 `BLOCK_SIZE` 按元素个数算，不同 `dtype` 对优化的影响可以干净地划成两张账：

| 类别 | 受 `dtype` 影响（字节账） | 不受 `dtype` 影响（结构账） |
| :--- | :--- | :--- |
| **访存与带宽** | 128-bit 宽加载满载门槛（128 线程齐射 1 条：`fp32` 需 512、`fp16` 需 1024、`fp8` 需 2048） | 合并访存原则（`stride_xn == 1`）与 `int64` 防偏移溢出 |
| **片上容量** | `val` 读入缓冲与 SRAM 占用（同样 `4096 / nw8`，`fp16` 每线程发 2 条 load 占 8 寄存器，`fp32` 翻倍为 4 条 load 占 16 寄存器） | SM 的 64 Warp/SM 线程槽位配额与线程空转判定 |
| **执行与调度** | 精度保护（`fp16/bf16/fp8` 需转 `fp32` 累加）与计算通路切换（如 Tensor Core） | 宏观并行路由（大 `M` 单阶段 vs 小 `M` 两阶段）、Grid vs `for` 骨架、循环外单次 `tl.sum` |

## 五、总结：`@triton.autotune` 到底 tune 了什么

把第四节的硬件账本落回代码，给第二节的单阶段 `sum_last_dim_kernel` 挂上 `@triton.autotune`：

```python
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 256}, num_warps=2),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=8),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8),
    ],
    key=["N"],
)
@triton.jit
def sum_last_dim_kernel(
    x_ptr, out_ptr, N,
    stride_xm, stride_xn, stride_out,
    BLOCK_SIZE: tl.constexpr,
):
    ...  # Kernel 体与第二节完全一致
```

> 注：挂上 `@triton.autotune` 且 `configs` 已包含 `BLOCK_SIZE` 后，Wrapper 调用时不能再手动传入 `BLOCK_SIZE=...`，否则会触发重复参数报错。

### 1. 三根核心旋钮的权衡账本

一句话概括 Triton 调优的底层分工：**`BLOCK_SIZE` 划数据，`num_warps` 划物理线程，`num_stages` 划软件流水预取深度。**

| 旋钮 | 控制什么 | 调大的收益 | 调大的代价 | 在 `sum` 中的权重 |
| :--- | :--- | :--- | :--- | :--- |
| `BLOCK_SIZE` | 单趟搬运的元素个数 | 吃满 128-bit 宽加载、拉高单线程 ILP、减少 `for` 循环次数 | 单线程寄存器暴涨（Spilling）、单 SM 驻留 Block 数下降（Occupancy 跌） | 核心 |
| `num_warps` | 单块物理线程数（`32 × n`） | 摊薄大 `BLOCK_SIZE` 的单线程寄存器占用 | `BLOCK_SIZE` 小时线程空转白占 SM Warp 槽位、增加块内归约同步开销 | 核心（与 `BLOCK_SIZE` 联动） |
| `num_stages` | `for` 循环异步预取级数 | 让“算第 `t` 趟”与“搬第 `t+1` 趟”重叠隐藏访存延迟 | 每多一级多占一份片上缓冲（SRAM/寄存器），易压低 Occupancy | 计算重的 GEMM 极关键，纯 `sum` 收益较弱 |

{% note info %}
**补充：`num_stages` 是怎么挂钩 `for` 循环生效的？**

它直接作用于 Kernel 里自己写的 `for` 循环（没有循环则无处生效），本质是编译器自动做一次多缓冲软件流水线改写。

原始循环等价于 `num_stages = 1`（每趟串行等数据回来再算）：
```python
for t in range(0, T):
    buf = load(t); wait(buf); acc += compute(buf)
```

设为 `num_stages = 3` 后（全局配在 `triton.Config`，或对单个循环用 `tl.range(..., num_stages=3)`），编译器会开辟 3 份环形片上缓冲 `buf[0..2]`，自动改写成：
```python
# 1. Prologue：进循环前先预发前 2 趟异步搬运，不等结果
async_load(t=0 -> buf[0])
async_load(t=1 -> buf[1])

# 2. 主循环：消费第 t 趟的同时，后台提前搬第 t+2 趟
for t in range(0, T):
    if t + 2 < T:
        async_load(t + 2 -> buf[(t + 2) % 3])
    wait(buf[t % 3])
    acc += compute(buf[t % 3])
```
级数越大，多趟搬运与计算重叠越深，但片上缓冲槽位也按级数倍增。
{% endnote %}

{% raw %}
<div class="ai-widget" id="triton-sum-calc">
  <div class="ai-widget-header">
    <span class="ai-widget-badge">INTERACTIVE CALCULATOR</span>
    <span class="ai-widget-title">1D Sum 调优账本实时测算（A100 SM 参考：65,536 Regs / 64 Warps / 32 Blocks）</span>
  </div>
  <div class="ai-widget-controls" style="grid-template-columns:repeat(3,minmax(0,1fr));">
    <label class="ai-ctrl">
      输入 dtype
      <select id="ts-dtype">
        <option value="2" selected>fp16 / bf16 (2 B)</option>
        <option value="4">fp32 (4 B)</option>
        <option value="1">fp8 (1 B)</option>
      </select>
    </label>
    <label class="ai-ctrl">
      BLOCK_SIZE（数据块）
      <select id="ts-bs">
        <option value="128">128</option>
        <option value="256">256</option>
        <option value="512">512</option>
        <option value="1024" selected>1024</option>
        <option value="2048">2048</option>
        <option value="4096">4096</option>
        <option value="8192">8192</option>
      </select>
    </label>
    <label class="ai-ctrl">
      num_warps（线程数）
      <select id="ts-nw">
        <option value="1">1 (32 threads)</option>
        <option value="2">2 (64 threads)</option>
        <option value="4" selected>4 (128 threads)</option>
        <option value="8">8 (256 threads)</option>
        <option value="16">16 (512 threads)</option>
      </select>
    </label>
  </div>
  <div class="ai-widget-metrics">
    <div class="ai-metric-box">
      <div class="ai-metric-label">每线程负载 &amp; 宽加载</div>
      <div class="ai-metric-value" id="ts-m-load">8 elem / 1×128b</div>
      <div class="ai-metric-sub" id="ts-m-load-sub">每线程搬运 16 B，刚好吃满 1 条 LDG.E.128</div>
    </div>
    <div class="ai-metric-box">
      <div class="ai-metric-label">估算每线程寄存器</div>
      <div class="ai-metric-value" id="ts-m-reg">40 / 255</div>
      <div class="ai-metric-sub" id="ts-m-reg-sub">acc(fp32) + val 缓冲 + 寻址开销（对齐 8）</div>
    </div>
    <div class="ai-metric-box">
      <div class="ai-metric-label">单 SM 驻留 &amp; Occupancy</div>
      <div class="ai-metric-value" id="ts-m-occ">12 Blk · 75%</div>
      <div class="ai-metric-sub" id="ts-m-occ-sub">受限于 SM 寄存器池（65,536）</div>
    </div>
  </div>
  <div class="ai-bar-wrap">
    <div class="ai-bar-caption">
      <span id="ts-verdict-label">调优诊断</span>
      <span id="ts-verdict-tag">均衡配置</span>
    </div>
    <div class="ai-bar-track">
      <div class="ai-bar-seg" id="ts-occ-bar" style="width:75%;background:var(--ai-ok);"></div>
    </div>
    <div class="ai-metric-sub" id="ts-verdict-desc" style="margin-top:0.5rem;"></div>
  </div>
</div>
<script>
(function() {
  var root = document.getElementById("triton-sum-calc");
  if (!root) return;
  var elDtype = document.getElementById("ts-dtype");
  var elBs = document.getElementById("ts-bs");
  var elNw = document.getElementById("ts-nw");

  var mLoad = document.getElementById("ts-m-load");
  var mLoadSub = document.getElementById("ts-m-load-sub");
  var mReg = document.getElementById("ts-m-reg");
  var mRegSub = document.getElementById("ts-m-reg-sub");
  var mOcc = document.getElementById("ts-m-occ");
  var mOccSub = document.getElementById("ts-m-occ-sub");
  var vTag = document.getElementById("ts-verdict-tag");
  var vBar = document.getElementById("ts-occ-bar");
  var vDesc = document.getElementById("ts-verdict-desc");

  function update() {
    var bytes = Number(elDtype.value);
    var bs = Number(elBs.value);
    var nw = Number(elNw.value);
    var threads = nw * 32;
    var elems = bs / threads;
    var perThreadBytes = elems * bytes;

    // 1. Load width & ILP
    if (elems < 1) {
      var idle = threads - bs;
      mLoad.textContent = elems.toFixed(2) + " elem（空转）";
      mLoad.style.color = "var(--ai-danger)";
      mLoadSub.textContent = idle + " 个线程全程闲置，白占 SM Warp 槽位";
    } else {
      var ldg128 = perThreadBytes / 16;
      if (perThreadBytes < 16) {
        mLoad.textContent = elems + " elem · " + (perThreadBytes * 8) + "-bit";
        mLoad.style.color = "var(--ai-warn)";
        mLoadSub.textContent = "单线程仅 " + perThreadBytes + " B，未吃满 128-bit 宽加载";
      } else {
        mLoad.textContent = elems + " elem · " + ldg128 + "×128b";
        mLoad.style.color = "var(--ai-ok)";
        mLoadSub.textContent = ldg128 === 1
          ? "每线程 16 B，刚好吃满 1 条 LDG.E.128"
          : "每线程 " + perThreadBytes + " B，连发 " + ldg128 + " 条宽加载吃 ILP";
      }
    }

    // 2. Estimated registers per thread (acc fp32 + raw val + ptr/mask overhead)
    var effElems = Math.max(1, Math.ceil(elems));
    var accRegs = effElems;
    var valRegs = Math.max(1, Math.ceil(effElems * (bytes / 4)));
    var overhead = Math.ceil(effElems * 0.5) + 24;
    var rawRegs = accRegs + valRegs + overhead;
    var regsPerThread = Math.ceil(rawRegs / 8) * 8;
    var spilled = rawRegs > 255;

    if (spilled) {
      mReg.textContent = "~" + rawRegs + " > 255";
      mReg.style.color = "var(--ai-danger)";
      mRegSub.textContent = "超出单线程 255 上限，触发 Register Spilling";
    } else {
      mReg.textContent = "~" + regsPerThread + " / 255";
      mReg.style.color = regsPerThread >= 144 ? "var(--ai-warn)" : "var(--ai-text-primary)";
      mRegSub.textContent = "acc " + accRegs + " + val " + valRegs + " + 寻址/掩码 ~" + overhead;
    }

    // 3. A100 SM Occupancy (65536 regs, 64 warps, 32 blocks)
    var cappedRegs = Math.min(255, regsPerThread);
    var blkByReg = Math.floor(65536 / (cappedRegs * threads));
    var blkByWarp = Math.floor(64 / nw);
    var blkByMax = 32;
    var residentBlks = Math.max(1, Math.min(blkByReg, blkByWarp, blkByMax));
    var occPct = Math.round(((residentBlks * nw) / 64) * 100);
    var limiter = (blkByReg <= blkByWarp && blkByReg <= blkByMax)
      ? "SM 寄存器池（65,536）"
      : (blkByWarp <= blkByMax ? "SM Warp 槽位（64）" : "SM Block 上限（32）");

    mOcc.textContent = residentBlks + " Blk · " + occPct + "%";
    mOcc.style.color = occPct < 25 ? "var(--ai-danger)" : (occPct < 50 ? "var(--ai-warn)" : "var(--ai-ok)");
    mOccSub.textContent = "瓶颈：" + limiter;

    // 4. Overall verdict
    var barColor = "var(--ai-ok)";
    var tag = "均衡甜点";
    var desc = "";
    if (spilled) {
      barColor = "var(--ai-danger)";
      tag = "Spilling 风险";
      desc = "单线程背的数据过多导致寄存器溢出到 Local Memory，建议调大 num_warps 或调小 BLOCK_SIZE。";
    } else if (elems < 1) {
      barColor = "var(--ai-danger)";
      tag = "线程空转";
      desc = "BLOCK_SIZE 小于线程数，大量线程全程闲置却白占 SM Warp 槽位，应同步调小 num_warps。";
    } else if (occPct < 25) {
      barColor = "var(--ai-warn)";
      tag = "Occupancy 偏低";
      desc = "虽未超过 255 溢出红线，但单线程寄存器偏高把 SM 驻留 Block 压到仅 " + residentBlks + " 个，抗 HBM 延迟能力弱。";
    } else if (perThreadBytes < 16) {
      barColor = "var(--ai-warn)";
      tag = "宽加载未吃满";
      desc = "单线程加载不足 16 B，长行场景下可调大 BLOCK_SIZE 吃满 128-bit 向量化与 ILP（短行 N ≤ BLOCK_SIZE 除外）。";
    } else {
      desc = "吃满 128-bit 宽加载" + (perThreadBytes >= 32 ? "且具备 " + (perThreadBytes / 16) + " 路 ILP" : "") + "，寄存器未溢出且 SM 驻留 " + residentBlks + " 个 Block（Occupancy " + occPct + "%），属于典型候选配置。";
    }
    vTag.textContent = tag;
    vTag.style.color = barColor;
    vBar.style.width = Math.min(100, occPct) + "%";
    vBar.style.background = barColor;
    vDesc.textContent = desc;
  }

  elDtype.addEventListener("change", update);
  elBs.addEventListener("change", update);
  elNw.addEventListener("change", update);
  update();
})();
</script>
{% endraw %}

### 2. `key=["N"]` 为什么这样设？

- **放 `N`**：行长决定单块循环趟数和最适合的 `BLOCK_SIZE`（比如 `N = 256` 没必要开 `BLOCK_SIZE = 4096`）。
- **不轻易放 `M`**：只要 `M` 够大喂满 SM，变化只影响总 Wave 数；把动态变化的 Batch/SeqLen 放进 `key` 会导致线上反复重新测速，拖慢首调延迟。
- **不必手写 `dtype`**：Triton 的 `Autotuner` 会自动把张量 `dtype` 编入缓存键，不同精度天然隔离调优。

### 3. 写 Memory-bound 算子配置空间的四条 Checklist

1. **先定宏观并行**：`M` 远小于 SM 数且 `N` 大 → 先切两阶段（Split-N），不要指望单靠 `autotune` 救回空转的 SM。
2. **按向量化门槛起跳**：以“全 Block 每线程发满 1 条 `128-bit` load”为基准（`fp16` + `nw4` 即 `1024`），向上试到 2～4 倍吃 ILP，并随 `dtype` 字节宽度按比例缩放。
3. **`BLOCK_SIZE` 与 `num_warps` 同向联动**：小块配小 `num_warps`（如 `256 / nw2`）防线程空转，大块配大 `num_warps`（如 `4096 / nw8`）保住寄存器与 SM 驻留数，避免无意义的极端组合。
4. **规范验收**：正确性务必用非 2 的幂次 + 超长行 + `bf16`/`fp16` 对拍（逼出越界与精度 Bug）；性能测速用 `triton.testing.do_bench`（自动处理 Warmup、清 L2 Cache 与 CUDA 同步），不用 `time.time()`。
