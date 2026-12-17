---
title: 现代 LLM 推理系统与调度架构全景：从物理瓶颈到分布式 SLO 编排
date: 2026-12-16 12:00:00
updated: 2026-12-16 12:00:00
categories:
  - 推理调度与引擎
tags:
  - LLM推理
  - 推理调度
  - KV Cache
  - Continuous Batching
  - PD分离
  - AI Infra
index_img: /img/bg4.png
excerpt: 从 Prefill 与 Decode 两阶段截然不同的 Roofline 物理特征出发，系统拆解现代 LLM 推理引擎的四层调度架构：连续批处理与分块预填充、Paged/Radix KV Cache 内存池、Prefill-Decode 分离以及集群级 KV-Aware SLO 路由。
sticky: 10
mermaid: true
category_bar: true
published: true
---

> **全站开篇总纲**：本文作为博客转向 **AI Infra 系统架构（侧重推理框架调度）** 的基石篇，旨在建立一套贯穿工作负载、调度控制面、KV 状态内存池、单卡算子与跨机通信的分析坐标系。全栈阅读地图见 [导读](/start/)。

## 为什么推理系统的核心矛盾在「调度」？

大模型训练系统与在线推理服务面对的是两套截然不同的控制问题：

- **训练是确定性的吞吐工程**：Global Batch Size、序列长度、并行拓扑在启动前全部静态锁定，每一个 Step 的计算图与通信量高度一致，系统唯一的目标是最大化端到端有效算力利用率（MFU）。
- **推理是随机、有状态的多目标延迟博弈**：请求按泊松或突发流量随机到达；输入长度（ISL）从几十 Token 横跨到数十万 Token，输出长度（OSL）在采样结束前完全不可预知；每个活跃请求还在 GPU 显存中持续膨胀一份有状态的 **KV Cache**。

更关键的是，在线推理不能只看总吞吐（Tokens/s），而必须同时满足两项正交的延迟服务等级目标（SLO）：

1. **TTFT（Time To First Token，首字延迟）**：决定用户感知的响应速度，主要受排队等待与 Prompt 预填充（Prefill）耗时支配。
2. **TPOT（Time Per Output Token，每输出 Token 耗时）**：决定流式生成的平滑度（例如人眼阅读速率要求 $\text{TPOT} \le 50\text{ ms}$，代码补全与 Agent 调用往往要求 $\le 15\sim 25\text{ ms}$）。

因此，现代推理系统的终极优化指标是 **Goodput**——即**在严格满足 `TTFT` 与 `TPOT` P99 约束前提下，单位算力成本所能承载的最大有效吞吐**。而连接上层多维 SLO 与底层异构硬件资源（HBM 容量、显存带宽、SM 算力、NVLink/RDMA 互连、CPU 控制面）的核心枢纽，正是**推理调度器（Scheduler）**。

---

## 第一性原理：Prefill 与 Decode 的物理分野

一切推理调度设计的起点，都源于自回归 Transformer 推理在两个阶段上南辕北辙的硬件 Roofline 特征。

我们用一组具体的物理数字把账算清楚：以单卡 **H100 SXM**（BF16 峰值算力 $989\text{ TFLOPS}$，HBM3 峰值带宽 $3.35\text{ TB/s}$）运行一个典型的 **70B GQA 模型**（$L=80$ 层，$d_{\text{model}}=8192$，$n_q=64$，$n_{kv}=8$，$d_{\text{head}}=128$，BF16 权重总计约 $140\text{ GB}$，假设跨卡 TP 切分后先看聚合算力与带宽比例）为例：

$$\text{硬件计算访存拐点（Ridge Point）} = \frac{989 \times 10^{12}\text{ FLOPs/s}}{3.35 \times 10^{12}\text{ Bytes/s}} \approx 295\text{ FLOPs/Byte}$$

任何算子的**算术强度（Arithmetic Intensity，每读写 1 字节 HBM 所执行的浮点运算次数）**低于 $295\text{ FLOPs/Byte}$ 时受限于显存带宽（Memory-Bound），高于该阈值时才真正受限于 Tensor Core 算力（Compute-Bound）。

### 1. KV Cache 的显存容量账

每个 Token 在所有层需要缓存的 Key 与 Value 字节数为：

$$\text{Bytes}_{\text{KV/token}} = 2 \times L \times n_{kv} \times d_{\text{head}} \times \text{sizeof(dtype)}$$

代入 70B GQA（BF16）：

$$\text{Bytes}_{\text{KV/token}} = 2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327,680\text{ B} = 320\text{ KB/token}$$

- 若不采用 GQA（退回早期 MHA，$n_{kv}=64$），单个 Token 就高达 $2.5\text{ MB}$；若采用 DeepSeek 的 **MLA** 低秩压缩，则可进一步压降至约 $70\text{ KB/token}$。
- 即便在 $320\text{ KB/token}$ 下，一个 $32\text{K}$ 上下文请求的 KV Cache 也要独占 **$10\text{ GB}$ HBM**；并发 $32$ 个长上下文请求仅 KV Cache 就需要 **$320\text{ GB}$**——远超模型权重本身。

### 2. Prefill vs Decode 的算术强度对比

- **Prefill（预填充阶段）**：一次性并行输入长度为 $S$（例如 $S=4096$）的 Prompt。对于参数量为 $W$ 的线性层矩阵乘（$[S, K] \times [K, N]$），计算量约为 $2 S K N$，权重访存约为 $2 K N$（BF16），当 $S \gg 295$ 时算术强度近似为 $\mathcal{O}(S)$，轻松突破硬件拐点，属于典型的 **Compute-Bound**。在超长上下文下，Causal Self-Attention 的 $\mathcal{O}(S^2)$ 复杂度还会进一步放大计算占比。
- **Decode（自回归解码阶段）**：每个活跃请求每步仅输入 **$1$ 个新 Token**。即便把 $B$ 个请求组成 Batch，线性层矩阵乘（$[B, K] \times [K, N]$）必须把整份模型权重从 HBM 完整搬运一遍，算术强度近似为 $\approx B\text{ FLOPs/Byte}$——当 $B < 256$ 时，权重读取本身就已经严重卡在 HBM 带宽上；更致命的是 **Decode Attention**，每个请求必须读取各自独立的完整历史 KV Cache，无法跨请求共享（除非命中相同前缀），其算术强度恒定在 **$2\sim 16\text{ FLOPs/Byte}$**（GQA 组大小决定了复用上限），永远锁死在 **Memory-Bandwidth Bound** 区间。

| 维度 | Prefill（预填充阶段） | Decode（解码生成阶段） | 对调度器的直接启示 |
| :--- | :--- | :--- | :--- |
| **并行粒度** | 单请求内 $S$ 个 Token 高度并行 | 单请求每步仅 $1$ 个 Token，靠跨请求组 Batch | Prefill 自己就能吃满 SM；Decode 必须靠极高并发凑 Batch |
| **主导物理瓶颈** | **Compute-Bound**（Tensor Core 算力） | **Memory-Bound**（HBM 带宽与 KV 容量上限） | 混跑时需要注意算力资源与访存带宽的互补与干扰 |
| **增大 Batch 的效果** | 算力已饱和，TTFT 随总 Token 数近似线性恶化 | 显著摊薄权重读取开销，直到撞上 KV 容量或带宽墙 | Prefill 要控单步 Token 上限；Decode 要在 TPOT 允许下尽量拉满并发 |
| **关联核心 SLO** | **TTFT**（首字延迟） | **TPOT**（吐字间隔） | 两个阶段的调度优先级与硬件配比诉求天生冲突 |

### 3. 交互式推演：Roofline 拐点、KV 容量与 TPOT 物理下界

调整下方的硬件平台、模型结构、并发 Batch 与序列长度，可以直接观察**硬件计算访存拐点（Ridge Point）**如何决定单卡瓶颈以及为何 **H100 + H20 异构 PD 分离** 在算力账上如此契合：

{% raw %}
<div class="ai-widget" id="roofline-kv-sandbox">
  <div class="ai-widget-header">
    <span class="ai-widget-badge">INTERACTIVE SANDBOX</span>
    <span class="ai-widget-title">LLM 推理 Roofline 瓶颈与 KV Cache 容量实时测算</span>
  </div>
  <div class="ai-widget-controls">
    <label class="ai-ctrl">
      <span>算力卡型号 (单卡视角 / 8卡聚合)</span>
      <select id="rk-gpu">
        <option value="h100">8× H100 SXM (989 TF/卡 · 3.35 TB/s · 80GB)</option>
        <option value="h20">8× H20 (148 TF/卡 · 4.0 TB/s · 96GB · 高带宽解码卡)</option>
        <option value="a100">8× A100 SXM (312 TF/卡 · 2.0 TB/s · 80GB)</option>
      </select>
    </label>
    <label class="ai-ctrl">
      <span>模型架构与精度</span>
      <select id="rk-model">
        <option value="70b_bf16">70B GQA-8 (BF16 权重 & KV · TP8)</option>
        <option value="70b_fp8">70B GQA-8 (FP8 权重 & KV · TP8)</option>
        <option value="dsv3_mla">671B DeepSeek-V3 MLA (FP8 · 37B 激活 · 8卡切片视角)</option>
      </select>
    </label>
    <label class="ai-ctrl">
      <span>Decode 并发 Batch Size (B): <strong id="rk-b-val">32</strong></span>
      <input type="range" id="rk-b" min="1" max="256" step="1" value="32">
    </label>
    <label class="ai-ctrl">
      <span>平均上下文长度 (S): <strong id="rk-s-val">8192</strong> tokens</span>
      <input type="range" id="rk-s" min="512" max="65536" step="512" value="8192">
    </label>
  </div>
  <div class="ai-widget-metrics">
    <div class="ai-metric-box">
      <div class="ai-metric-label">硬件算术强度拐点</div>
      <div class="ai-metric-value" id="rk-ridge">295 FLOPs/B</div>
      <div class="ai-metric-sub" id="rk-ai-cmp">当前 Decode 线性层: 16 FLOPs/B</div>
    </div>
    <div class="ai-metric-box">
      <div class="ai-metric-label">单 Token KV / 总 KV 显存</div>
      <div class="ai-metric-value" id="rk-kv-total">80.0 GB</div>
      <div class="ai-metric-sub" id="rk-kv-sub">320 KB/tok · 8卡总 HBM 占用 34.4%</div>
    </div>
    <div class="ai-metric-box">
      <div class="ai-metric-label">Decode 阶段主导瓶颈</div>
      <div class="ai-metric-value" id="rk-state">Memory-Bound</div>
      <div class="ai-metric-sub" id="rk-tpot">理论单步访存下界 (TPOT Floor): ~8.2 ms</div>
    </div>
  </div>
  <div class="ai-bar-wrap">
    <div class="ai-bar-caption">
      <span>8 卡聚合 HBM 显存分配（模型权重 vs 活跃 KV Cache vs 剩余可用）</span>
      <span id="rk-hbm-summary">220 / 640 GB</span>
    </div>
    <div class="ai-bar-track">
      <div class="ai-bar-seg ai-bar-weight" id="rk-bar-w" style="width:22%"></div>
      <div class="ai-bar-seg ai-bar-kv" id="rk-bar-kv" style="width:12%"></div>
    </div>
    <div class="ai-bar-legend">
      <span><i class="dot-w"></i>权重常驻</span>
      <span><i class="dot-kv"></i>活跃 KV Cache</span>
      <span><i class="dot-free"></i>剩余裕量（低于 0% 即触发抢占或 OOM）</span>
    </div>
  </div>
</div>
<script>
(function() {
  var GPUS = {
    h100: { name: "H100", tflops_bf16: 989, tflops_fp8: 1979, bw_tbs: 3.35, hbm_gb: 80, cards: 8 },
    h20:  { name: "H20",  tflops_bf16: 148, tflops_fp8: 296,  bw_tbs: 4.00, hbm_gb: 96, cards: 8 },
    a100: { name: "A100", tflops_bf16: 312, tflops_fp8: 312,  bw_tbs: 2.00, hbm_gb: 80, cards: 8 }
  };
  var MODELS = {
    "70b_bf16": { weight_gb: 140, active_params_b: 70, kv_kb: 320, fp8: false, note: "BF16" },
    "70b_fp8":  { weight_gb: 70,  active_params_b: 70, kv_kb: 160, fp8: true,  note: "FP8" },
    "dsv3_mla": { weight_gb: 340, active_params_b: 37, kv_kb: 70,  fp8: true,  note: "FP8 MLA (2节点中单8卡切片近似)" }
  };
  var elGpu = document.getElementById("rk-gpu");
  var elMod = document.getElementById("rk-model");
  var elB = document.getElementById("rk-b");
  var elS = document.getElementById("rk-s");
  if (!elGpu) return;

  function render() {
    var g = GPUS[elGpu.value];
    var m = MODELS[elMod.value];
    var B = parseInt(elB.value, 10);
    var S = parseInt(elS.value, 10);
    document.getElementById("rk-b-val").textContent = B;
    document.getElementById("rk-s-val").textContent = S;

    var peakTf = m.fp8 ? g.tflops_fp8 : g.tflops_bf16;
    var ridge = Math.round(peakTf / g.bw_tbs);
    var bytesPerParam = m.fp8 ? 1 : 2;
    var linearAI = Math.round((2 * B) / bytesPerParam);

    var kvTotalGb = (B * S * m.kv_kb) / (1024 * 1024);
    var totalHbm = g.hbm_gb * g.cards;
    var usedHbm = m.weight_gb + kvTotalGb;
    var pctUsed = (usedHbm / totalHbm) * 100;

    var aggBwGBs = g.bw_tbs * 1000 * g.cards;
    var aggTflops = peakTf * g.cards;
    var memTimeMs = ((m.weight_gb + kvTotalGb) / aggBwGBs) * 1000;
    var cmpFlopsG = 2 * B * m.active_params_b; // GFLOPs for linear projections approx
    var cmpTimeMs = (cmpFlopsG / (aggTflops * 1000)) * 1000;
    var tpotFloor = Math.max(memTimeMs, cmpTimeMs);

    document.getElementById("rk-ridge").textContent = ridge + " FLOPs/B";
    document.getElementById("rk-ai-cmp").textContent =
      "Decode 线性层强度: ~" + linearAI + " FLOPs/B (" + m.note + ")";

    document.getElementById("rk-kv-total").textContent = kvTotalGb.toFixed(1) + " GB";
    document.getElementById("rk-kv-sub").textContent =
      m.kv_kb + " KB/tok · 总显存占用 " + pctUsed.toFixed(1) + "%";

    var elState = document.getElementById("rk-state");
    if (usedHbm > totalHbm * 0.95) {
      elState.textContent = "HBM OOM / 触发抢占";
      elState.style.color = "var(--ai-danger)";
    } else if (cmpTimeMs >= memTimeMs) {
      elState.textContent = "Compute-Bound (算力吃满)";
      elState.style.color = "var(--ai-ok)";
    } else {
      elState.textContent = "Memory-Bound (卡带宽)";
      elState.style.color = "var(--ai-warn)";
    }
    document.getElementById("rk-tpot").textContent =
      "单步物理下界: 访存 " + memTimeMs.toFixed(1) + "ms / 计算 " + cmpTimeMs.toFixed(1) + "ms → ≥" + tpotFloor.toFixed(1) + "ms";

    document.getElementById("rk-hbm-summary").textContent =
      usedHbm.toFixed(0) + " / " + totalHbm + " GB (" + g.cards + "×" + g.name + ")";
    var wPct = Math.min(100, (m.weight_gb / totalHbm) * 100);
    var kvPct = Math.max(0, Math.min(100 - wPct, (kvTotalGb / totalHbm) * 100));
    document.getElementById("rk-bar-w").style.width = wPct.toFixed(1) + "%";
    var barKv = document.getElementById("rk-bar-kv");
    barKv.style.width = kvPct.toFixed(1) + "%";
    barKv.style.background = usedHbm > totalHbm * 0.95 ? "var(--ai-danger)" : "var(--ai-accent)";
  }

  [elGpu, elMod, elB, elS].forEach(function(el) {
    el.addEventListener("input", render);
    el.addEventListener("change", render);
  });
  render();
})();
</script>
{% endraw %}

---

## 现代 LLM 推理系统的四层调度全景

围绕上述物理约束，主流高性能推理系统（从单机引擎 vLLM、SGLang、TensorRT-LLM 到分布式推理底座 Mooncake、Dynamo）已经收敛出一套清晰的**四层解耦架构**：

```mermaid
flowchart TB
    Client["上游流量 (Chat / Agent / Long-Context / Batch)"] --> L3

    subgraph L3["L3 · 集群全局路由与编排面 (Cluster Router)"]
        Router["KV-Aware & SLO 路由器"]
        PDCoord["Prefill / Decode 实例池弹性配比与背压控制"]
        Router --- PDCoord
    end

    L3 --> L2

    subgraph L2["L2 · 实例控制与请求调度面 (Instance Scheduler)"]
        Queue["请求状态机 (Waiting / Running / Preempted)"]
        Budget["Token Budget 调度器 (Continuous Batching + Chunked Prefill)"]
        Spec["投机采样协调器 (Draft / Verify Loop)"]
        Queue --> Budget --> Spec
    end

    L2 --> L1
    L2 --> L0

    subgraph L1["L1 · 状态内存虚拟化面 (KV Cache Memory Pool)"]
        BlockMgr["PagedAttention 物理块分配器 (Block Table)"]
        Radix["RadixAttention 前缀复用树 (LRU Eviction)"]
        Tiered["分层存储与跨机传输 (HBM <-> DRAM/NVMe <-> RDMA Engine)"]
        Radix --> BlockMgr --> Tiered
    end

    subgraph L0["L0 · 硬件执行与通信数据面 (Execution Runtime)"]
        AsyncCPU["零开销异步控制循环 + Piecewise CUDA Graph"]
        Kernels["Paged Attention / FlashInfer / FP8 & MoE Kernels"]
        Comm["TP / EP 集合通信与计算重叠 (NVLink / RDMA)"]
        AsyncCPU --> Kernels --> Comm
    end

    L1 <--> Kernels
```

每一层都在解决一个特定时间尺度上的资源分配问题：

- **L3（百毫秒～秒级）**：决定请求去哪台机器，以及哪组机器负责算 Prefill、哪组负责算 Decode。
- **L2（毫秒级，每 Step 一次）**：决定**下一个 Forward Step 到底把哪些请求的多少个 Token 送进 GPU**，显存不够时踢谁、保谁。
- **L1（毫秒～微秒级）**：决定逻辑序列的 KV 状态存放在哪些非连续物理块上，哪些历史块可以直接免算复用，哪些冷块下刷到主机内存或通过 RDMA 推给下游节点。
- **L0（微秒级）**：决定如何把 L2 编排好的不规则 Ragged Tensor Batch 以零 CPU 气泡的方式喂给 GPU SM 与网卡。

下面逐层拆解其中最关键的调度机制。

---

## L2 实例调度：从 Continuous Batching 到 Chunked Prefill

### 1. 迭代级调度（Continuous Batching）消除了什么？

早期静态批处理（Static Batching）要求同一个 Batch 内的所有请求同时开始、等最长的请求生成 `<EOS>` 后才一起释放。由于不同请求的生成长度差异可达十倍以上，先结束的请求槽位只能填充无效 Padding，GPU 有效利用率往往不足 $30\%$。

Orca 引入的 **Iteration-level Scheduling（连续批处理）** 将调度粒度从“请求级”下沉到“单次前向迭代（Step）级”：每跑完一步 Forward，调度器立即剔除已命中 `<EOS>` 的完成序列、回收其 KV 显存，并从 `Waiting` 队列立刻补入新请求。

### 2. 单纯 Continuous Batching 的痛点：Prefill 阻塞导致的 TPOT 毛刺

连续批处理并没有解决 **Prefill 与 Decode 同机混跑时的尾延迟干扰**。

假设当前实例正在稳定解码 $64$ 个在线请求，单步 Decode 耗时仅 $12\text{ ms}$（TPOT 极佳）。此时突然到达一个 $16\text{K}$ Token 的长文档总结请求：如果调度器像早期引擎那样采用“Prefill 优先且整段执行”，GPU 会被这一个请求的 Prefill 独占 $400\text{ ms}$ 以上——在此期间，原本正在流式输出的 $64$ 个在线用户会同时遭遇近半秒的**生成卡顿（Generation Stall）**，P99 TPOT 瞬间击穿 SLO。

反之，如果改成“Decode 绝对优先，有活跃 Decode 就不跑新 Prefill”，新到达请求的 TTFT 又会被无限饿死。

### 3. Chunked Prefill 与 Token Budget 统一调度

现代引擎（如 Sarathi-Serve、vLLM V1）通过 **Chunked Prefill（分块预填充）+ 统一 Token 预算（Token Budget）** 优雅地化解了这一死结：

- 利用因果注意力（Causal Mask）的数学性质，长 Prompt 可以沿序列维度切分为多个固定大小的块（例如每块 $512$ 或 $1024$ Token），跨多个 Step 渐进完成 Prefill（后一块 Attention 读取前几块已写入的 KV Cache）。
- 调度器不再机械区分“Prefill Step”与“Decode Step”，而是为每个 Step 设定一个全局计算预算 `max_num_batched_tokens = K`（该值通过 Profiling 标定，确保单步 GPU 执行耗时恰好卡在目标 TPOT 阈值之内，同时足以让线性层 GEMM 接近算力拐点）：
  1. **优先保 Decode**：先把当前 `Running` 队列中所有处于 Decode 阶段的请求排入本轮 Batch（每个请求消耗 $1$ 个 Token 预算，顺便搭上高算术强度混合 Batch 的权重读取便车）。
  2. **剩余预算切给 Prefill**：用剩余的 $K - B_{\text{decode}}$ 预算，从待预填充请求中切出对应长度的 Prompt Chunk 拼入同一个 Ragged Tensor Batch 一并执行。

下面用一段精简但语义完整的核心代码，展示一个带 **Token 预算约束 + KV 块水位抢占（Preemption）** 的单步调度循环：

```python
from collections import deque
from dataclasses import dataclass

BLOCK_SIZE = 16

@dataclass
class SequenceState:
    req_id: str
    prompt_len: int
    output_max_len: int
    num_computed_tokens: int = 0
    num_generated_tokens: int = 0
    allocated_blocks: int = 0

    @property
    def total_logical_tokens(self) -> int:
        return self.prompt_len + self.num_generated_tokens

    def is_prefill(self) -> bool:
        return self.num_computed_tokens < self.prompt_len


class TokenBudgetScheduler:
    def __init__(self, total_kv_blocks: int, max_batched_tokens: int):
        self.free_kv_blocks = total_kv_blocks
        self.max_batched_tokens = max_batched_tokens
        self.waiting: deque[SequenceState] = deque()
        self.running: deque[SequenceState] = deque()

    def _needed_new_blocks(self, seq: SequenceState, step_tokens: int) -> int:
        target_tokens = seq.num_computed_tokens + step_tokens
        required_total = (target_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
        return max(0, required_total - seq.allocated_blocks)

    def _try_alloc_or_preempt(self, seq: SequenceState, step_tokens: int) -> bool:
        """为当前序列增量分配 KV 物理块；若不足，按 LIFO 抢占队尾低优序列。"""
        need = self._needed_new_blocks(seq, step_tokens)
        while self.free_kv_blocks < need and self.running and self.running[-1] is not seq:
            victim = self.running.pop()
            self.free_kv_blocks += victim.allocated_blocks
            victim.allocated_blocks = 0
            victim.num_computed_tokens = 0  # Recompute 模式：回退至 waiting 队首
            self.waiting.appendleft(victim)

        if self.free_kv_blocks < need:
            return False
        self.free_kv_blocks -= need
        seq.allocated_blocks += need
        return True

    def schedule_step(self) -> dict[str, int]:
        """返回本轮 Step 每个请求被调度执行的 Token 数量 (Ragged Batch Plan)。"""
        budget = self.max_batched_tokens
        scheduled: dict[str, int] = {}
        next_running: deque[SequenceState] = deque()

        # Phase 1: 优先调度已在 Running 队列中的序列（Decode 占 1 token，未完的 Chunked Prefill 按剩余预算切块）
        while self.running and budget > 0:
            seq = self.running.popleft()
            if seq.is_prefill():
                step_tokens = min(seq.prompt_len - seq.num_computed_tokens, budget)
            else:
                step_tokens = 1

            if not self._try_alloc_or_preempt(seq, step_tokens):
                # 当前序列自身也无法获取足够 KV 块：主动让出，退回 waiting
                self.free_kv_blocks += seq.allocated_blocks
                seq.allocated_blocks = 0
                seq.num_computed_tokens = 0
                self.waiting.appendleft(seq)
                break

            budget -= step_tokens
            scheduled[seq.req_id] = step_tokens
            next_running.append(seq)

        self.running = next_running + self.running

        # Phase 2: 若仍有剩余 Token 预算与空闲 KV 水位，准入 Waiting 新请求做(分块)预填充
        while self.waiting and budget > 0:
            candidate = self.waiting[0]
            step_tokens = min(candidate.prompt_len - candidate.num_computed_tokens, budget)
            need = self._needed_new_blocks(candidate, step_tokens)
            if self.free_kv_blocks < need:
                break  # 准入阶段不抢占已在跑的序列，避免抖动（Thrashing）

            self.waiting.popleft()
            self.free_kv_blocks -= need
            candidate.allocated_blocks += need
            budget -= step_tokens
            scheduled[candidate.req_id] = step_tokens
            self.running.append(candidate)

        return scheduled
```

这段不到百行的调度骨架浓缩了生产级引擎最核心的三个设计不变量：

1. **Ragged Batch 统一抽象**：引擎底层不再区分 `[B, S, H]` 的三维稠密张量，所有请求的本次计算 Token 被拍平拼接成一维 `[Total_Scheduled_Tokens, H]` 张量，配合 `query_start_loc` 偏移数组喂入 FlashInfer / FlashAttention 变长算子，彻底消灭 Padding 浪费。
2. **准入控制与防抖动（Anti-Thrashing）**：只有已在 `Running` 中的存量请求在生成增长撞上 HBM 上限时才触发 LIFO 抢占（释放最晚进入的请求，保护已投入大量算力的长序列）；`Waiting` 队列的新请求若遇到 KV 水位不足则直接拒绝准入，绝不为了放新请求进来而踢掉老请求。
3. **Recompute vs Swap 的现代取舍**：早期 vLLM 倾向于把被抢占序列的 KV Swap 到主机内存；但在 PCIe 4.0/5.0（$32\sim 64\text{ GB/s}$）与现代 GPU 接近 $1000\text{ TFLOPS}$ 算力的剪刀差下，对于中短上下文，**直接丢弃并稍后利用 Chunked Prefill 重算（Recompute）**往往比同步 PCIe 拷贝更快且实现更简洁；而在超长上下文或拥有高带宽 NVLink-C2C / RDMA 内存池的场景下，异步分层 Offloading 才真正具备性价比。

### 4. 极易被忽视的隐形杀手：CPU 控制面开销

当算子层优化到位、单步 GPU Forward 耗时被压缩到 $5\text{ ms}$ 以内时，Python 侧的调度逻辑、Block Table 元数据张量构造、H2D 拷贝、Kernel Launch 和采样后处理如果花掉 $2.5\text{ ms}$，GPU SM 就会出现高达 **$33\%$ 的空转气泡（CPU Overhead Bubble）**。

新一代推理运行时（如 SGLang、vLLM V1）为此普遍采用三项系统级手段：

- **异步流水线调度（Overlap Scheduling）**：当 GPU 正在执行第 $t$ 步的 Forward 时，CPU 提前基于预测状态编排第 $t+1$ 步的调度元数据并发起异步拷贝，只有遇到投机采样拒绝或动态 EOS 时才做轻量修正。
- **持久化输入缓冲（Persistent Input Buffers）**：预分配固定显存地址的 `input_ids`、`positions`、`slot_mapping` 与 `block_tables`，每步仅做增量 Diff 更新而非重新构造 PyTorch Tensor。
- **分段 CUDA Graph（Piecewise CUDA Graph）**：将除动态特性极强的某些自定义操作外的整条 Decode / 混合执行链路按预定义 Batch 分桶固化为静态硬件执行图，把数百次散碎 Kernel Launch 折叠为单次微秒级 Graph Launch（底层 GPU 执行细节可结合 [CUDA编程教程(1)：GPU架构与编程模型](CUDA教程-1-GPU架构与编程模型) 对照理解）。

---

## L1 状态内存面：PagedAttention、RadixAttention 与分层缓存

如果说 L2 决定了算力怎么切，L1 则决定了决定并发上限的 **KV Cache 怎么存、怎么省**。

### 1. 从分页虚拟内存到前缀树自动复用

- **PagedAttention**：借鉴操作系统虚拟内存页表，将连续的逻辑 KV 序列切分为固定大小（如 $16$ Tokens）的物理 Block，通过 `Block Table` 间接寻址。这一步把早期预分配最大长度造成的 $>60\%$ 显存碎片压降到接近 $0$（仅最后一个未满 Block 有微小内部碎片）。
- **RadixAttention（前缀树缓存）**：在真实线上流量中，大量请求并非彼此独立——全局 System Prompt、Few-Shot 示例、RAG 共享知识库文档、多轮对话历史、Agent ReAct 工具调用循环以及 Tree-of-Thought 搜索，天然共享高度重合的前缀 Token 序列。SGLang 提出的 **RadixAttention** 不再在请求结束时立刻销毁其 KV 块，而是将所有驻留显存的序列组织成一棵以 Token 序列为边、物理 Block 列表为节点的**基数树（Radix Tree）**：
  - 新请求到达时先在基数树中做最长前缀匹配，命中的部分**直接跳过 Prefill 计算**，将 TTFT 直接削减一个数量级；
  - 只有当空闲物理块不足时，才对基数树上引用计数为 $0$（当前无活跃请求正在使用）的叶子节点执行 **LRU 驱逐**。

这一机制深刻改变了调度的本质：**KV Cache 从单个请求的“临时计算副产物”，升级成了整个推理引擎跨请求共享的“有状态数据库缓存”**。

### 2. 分层 KV 存储的盈亏平衡公式

当 HBM 装不下全部热前缀时，系统会向 **Host DRAM** 乃至 **本地 NVMe / 远端分布式内存池（如 Mooncake Store）** 扩展。判断一段长度为 $S$ 的前缀 KV 究竟应该“从外部存储拉回（Load）”还是“直接在 GPU 上重算（Recompute）”，取决于如下盈亏不等式：

$$T_{\text{load}}(S) = \frac{S \cdot \text{Bytes}_{\text{KV/token}}}{BW_{\text{link}}} < T_{\text{recompute}}(S) \approx \frac{2 S \cdot P_{\text{active}} + 4 L \cdot d_{\text{model}} \cdot S^2}{\text{Effective FLOPS}}$$

注意公式两侧对长度 $S$ 的阶数差异：

- **传输耗时 $T_{\text{load}}(S)$ 随 $S$ 严格线性增长**；
- **重算耗时 $T_{\text{recompute}}(S)$ 中的 Attention 项随 $S^2$ 二次增长**（且重算占用了本可用于服务其他请求的宝贵 SM 算力）。

这意味着：序列越长、模型采用 GQA/MLA 把 $\text{Bytes}_{\text{KV/token}}$ 压得越小、或者底层具备 PCIe 5.0 / RDMA $400\text{ Gbps}$（$\sim 50\text{ GB/s}$）高速链路时，跨层加载 KV 相比重算的收益就越呈压倒性优势（关于模型归一化与结构细节对计算图稳定性的影响，可延伸参考 [Pre-LN vs Post-LN：Transformer 中 LayerNorm 的位置](pre-ln-vs-post-ln)）。

---

## L3 集群调度面：PD 分离与 KV-Aware 全局路由

当流量规模从单实例扩展到数十至数百节点的生产集群时，单机内再精巧的 Chunked Prefill 也会撞上两道结构性天花板：

1. **同构硬件与并行策略的错配**：Prefill 渴求极高的 FP8/BF16 Tensor Core 算力与较低通信开销的 TP 度；而 Decode 尤其是大规模 **MoE 模型（如 DeepSeek-V3）** 渴求跨几十张卡聚合的海量 HBM 容量/带宽与大范围专家并行（Wide EP）来凑够每个专家的激活 Batch。把两者绑在同一组实例上，必然顾此失彼。
2. **SLO 耦合折损**：为了保住严格的 TPOT，Chunked Prefill 不得不把单步 Chunk 切小，这会导致长 Prompt 需要跨几十个 Step 才能跑完，不仅重复读取前序 KV 块浪费带宽，更直接拖慢了 TTFT。

### 1. Prefill-Decode 分离（PD Disaggregation）数据流

DistServe、Splitwise、Mooncake 与 NVIDIA Dynamo 等架构由此走向了**计算解耦——将集群物理划分为专职的 Prefill 实例池（P 池）与 Decode 实例池（D 池）**：

```mermaid
sequenceDiagram
    participant C as Client
    participant R as Global KV-Aware Router
    participant P as Prefill Worker (Compute-Opt)
    participant K as Distributed KV Pool / RDMA Engine
    participant D as Decode Worker (Bandwidth/EP-Opt)

    C->>R: 发送推理请求 (Prompt Tokens)
    R->>R: 查询全局前缀索引 & 评估 P/D 队列负载
    R->>P: 路由至前缀命中最高且 TTFT 预估达标的 P 节点
    R->>D: 预留目标 D 节点 KV 物理槽位
    loop 逐层前向 (Layer-wise Overlap)
        P->>P: 计算第 l 层 Prefill (加载命中前缀 + 算增量 Token)
        P--)D: 异步 RDMA Write / GPUDirect 推送第 l 层 KV Cache
    end
    P-->>C: 流式返回第 1 个生成 Token (达成低 TTFT)
    P->>D: 发送首 Token 与元数据就绪信号
    loop 自回归解码 (高并发 Continuous Batching)
        D->>D: 纯粹 Decode 迭代 (无长 Prefill 抢占干扰)
        D-->>C: 稳定流式输出后续 Token (达成低且平稳的 TPOT)
    end
    D--)K: 可选异步归档高价值前缀 KV 供集群全局共享
```

### 2. 生产级 PD 分离必须跨过的三道工程门槛

把 P 和 D 拆开只是画图容易，真正跑在线上必须解决三个硬核调度问题：

- **跨机 KV 传输带宽墙与计算重叠**：假设上文 70B GQA 模型处理一个 $8\text{K}$ Prompt，产生的 KV 大小为 $8192 \times 320\text{ KB} = 2.56\text{ GB}$。若等整次 Prefill 全部算完再通过 $100\text{ Gbps}$（实测有效约 $11\text{ GB/s}$）网卡串行发送，仅传输就要额外增加 **$230\text{ ms}$** 延迟！因此生产系统一方面依赖 $200/400\text{ Gbps}$ RoCEv2/IB 与 GPUDirect RDMA 零拷贝传输引擎，另一方面必须实现 **Layer-wise 流水线重叠**——第 $l$ 层 Attention 刚算出 KV 就立刻投递给网卡后台 DMA，与第 $l+1$ 层 GPU 计算并行，从而把传输开销几乎完全隐藏在 Prefill 计算阴影之下。
- **动态流量下的弹性 P:D 配比与背压（Backpressure）**：线上流量的输入输出长度比（ISL : OSL）并非恒定不变。白天 RAG 知识问答流量可能是“$16\text{K}$ 输入 + $300$ 输出”（极度吃 Prefill），深夜推理模型（Reasoning / CoT）批量任务可能是“$500$ 输入 + $16\text{K}$ 思维链输出”（极度吃 Decode 与 HBM 容量）。静态写死 $2\text{P}:4\text{D}$ 必然导致某一方成为瓶颈，甚至出现 **P 节点疯狂产出的 KV 把 D 节点显存瞬间冲爆死锁**。集群调度器必须实现“先在 D 侧预留或确认低水位，再在 P 侧放行计算”的信用背压机制，并支持亚分钟级无损角色热切换（Role Switching）。
- **KV-Aware 联合代价路由**：有了 RadixAttention 前缀缓存后，传统无状态网关的 Round-Robin 或 Least-Requests 负载均衡策略彻底失效——把请求发给最空闲但没有任何前缀缓存的节点，可能多花几百毫秒重算 $32\text{K}$ 上下文；反之如果盲目把同前缀请求全部打向同一台命中节点，又会造成单点排队热点。现代推理网关必须维护轻量级全局前缀视图（或一致性前缀哈希），按**预估排队时间 + 增量未命中 Prefill 计算时间**最小化的联合代价函数做路由决策。

---

## 贯穿全栈的排查与学习锚点

回看整条链路，任何一个看似孤立的线上性能问题，本质上都是跨层耦合的结果：

1. **看负载层（`模型架构与演进`）**：先算清模型的参数激活量（Dense vs MoE）与每 Token KV 字节数（MHA / GQA / MLA），确定理论 Roofline 边界。
2. **看控制与内存面（`推理调度与引擎`）**：检查 Token Budget 切片大小、前缀缓存命中率、抢占发生频率、CPU 调度耗时占比以及 PD 节点水位均衡度。
3. **看单卡执行面（`算子与GPU体系`）**：用 Nsight 剖析 Paged Attention / GroupGEMM / 量化算子的显存带宽利用率、寄存器压力与 CUDA Graph 覆盖率。
4. **看跨机扩展面（`分布式与集群系统`）**：定位 TP AllReduce、MoE EP All-to-All 与 RDMA KV 传输是否出现慢节点（Straggler）、拥塞丢包或未能与计算重叠。

这四个切面再加上底层的性能剖析与成本建模方法论（`工程效能与思考`），构成了本博客后续所有专题文章的技术骨架。后续每一篇具体组件拆解（无论是 vLLM / SGLang 调度源码剖析、FlashInfer / Triton 算子实现，还是 RDMA KV 传输与 MoE 并行编排），都将锚定在这张全景图对应的坐标之上。
