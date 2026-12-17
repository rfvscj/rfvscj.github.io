---
title: 导读
layout: page
date: 2026-12-16 10:00:00
---

# AI Infra 系统架构导读

现代大模型推理早已不是“加载权重跑一次 `forward()`”，而是一套横跨**模型负载特征、有状态显存管理（KV Cache）、微秒级单卡算子执行、跨机高速互连与全局 SLO 请求调度**的分布式系统工程。

在这个体系中，**推理框架与调度器**处于承上启下的中枢位置：向上承接多租户请求的延迟与吞吐约束（TTFT、TPOT、Goodput），向下编排 HBM 容量、SM 算力、NVLink/RDMA 带宽与 CPU 控制面开销。

本博客是一个按系统分层持续生长的增量知识库。这里只锚定**长期稳定的问题域与系统边界**，不手工维护单篇文章清单——具体文章全部由各专题页自动承接。

---

## 全栈分层地图

```text
┌──────────────────────────────────────────────────────────────────────────┐
│  L4 · 模型架构与演进 (Workload Plane)                                     │
│  MHA/GQA/MLA · MoE 稀疏路由 · Hybrid/Linear Attention · 长上下文与多模态   │
├──────────────────────────────────────────────────────────────────────────┤
│  L3 · 推理调度与引擎 (Control & Runtime Plane)  ★ 核心主线                │
│  Continuous Batching · Chunked Prefill · Paged/Radix KV Cache            │
│  Prefill-Decode 分离 · SLO/KV-Aware 路由 · Speculative Decoding 调度      │
├───────────────────────────────────┬──────────────────────────────────────┤
│  L2 · 算子与GPU体系 (Node Exec)   │  L1 · 分布式与集群系统 (Scale-Out)   │
│  GPU/DCU 微架构 · CUDA / Triton   │  TP / PP / EP 专家并行 · DP-Attention │
│  FlashAttention / FlashInfer      │  NVLink / PCIe / RDMA (IB / RoCE)    │
│  FP8 / INT4 量化 · CUDA Graph     │  NCCL / KV 传输引擎 · K8s / Ray 编排  │
├───────────────────────────────────┴──────────────────────────────────────┤
│  L0 · 工程效能与思考 (Methodology & Judgment)                             │
│  Nsight 全链路 Profiling · Roofline / Goodput 建模 · TCO 算力账 · 长期判断│
└──────────────────────────────────────────────────────────────────────────┘
```

| 系统分层 | 专题入口 | 核心关切指标 | 试图回答的底层问题 |
| :--- | :--- | :--- | :--- |
| **核心控制面** | [推理调度与引擎](/categories/推理调度与引擎/) | TTFT、TPOT、P99 延迟、Goodput、KV 命中率 | 请求如何批处理、切片、抢占与路由？KV Cache 如何池化、复用与跨层卸载？PD 如何解耦配比？ |
| **单卡执行面** | [算子与GPU体系](/categories/算子与GPU体系/) | MFU、HBM 带宽利用率、Occupancy、Launch 开销 | Kernel 卡在 Compute 还是 Memory？如何用 Shared Memory、Tensor Core、量化与 CUDA Graph 吃满硬件？ |
| **跨机扩展面** | [分布式与集群系统](/categories/分布式与集群系统/) | AllReduce/AllToAll 延迟、RDMA 吞吐、集群可用率 | 单卡装不下或算不快时，并行切分与 KV 传输如何设计？计算与通信如何重叠？故障如何隔离恢复？ |
| **负载特征面** | [模型架构与演进](/categories/模型架构与演进/) | 计算访存比（Arithmetic Intensity）、每 Token KV 字节数 | 模型结构的每一次演进（GQA、MLA、MoE、长序列）到底改变了推理系统的哪一道物理瓶颈？ |
| **工程方法论** | [工程效能与思考](/categories/工程效能与思考/) | Profiling 归因精度、每百万 Token 成本、架构演进周期 | 面对端到端性能退化如何体系化定位？如何在吞吐、延迟、精度与工程复杂度之间做长期正确的取舍？ |

---

## 五大核心专题

### 1. 推理调度与引擎（核心主战场）

聚焦 LLM 推理框架的控制面、运行时状态机与全局调度架构。覆盖从单实例 `Scheduler` 循环（Continuous Batching、Chunked Prefill、显存水位与抢占策略）、KV Cache 虚拟内存与前缀树复用（PagedAttention、RadixAttention、HBM-DRAM-SSD 分层缓存），到集群级 Prefill-Decode 分离（PD Disaggregation）、KV-Aware 智能路由、投机采样（Speculative Decoding）调度，以及 vLLM、SGLang、TensorRT-LLM、Mooncake、Dynamo 等主流系统的架构拆解。

入口：[推理调度与引擎](/categories/推理调度与引擎/)

### 2. 算子与GPU体系

聚焦单卡硬件微架构与底层执行效率。调度器的上限受限于底层算子与 Runtime 的执行效率：涵盖 GPU/DCU 硬件执行模型（SM 资源约束、Warp 调度、HBM/SRAM 访存对齐）、CUDA 与 Triton 算子工程化、Paged Attention / FlashInfer / MoE GroupGEMM 核心算子实现、FP8/INT4 低精度量化计算，以及消除 CPU 控制面瓶颈的 CUDA Graph 捕获与异步流水线机制。

入口：[算子与GPU体系](/categories/算子与GPU体系/)

### 3. 分布式与集群系统

聚焦单机多卡与多机集群下的通信、并行与编排底座。围绕张量并行（TP）、流水线并行（PP）、MoE 专家并行（EP）与 Attention 数据并行（DP-Attention）的协同切分，深入 NVLink/PCIe/RDMA（InfiniBand / RoCEv2）网络拓扑、NCCL / NVSHMEM 通信原语、跨节点零拷贝 KV Cache 传输引擎，以及 Kubernetes / Ray 生产集群的拓扑亲和调度与弹性容错。

入口：[分布式与集群系统](/categories/分布式与集群系统/)

### 4. 模型架构与演进

坚持从 **Infra 与硬件效率视角** 审视模型结构，不堆砌刷榜论文。重点拆解模型结构决策对系统资源边界的实质冲击：例如训练稳定性设计（Pre-LN / RMSNorm）、KV 显存压缩演进（MHA → GQA → MLA）、稀疏激活（DeepSeek-MoE 等细粒度专家路由对 All-to-All 通信与负载均衡的挑战），以及超长上下文、多模态与 Agent 多轮工具调用带来的新型工作负载特征。

入口：[模型架构与演进](/categories/模型架构与演进/)

### 5. 工程效能与思考

沉淀可迁移的系统性能方法论与长期工程判断。包括基于 Roofline 模型与 Nsight Systems / Nsight Compute 的全链路瓶颈归因体系、服务压测与 Goodput SLO 建模规范、AI 基础设施的单位 Token 成本（TCO）核算，以及对技术演进周期与个人工程实践的阶段性复盘。

入口：[工程效能与思考](/categories/工程效能与思考/)

---

## 推荐检索路径

- **第一次访问，想建立全局坐标系**：先进入 [推理调度与引擎](/categories/推理调度与引擎/) 阅读置顶的推理系统与调度全景总纲，再按瓶颈下钻到对应专题。
- **想夯实 GPU 硬件与 Kernel 直觉**：进入 [算子与GPU体系](/categories/算子与GPU体系/)，从 `CUDA编程教程` 系列按序阅读（覆盖硬件模型、内存层级、编译工程化、Sanitizer/Nsight 排错与经典算子拆解）。
- **按线上症状对号入座**：
  - 首字延迟（TTFT）毛刺、长输入阻塞在线生成 → 查 `推理调度与引擎`（Chunked Prefill / PD 分离 / 前缀缓存）
  - 生成吐字慢（TPOT 高）、GPU 利用率虚高或极低 → 查 `算子与GPU体系`（HBM 带宽 / CUDA Graph / 量化）与 `模型架构与演进`（KV 访存量）
  - 多卡扩展效率跌落、MoE 跨机卡顿 → 查 `分布式与集群系统`（TP/EP 通信重叠 / RDMA 传输）
- **浏览全部内容**：按专题看 [专题](/categories/)，按时间线看 [文章](/archives/)，了解博客定位看 [关于](/about/)。
