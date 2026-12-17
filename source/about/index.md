---
title: 关于
layout: about
date: 2023-01-19 03:11:59
---

这里是我的个人技术博客，专注于 **AI Infra 系统架构**，并以 **LLM 推理框架与调度系统** 作为核心主线。

在大模型走向大规模生产落地的今天，模型能力只是上半场，决定线上服务体验与商业可持续性的下半场在于系统工程：如何在严格的 **TTFT / TPOT SLO** 约束下，把异构集群的每一分 HBM 容量、显存带宽、Tensor Core 算力与跨机互连带宽榨出更高的 **Goodput**。

围绕这一核心命题，博客的内容按完整的 AI Infra 垂直技术栈展开为五个长期专题：

- **[推理调度与引擎](/categories/推理调度与引擎/)（核心主轴）**：Continuous Batching、Chunked Prefill、Paged/Radix KV Cache 显存池与前缀复用、Prefill-Decode 分离架构、KV-Aware 路由、投机解码调度，以及 vLLM / SGLang / TensorRT-LLM / Mooncake 等推理引擎的架构剖析。
- **[算子与GPU体系](/categories/算子与GPU体系/)**：GPU / DCU 微架构执行模型、CUDA / Triton 算子开发与调优、Attention 与 MoE 核心 Kernel、FP8/INT4 量化执行、CUDA Graph 与 CPU 控制面开销消除。
- **[分布式与集群系统](/categories/分布式与集群系统/)**：TP / PP / EP 专家并行与 DP-Attention、NVLink / RDMA 高速网络与集合通信（NCCL / KV 传输引擎）、Kubernetes / Ray 生产级调度编排与容错机制。
- **[模型架构与演进](/categories/模型架构与演进/)**：坚持从系统计算访存比（Arithmetic Intensity）与状态显存占用视角拆解 GQA、MLA、MoE、混合注意力、长上下文与 Agent 负载对底层基础设施的真实冲击。
- **[工程效能与思考](/categories/工程效能与思考/)**：端到端 Profiling 归因方法论（Nsight / Roofline / Goodput 建模）、单位 Token 算力成本（TCO）权衡，以及长期主义下的技术判断与个人复盘。

### 写作准则

这不是追逐热点的资讯流，也不是论文摘要的搬运站。

我更在意把那些半年、两年后依然成立的**系统不变量（System Invariants）**写透：讲清物理瓶颈在算力、访存、通信还是 CPU 调度，给出可复算的定量账本与可验证的代码路径，让每一篇笔记都能成为后续做架构决策与性能排障时的可靠坐标系。

如果你是第一次来到这里，建议直接从 **[导读：AI Infra 系统架构地图](/start/)** 开始。如需交流技术问题或探讨合作，可通过页面下方的 GitHub 或微信联系我。
